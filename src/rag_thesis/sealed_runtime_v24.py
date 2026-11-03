"""Same BGE/Qwen settings as the fresh pilot, without file-based query or model logs."""

from dataclasses import dataclass
import gc
from pathlib import Path
from time import perf_counter_ns

from .execution_environment import configure_environment
from .experiment_runtime import (
    _frozen_vectors,
    _load_bge,
    cached_retrieval,
    checked_measurement,
    configure_torch,
    require_school_job,
)
from .fresh_runtime_v24 import load_runtime_inputs
from .models import QwenGenerator
from .protocol_v23 import contained_path
from .retrieval import exact_top_k, normalize_vectors
from .runtime import IsolatedGenerator
from .strategies import build_messages


@dataclass
class MemoryQwenFactory:
    public_root: str
    runtime_root: str
    warmups: list
    summary_pipe: object

    def __call__(self):
        require_school_job(self.public_root)
        configure_environment(Path(self.runtime_root))
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        configure_torch(torch)
        path = str(
            contained_path(Path(self.public_root), "models/qwen3-4b-instruct-2507")
        )
        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.bfloat16,
                use_safetensors=True,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )
        if next(model.parameters()).dtype != torch.bfloat16:
            raise ValueError("unexpected_qwen_dtype")
        generate = QwenGenerator(model, tokenizer, torch)
        finishes = []
        for item in self.warmups:
            result = generate(item["messages"], item["budget"])
            finishes.append(result.finish_reason)
        # One small IPC message per startup, before reporting ready. No texts go to a file.
        self.summary_pipe.send(
            {
                "event": "qwen_warmup",
                "finish_reasons": finishes,
                "calls": len(finishes),
                "dtype": str(next(model.parameters()).dtype),
                "device": torch.cuda.get_device_name(0),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "excluded_from_research_latency": True,
            }
        )
        return generate


class MemoryGenerator(IsolatedGenerator):
    def __init__(self, public_root, runtime_root, warmups):
        super().__init__(None, startup_timeout_s=600)
        self.reader, self.writer = self.context.Pipe(duplex=False)
        self.factory = MemoryQwenFactory(
            str(public_root), str(runtime_root), warmups, self.writer
        )

    def start(self):
        running = self.process is not None and self.process.is_alive()
        super().start()
        if not running:
            if not self.reader.poll(2):
                self.close(graceful=False)
                raise RuntimeError("sealed_warmup_summary_missing")
            self.events.append(self.reader.recv())

    def dispose(self):
        try:
            self.close()
        finally:
            self.reader.close()
            self.writer.close()


class SchoolMemoryBackend:
    """Read the unchanged public G3 root. Run the new worker in a separate school root."""

    def __init__(self, public_root, runtime_root):
        self.public_root = Path(public_root).resolve(strict=True)
        self.runtime_root = Path(runtime_root).resolve(strict=True)
        require_school_job(self.public_root)
        require_school_job(self.runtime_root)
        if (
            self.public_root == self.runtime_root
            or self.public_root.parent != self.runtime_root.parent
        ):
            raise ValueError("separate_school_worker_root_required")
        configure_environment(self.runtime_root)
        self.inputs = load_runtime_inputs(self.public_root)
        self.events = []

    def _row(self, q, row):
        measured = list(zip(row["document_ids"], row["remeasured_scores"], strict=True))
        expected = checked_measurement(
            q, measured, self.inputs["hits"][q], row["retrieval_ms"]
        )
        if row != expected:
            raise ValueError("sealed_retrieval_receipt_changed")
        return expected

    def task_inputs(self, query_id, measured_row):
        row = self._row(query_id, measured_row)
        return self.inputs["queries"][query_id], cached_retrieval(
            self.inputs, query_id, row["retrieval_ms"]
        )

    def measure(self, query_ids, previously_measured_rows):
        ids = list(query_ids)
        if (
            not ids
            or len(set(ids)) != len(ids)
            or not isinstance(previously_measured_rows, dict)
            or not set(ids) <= self.inputs["hits"].keys()
            or not set(previously_measured_rows) <= set(ids)
        ):
            raise ValueError("invalid_sealed_measurement_ids")
        rows = {q: self._row(q, v) for q, v in previously_measured_rows.items()}
        missing = [q for q in ids if q not in rows]
        if not missing:
            return rows
        # Original document shards are read in place. _frozen_vectors disallows re-encoding.
        vectors = _frozen_vectors(self.public_root, self.inputs)
        docs = list(self.inputs["documents"])
        torch, bge = _load_bge(self.public_root)

        def search(q, encoder, document_vectors):
            vector = normalize_vectors(
                encoder.encode(
                    [self.inputs["queries"][q].question],
                    batch_size=1,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                    prompt="",
                )
            )[0]
            return exact_top_k(vector, document_vectors, docs)

        try:
            for q in self.inputs["warmup_ids"]:
                search(q, bge, vectors)
            for q in missing:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                hits = search(q, bge, vectors)
                torch.cuda.synchronize()
                rows[q] = checked_measurement(
                    q, hits, self.inputs["hits"][q], (perf_counter_ns() - start) / 1e6
                )
            event = {
                "event": "bge_warmup",
                "calls": len(self.inputs["warmup_ids"]),
                "excluded_from_research_latency": True,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        finally:
            del bge, vectors
            gc.collect()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
        event["after_bge_allocated_bytes"] = torch.cuda.memory_allocated()
        self.events.append(event)
        if event["after_bge_allocated_bytes"] >= 1024**2:
            raise ValueError("bge_release_failed")
        return rows

    def open_generator(self, measured_rows):
        for q, row in measured_rows.items():
            self._row(q, row)
        warmups = []
        for q in self.inputs["warmup_ids"]:
            query = self.inputs["queries"][q]
            retrieval = cached_retrieval(self.inputs, q)
            for stage in ("answer", "abstain", "sufficiency"):
                warmups.append(
                    {
                        "messages": build_messages(query, retrieval, stage),
                        "budget": 32 if stage == "sufficiency" else 64,
                    }
                )
        return MemoryGenerator(self.public_root, self.runtime_root, warmups)
