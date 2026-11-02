"""현재 예비를 검증한 v2.4 작업에서 BGE 측정과 Qwen 예열을 실행한다."""

import gc
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

from .artifacts import file_sha256, read_bundle
from .contracts import Document, Query
from .execution_environment import configure_environment
from .experiment_runtime import (
    QwenFactory,
    _frozen_vectors,
    _load_bge,
    cached_retrieval,
    checked_measurement,
    require_school_job,
)
from .protocol_v23 import _object, contained_path
from .retrieval import exact_top_k, normalize_vectors
from .runtime import IsolatedGenerator
from .strategies import build_messages


def load_runtime_inputs(root):
    from .fresh_pilot_v24 import FRESH_PILOT, verify_fresh_pilot

    root = Path(root)
    pilot = verify_fresh_pilot(root)
    manifest_rel = pilot["pilot_dir"] + "/manifest.json"
    manifest = _object(contained_path(root, manifest_rel))
    warmups = manifest["plan"]["warmup_query_ids"]
    if len(warmups) != 5 or warmups != sorted(manifest["plan"]["query_ids"])[:5]:
        raise ValueError("invalid_fresh_warmup_ids")
    prepared, _ = read_bundle(contained_path(root, "data/prepared/v1"))
    retrieved, meta = read_bundle(contained_path(root, "data/retrieval/v2"))
    queries = {q["query_id"]: Query(**q) for q in prepared["queries"]}
    docs = {d["doc_id"]: Document(**d) for d in prepared["corpus"]}
    hits = {h["query_id"]: h for h in retrieved["retrievals"]}
    if (
        len(queries) != len(prepared["queries"])
        or len(docs) != len(prepared["corpus"])
        or len(hits) != len(retrieved["retrievals"])
        or not set(warmups) <= (queries.keys() & hits.keys())
    ):
        raise ValueError("fresh_runtime_input_identity_changed")
    paths = [
        str(FRESH_PILOT),
        manifest_rel,
        "data/prepared/v1/manifest.json",
        "data/retrieval/v2/manifest.json",
    ]
    return dict(
        queries=queries,
        documents=docs,
        hits=hits,
        warmup_ids=warmups,
        retrieval_metadata=meta,
        input_sha256={p: file_sha256(contained_path(root, p)) for p in paths},
    )


def measure_retrieval(root, query_ids, warmup_ids, destination):
    from .execution_v24 import publish

    require_school_job(root)
    configure_environment(root)
    inputs = load_runtime_inputs(root)
    if (
        warmup_ids != inputs["warmup_ids"]
        or not query_ids
        or len(set(query_ids)) != len(query_ids)
        or not set(query_ids) <= (inputs["queries"].keys() & inputs["hits"].keys())
    ):
        raise ValueError("fresh_retrieval_ids_changed")
    destination = contained_path(root, destination)
    identity = {
        "protocol": "fresh-v24",
        "query_ids": sorted(query_ids),
        "warmup_ids": warmup_ids,
        "input_sha256": inputs["input_sha256"],
        "scores_for_branching": "frozen_not_remeasured",
        "dtype": "float32",
        "warmup_calls": 5,
        "rtol": 0.0,
        "atol": 2e-6,
    }
    destination.mkdir(mode=0o700, exist_ok=True)
    manifest = contained_path(root, destination / "manifest.json")
    if not manifest.exists():
        if any(p.name.endswith(".json") for p in destination.iterdir()):
            raise ValueError("fresh_retrieval_measurements_without_manifest")
        publish(manifest, identity)
    if _object(manifest) != identity:
        raise ValueError("fresh_retrieval_measurement_identity_changed")
    files = {q: contained_path(destination, q + ".json") for q in query_ids}
    pending = [q for q, p in files.items() if not p.exists()]
    if pending:
        vectors = _frozen_vectors(root, inputs)
        torch, bge = _load_bge(root)
        documents = list(inputs["documents"])
        event = {
            "query_ids": warmup_ids,
            "calls": len(warmup_ids),
            "excluded_from_research_latency": True,
        }
        try:

            def search(q):
                vec = normalize_vectors(
                    bge.encode(
                        [inputs["queries"][q].question],
                        batch_size=1,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                        prompt="",
                    )
                )[0]
                return exact_top_k(vec, vectors, documents)

            for q in warmup_ids:
                search(q)
            for q in pending:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                measured = search(q)
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns() - start) / 1_000_000
                publish(
                    files[q],
                    checked_measurement(q, measured, inputs["hits"][q], elapsed),
                )
            event["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            event["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        finally:
            del bge, vectors
            gc.collect()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            event["after_bge_allocated_bytes"] = torch.cuda.memory_allocated()
            publish(destination / ("bge-warmup-" + uuid4().hex + ".json"), event)
        if event["after_bge_allocated_bytes"] >= 1024**2:
            raise ValueError("bge_release_failed")
    result = {}
    for q, path in files.items():
        row = _object(path)
        measured = list(zip(row["document_ids"], row["remeasured_scores"], strict=True))
        if (
            checked_measurement(q, measured, inputs["hits"][q], row["retrieval_ms"])
            != row
        ):
            raise ValueError("fresh_retrieval_measurement_changed")
        result[q] = cached_retrieval(inputs, q, row["retrieval_ms"])
    return result


def make_generator(root, warmup_queries, warmup_retrievals, event_dir):
    require_school_job(root)
    inputs = load_runtime_inputs(root)
    ids = inputs["warmup_ids"]
    if (
        set(warmup_queries) != set(ids)
        or set(warmup_retrievals) != set(ids)
        or any(
            warmup_queries[q] != inputs["queries"][q]
            or warmup_retrievals[q].query_id != q
            or warmup_retrievals[q].documents != cached_retrieval(inputs, q).documents
            for q in ids
        )
    ):
        raise ValueError("fresh_warmup_input_changed")
    warmups = [
        {
            "query_id": q,
            "stage": s,
            "messages": build_messages(warmup_queries[q], warmup_retrievals[q], s),
            "max_new_tokens": 32 if s == "sufficiency" else 64,
        }
        for q in ids
        for s in ("answer", "abstain", "sufficiency")
    ]
    event_dir = contained_path(root, event_dir)
    event_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    return IsolatedGenerator(
        QwenFactory(str(root), warmups, str(event_dir)), startup_timeout_s=600
    )
