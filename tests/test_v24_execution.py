"""합성 복구 트리에서 실제 freeze/run/verify 명령을 통과시킨다. 학교 게이트는 발급하지 않는다."""

from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rag_thesis import execution_v24 as ex
from rag_thesis.artifacts import file_sha256, write_bundle, write_json_new
from rag_thesis.audit_v24 import derive_plan, make_items, export_staged
from rag_thesis.contracts import Document, Query, GenerationResult
from rag_thesis.experiment_runtime import cached_retrieval
from rag_thesis.final_sampling import plan_final
from rag_thesis.protocol_v23 import PROMPT_HASHES
from test_v23_audit import synthetic_inputs

SOURCE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "v24_execution_cli", SOURCE / "scripts/run_experiment_v24.py"
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class SyntheticExecution:
    def __init__(self, case):
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "workspace" / "fixture"
        root = self.root
        root.mkdir(parents=True)
        self.stack = ExitStack()
        case.addCleanup(self.stack.close)
        self.calls = 0
        self.interrupt_at = None
        self.timed_out = False
        self.stack.callback(os.umask, os.umask(0o077))
        old_sys_path = list(cli.sys.path)
        self.stack.callback(lambda: cli.sys.path.__setitem__(slice(None), old_sys_path))
        self.stack.enter_context(patch.dict(os.environ))
        for name in ex.REQUIRED_METHOD_FILES:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# synthetic method contract only\n")
        for name in PROMPT_HASHES:
            path = root / "prompts" / (name + ".txt")
            path.parent.mkdir(exist_ok=True)
            path.write_bytes((SOURCE / "prompts" / (name + ".txt")).read_bytes())
        qs, labels, eligible = synthetic_inputs()
        warmups = ["warm" + str(n) for n in range(5)]
        qs.extend(
            dict(query_id=q, question="합성 예열", source_doc_id="warm-source")
            for q in warmups
        )
        labels.extend(
            dict(query_id=q, split="train", is_impossible=False, references=["서울"])
            for q in warmups
        )
        eligible_all = eligible + [dict(query_id=q) for q in warmups]
        doc_rows = [
            dict(doc_id="doc" + str(i), text="가상 서울 " + str(i)) for i in range(3)
        ]
        hits = [
            dict(
                query_id=q["query_id"],
                document_ids=[d["doc_id"] for d in doc_rows],
                scores=[0.8, 0.7, 0.6],
            )
            for q in qs
        ]
        write_bundle(
            root / "data/prepared/v1",
            {"queries": qs, "labels": labels, "corpus": doc_rows},
            {"synthetic": True},
        )
        write_bundle(
            root / "data/retrieval/v2",
            {"eligible_ids": eligible_all, "retrievals": hits},
            {"synthetic": True},
        )
        bund = {
            k: file_sha256(root / p)
            for k, p in [
                ("prepared", "data/prepared/v1/manifest.json"),
                ("retrieved", "data/retrieval/v2/manifest.json"),
            ]
        }
        self.save(
            "runs/pilot-v2/manifest.json", {"plan": {"warmup_query_ids": warmups}}
        )
        self.save(
            "diagnostics/v24-implementation-approval.json",
            {"implementation_approved": True},
        )
        self.save("runs/evaluator-pilot-v24-r1/report.json", {"kind": "synthetic"})
        self.save(
            "runs/evaluator-pilot-v24-r2/report.json",
            {"groups": {"faithfulness": {"errors": 29}}},
        )
        self.save(
            "diagnostics/v24-pilot-r2-source-manifest.json",
            {"prompts/answer.txt": file_sha256(root / "prompts/answer.txt")},
        )
        self.save(ex.THRESHOLD, {"selection": {"tau": ex.TAU}})
        gates = []
        for kind in ("G1", "G2", "G3", "G4b"):
            path = f"diagnostics/{kind}-synthetic.json"
            evidence = "prompts/answer.txt"
            self.save(
                path,
                dict(
                    gate_id=kind,
                    protocol_id="korean-rag-v2.3",
                    schema_version=1,
                    status="passed",
                    evidence_paths=[evidence],
                    evidence_sha256={evidence: file_sha256(root / evidence)},
                ),
            )
            gates.append(dict(gate_id=kind, path=path, sha256=file_sha256(root / path)))
        self.save(
            ex.BASE_APPROVAL,
            dict(
                protocol_id="korean-rag-v2.3",
                schema_version=1,
                design_approved=True,
                implementation_approved=True,
                user_statement="synthetic",
                evidence_reference="synthetic",
                recorded_at="2026-10-01T12:00:00+09:00",
                authorized_stages=["final_evaluation"],
                required_prerequisites=gates,
            ),
        )
        parent = {
            **plan_final(qs, labels, eligible),
            "input_sha256": bund,
            "approval_sha256": file_sha256(root / ex.BASE_APPROVAL),
        }
        self.save(ex.PARENT, parent)
        valid = (
            json.dumps(
                sorted(parent["query_ids"]), ensure_ascii=False, separators=(",", ":")
            )
            + "\n"
        ).encode()
        self.save(
            ex.RECOVERY_SEED,
            {
                "schema": "hufs-recovery-seed-v1",
                "historical_groups": {
                    g["gate_id"]: ["prompts/answer.txt"] for g in gates
                },
                "files": {
                    "prompts/answer.txt": {
                        "expected_sha256": file_sha256(root / "prompts/answer.txt")
                    }
                },
                "validation_cohort": {
                    "sorted_ids_json_lf_sha256": sha256(valid).hexdigest()
                },
            },
        )
        audit = derive_plan(parent, file_sha256(root / ex.PARENT))
        qdict = {q["query_id"]: q for q in qs}
        hitdict = {h["query_id"]: h for h in hits}
        dmap = {d["doc_id"]: d for d in doc_rows}
        items = make_items(audit, qdict, hitdict, dmap)
        export_staged(
            root / ex.PACKAGE, items, audit, file_sha256(root / ex.PARENT), bund
        )
        for name in ("design-v24.md", "annotation-guide-v24.md"):
            (root / "recovery-history" / name).write_text(
                "synthetic protocol reference"
            )
        pins = {p: file_sha256(root / p) for p in ex.PINS}
        self.stack.enter_context(patch.object(ex, "PINS", pins))
        self.stack.enter_context(patch.object(ex, "current_job", return_value="42"))
        self.stack.enter_context(
            patch.object(cli.platform, "system", return_value="Linux")
        )
        self.stack.enter_context(
            patch.object(cli.platform, "node", return_value="gpu1-pod-42")
        )
        self.stack.enter_context(patch.object(ex, "verify_execution_environment"))
        self.stack.enter_context(
            patch.object(ex, "school_checks", side_effect=self.checks)
        )
        self.inputs = {
            "queries": {q: Query(**x) for q, x in qdict.items()},
            "documents": {d: Document(**x) for d, x in dmap.items()},
            "hits": hitdict,
            "warmup_ids": warmups,
        }
        self.stack.enter_context(
            patch.object(ex, "load_runtime_inputs", return_value=self.inputs)
        )
        self.stack.enter_context(
            patch.object(ex, "measure_retrieval", side_effect=self.measure)
        )
        self.stack.enter_context(patch.object(ex, "make_generator", return_value=self))
        self.events = []

    def save(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_new(path, value)

    def checks(self, root, destination):
        (destination / "tests.log").write_text(
            "test_synthetic (test_v24_execution) ... ok\n"
            "test_synthetic (test_v24_review_report) ... ok\nRan 271 tests in 1s\n\nOK\n"
        )
        warm = destination / "warmup-retrieval"
        warm.mkdir()
        for q in self.inputs["warmup_ids"]:
            write_json_new(warm / (q + ".json"), {"query_id": q, "retrieval_ms": 1.0})
        write_json_new(
            destination / "warmup-synthetic.json",
            {
                "device": "NVIDIA RTX 4000 Ada",
                "dtype": "torch.bfloat16",
                "calls_excluded_from_research_latency": [
                    {"query_id": q, "stage": s}
                    for q in self.inputs["warmup_ids"]
                    for s in ("answer", "abstain", "sufficiency")
                ],
            },
        )
        write_json_new(
            destination / "model-call-synthetic.json",
            {"max_new_tokens": 32, "finish_reason": "eos", "output_tokens": 1},
        )
        return {
            "test_count": 271,
            "synthetic_response_finish": "eos",
            "warmup_count": 5,
            "required_case_modules": ["test_v24_execution", "test_v24_review_report"],
        }

    def measure(self, root, ids, warmups, destination):
        if not destination.exists():
            destination.mkdir()
            write_json_new(destination / "manifest.json", {"synthetic": True})
            for q in ids:
                write_json_new(
                    destination / (q + ".json"),
                    {"query_id": q, "retrieval_ms": 1.0, "scores": [0.8, 0.7, 0.6]},
                )
        return {q: cached_retrieval(self.inputs, q, 1.0) for q in ids}

    def __call__(self, messages, max_new_tokens, timeout_s):
        self.calls += 1
        if self.interrupt_at == self.calls:
            raise RuntimeError("synthetic_interruption")
        if self.timed_out:
            return GenerationResult("", "timeout", None, None, 1.0, "timeout")
        return GenerationResult(
            '{"sufficient":true}' if max_new_tokens == 32 else "서울", "eos", 8, 1, 1.0
        )

    def close(self):
        pass

    def command(self, name):
        out = io.StringIO()
        with redirect_stdout(out):
            cli.main([name, "--root", str(self.root)])
        return json.loads(out.getvalue())


class ExecutionV24Tests(unittest.TestCase):
    def test_missing_parent_is_rejected_before_a_new_freeze_or_model_calls(self):
        fx = SyntheticExecution(self)
        (fx.root / ex.PARENT).unlink()
        with self.assertRaisesRegex(ValueError, "evidence_hash_mismatch"):
            fx.command("freeze")
        self.assertFalse((fx.root / ex.G5A).exists())
        self.assertFalse((fx.root / ex.RUN).exists())
        self.assertEqual(fx.calls, 0)

    def test_normal_commands_seal_resume_and_validate_every_terminal(self):
        fx = SyntheticExecution(self)
        self.assertEqual(fx.command("freeze")["gate"], "G5a")
        fx.interrupt_at = 5
        with self.assertRaisesRegex(RuntimeError, "synthetic_interruption"):
            fx.command("run")
        run = fx.root / ex.RUN
        originals = {p: p.read_bytes() for p in (run / "terminals").glob("*.json")}
        self.assertTrue(originals)
        self.assertFalse((fx.root / ex.G6).exists())
        self.assertEqual(fx.command("run")["terminal_count"], 4800)
        self.assertEqual({p: p.read_bytes() for p in originals}, originals)
        calls = fx.calls
        self.assertEqual(fx.command("verify")["gate"], "G6")
        self.assertEqual(fx.command("run")["gate"], "G6")
        self.assertEqual(fx.calls, calls)
        self.assertEqual((run.stat().st_mode & 0o077), 0)
        gate = ex.load_g6(fx.root, ex.G6)
        rows = ex.load_completed(
            fx.root / gate["predictions_path"], gate["run_config_id"]
        )
        self.assertEqual(len({q for q, s in rows}), 1200)
        first = next(iter(originals))
        saved = first.read_bytes()
        first.unlink()
        with self.assertRaisesRegex(ValueError, "4800_terminal"):
            fx.command("verify")
        first.write_bytes(saved)
        journal = fx.root / gate["predictions_path"]
        with journal.open("ab") as f:
            f.write(journal.read_bytes().splitlines(keepends=True)[0])
        with self.assertRaisesRegex(ValueError, "journal_and_terminals"):
            fx.command("verify")

    def test_changed_method_code_or_current_recovery_log_blocks_reuse(self):
        fx = SyntheticExecution(self)
        fx.command("freeze")
        path = fx.root / "scripts/report_v24.py"
        saved = path.read_bytes()
        path.write_bytes(saved + b"changed")
        with self.assertRaisesRegex(ValueError, "G5a_frozen_input_or_code_changed"):
            fx.command("run")
        path.write_bytes(saved)
        gate = json.loads((fx.root / ex.G5A).read_text())
        (fx.root / gate["preflight"]["directory"] / "tests.log").write_text("changed")
        with self.assertRaisesRegex(ValueError, "preflight_evidence_changed"):
            fx.command("run")
        self.assertFalse((fx.root / ex.RUN).exists())

    def test_second_timeout_stops_without_repeating_or_promoting_results(self):
        fx = SyntheticExecution(self)
        fx.command("freeze")
        fx.timed_out = True
        with self.assertRaisesRegex(RuntimeError, "repeated_timeouts"):
            fx.command("run")
        count = fx.calls
        with self.assertRaisesRegex(RuntimeError, "repeated_timeouts"):
            fx.command("run")
        self.assertEqual(fx.calls, count)
        self.assertFalse((fx.root / ex.G6).exists())


if __name__ == "__main__":
    unittest.main()
