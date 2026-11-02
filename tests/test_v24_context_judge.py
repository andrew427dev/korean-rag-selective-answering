"""사람 표지를 모델에 전달하지 않는 별도 1200건 평가 경계의 합성 시험."""

from contextlib import ExitStack, redirect_stdout
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from rag_thesis import context_judge_v24 as aux
from rag_thesis.artifacts import file_sha256, write_bundle, write_json_new
from rag_thesis.contracts import GenerationResult
from rag_thesis.execution_v24 import METHOD

SOURCE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "aux_cli", SOURCE / "scripts/context_judge_v24.py"
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class FakeContext:
    def __init__(self, case):
        tmp = tempfile.TemporaryDirectory()
        case.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name) / "workspace" / "fixture"
        root.mkdir(parents=True)
        self.calls = []
        self.events = []
        self.interrupt = None
        self.timeouts = False
        self.stack = ExitStack()
        case.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ))
        old = list(cli.sys.path)
        self.stack.callback(lambda: cli.sys.path.__setitem__(slice(None), old))
        self.stack.callback(os.umask, os.umask(0o077))
        ids = self.ids = ["fixture-%04d" % n for n in range(1200)]
        for n in ("evaluator_system", "context", "closing"):
            p = root / aux.PROMPTS / (n + ".txt")
            p.parent.mkdir(exist_ok=True)
            p.write_text("synthetic r2 " + n)
        self.save(
            aux.G5A, {"method": METHOD, "audit_plan_path": "synthetic-audit.json"}
        )
        self.save(
            aux.G6,
            {
                "gate_id": "G6",
                "g5a_sha256": file_sha256(root / aux.G5A),
                "parent_plan_path": "synthetic-parent.json",
            },
        )
        self.save(
            "synthetic-parent.json", {"query_ids": ids, "answer_key": "FORBIDDEN"}
        )
        self.save("synthetic-audit.json", {"audit_query_ids": ids[:60]})
        self.save(
            aux.ASSET_RECORD,
            {
                "model_id": aux.MODEL_ID,
                "revision": aux.REVISION,
                "path": "models/phi-4-mini-instruct/" + aux.REVISION,
                "files": {
                    n: {
                        "bytes": 1,
                        "sha256": sha256(b"x").hexdigest(),
                        "official_hash_verified": True,
                    }
                    for n in aux.ASSET_FILES
                },
            },
        )
        self.save(
            aux.PILOT + "/token-lengths.json",
            [{"query_id": q, "task": "context", "input_tokens": 19} for q in ids],
        )
        judged = root / aux.PILOT / "judgments.jsonl"
        judged.write_text("{}\n")
        self.save(
            aux.PILOT + "/report.json",
            {
                "judgments_sha256": file_sha256(judged),
                "groups": {"context": {"calls": 40, "errors": 0}},
            },
        )
        write_bundle(
            root / "data/prepared/v1",
            {
                "queries": [
                    {
                        "query_id": q,
                        "question": "질문" + q,
                        "source_doc_id": "FORBIDDEN_SOURCE",
                    }
                    for q in ids
                ],
                "labels": [{"references": ["FORBIDDEN_REFERENCE"]}],
                "corpus": [
                    {"doc_id": str(i), "text": "원문 서울 " + str(i)} for i in range(3)
                ],
            },
            {},
        )
        write_bundle(
            root / "data/retrieval/v2",
            {
                "retrievals": [
                    {
                        "query_id": q,
                        "document_ids": ["0", "1", "2"],
                        "scores": "FORBIDDEN_SCORE",
                        "strategy": "FORBIDDEN_STRATEGY",
                        "answer": "FORBIDDEN_ANSWER",
                    }
                    for q in ids
                ]
            },
            {},
        )
        self.stack.enter_context(
            patch.dict(
                aux.HISTORICAL,
                {p: file_sha256(root / p) for p in aux.HISTORICAL},
                clear=True,
            )
        )
        self.stack.enter_context(
            patch.object(
                aux, "load_g6", side_effect=lambda r, p: json.loads((r / p).read_text())
            )
        )
        self.stack.enter_context(patch.object(aux, "current_job", return_value="42"))
        self.stack.enter_context(
            patch.object(cli.platform, "system", return_value="Linux")
        )
        self.stack.enter_context(
            patch.object(cli.platform, "node", return_value="gpu1-pod-42")
        )
        self.stack.enter_context(
            patch.object(
                aux, "evaluator_assets", return_value=(self, {"synthetic": True})
            )
        )

    def save(self, path, data):
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json_new(p, data)

    def __call__(self, msgs, max_new_tokens, timeout_s):
        assert max_new_tokens == 256 and timeout_s == 300 and len(msgs) == 2
        assert all("FORBIDDEN" not in m["content"] for m in msgs)
        payload = json.loads(
            msgs[1]["content"].split("\nINPUT_JSON\n")[1].split("\nEND_INPUT_JSON\n")[0]
        )
        assert (
            set(payload) == {"question", "documents"} and len(payload["documents"]) == 3
        )
        q = payload["question"][2:]
        self.calls.append(q)
        if self.interrupt == len(self.calls):
            raise RuntimeError("synthetic worker interruption")
        if self.timeouts:
            return GenerationResult("", "timeout", None, None, 1.0, "timeout")
        row = {
            "label": "I",
            "reason_code": "missing",
            "short_reason": "합성 문맥",
            "evidence": [],
        }
        if q == self.ids[0]:
            raw = "malformed-json"
        elif q == self.ids[1]:
            row.update(
                label="S", reason_code="direct", evidence=[{"doc": 1, "quote": "서울"}]
            )
            raw = json.dumps(row)
        elif q == self.ids[2]:
            row.update(label="U", reason_code="unclear")
            raw = json.dumps(row)
        else:
            raw = json.dumps(row)
        return GenerationResult(raw, "eos", 19, 4, 1.0)

    def close(self):
        pass

    def command(self, name):
        out = io.StringIO()
        with redirect_stdout(out):
            cli.main([name, "--root", str(self.root)])
        return json.loads(out.getvalue())


class ContextJudgeTests(unittest.TestCase):
    def test_fresh_capacity_requires_account_specific_recent_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(aux.Path, "home", return_value=Path(tmp).resolve()):
            root = Path(tmp).resolve()/"workspace/korean-rag-thesis-fresh-example"
            (root/"ops").mkdir(parents=True)
            proof = root/"ops/personal-storage.json"
            record = dict(approved_root=str(root), safe_to_write_new_run_workspace=True,
                          quota_limit_bytes=1_000_000, capacity_source="operator_account_specific",
                          confirmation_reference="fictional", verified_at=datetime.now(timezone.utc).isoformat())
            with patch.object(aux.subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
                    patch.object(aux.subprocess, "check_output", return_value="250000 home"):
                proof.write_text(json.dumps(record))
                self.assertEqual(aux.available_personal_bytes(root), 750000)
                for change in ({"approved_root":"/other"}, {"capacity_source":"shared_nas"},
                               {"verified_at":(datetime.now(timezone.utc)-timedelta(days=2)).isoformat()}):
                    proof.write_text(json.dumps({**record, **change}))
                    with self.assertRaisesRegex(ValueError, "current_personal_quota"):
                        aux.available_personal_bytes(root)

    def test_normal_cli_resumes_preserved_errors_and_excludes_labels_answers_and_scores(
        self,
    ):
        f = FakeContext(self)
        f.interrupt = 4
        with self.assertRaisesRegex(RuntimeError, "worker interruption"):
            f.command("run")
        self.assertFalse((f.root / aux.PACKAGE_PATH).exists())
        first = {
            p: p.read_bytes() for p in (f.root / aux.RUN_DIR / "terminals").iterdir()
        }
        self.assertEqual(len(first), 3)
        self.assertEqual(f.command("run")["terminal_count"], 1200)
        self.assertEqual({p: p.read_bytes() for p in first}, first)
        self.assertEqual(len(f.calls), 1201)
        for q in f.ids[:3]:
            self.assertEqual(f.calls.count(q), 1)
        self.assertEqual(f.command("verify")["purpose"], "auxiliary_context_only")
        f.command("run")
        self.assertEqual(len(f.calls), 1201)
        package = aux.load_context_package(f.root)
        self.assertEqual(
            package["counts"], {"judge_error": 1, "S": 1, "U": 1, "I": 1197}
        )
        row = next(iter(first))
        record = json.loads(row.read_text())
        record["label"] = "I"
        record["generation"]["raw_output"] = "BAD"
        row.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "raw_and_label"):
            f.command("verify")

    def test_mixed_generation_gate_and_unsafe_inputs_rejected_before_model(self):
        f = FakeContext(self)
        (f.root / aux.G6).write_text(json.dumps({"g5a_sha256": "wrong"}))
        with self.assertRaisesRegex(ValueError, "frozen_method_required"):
            f.command("run")
        self.assertFalse(f.calls)
        with self.assertRaisesRegex(ValueError, "not_allowlisted"):
            aux.prompt(
                f.root,
                {
                    "question": "질문",
                    "documents": ["a", "b", "c"],
                    "original_answer": "유출",
                },
            )
        self.assertFalse((f.root / aux.PACKAGE_PATH).exists())

    def test_second_timeout_is_terminal_and_does_not_restart(self):
        f = FakeContext(self)
        f.timeouts = True
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "repeated_context_timeouts"):
                f.command("run")
        self.assertEqual(len(f.calls), 2)
        self.assertFalse((f.root / aux.PACKAGE_PATH).exists())

    def test_unknown_quota_prevents_model_loading(self):
        f = FakeContext(self)
        f.stack.close()
        with patch.object(
            aux.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout="")
        ):
            with self.assertRaisesRegex(ValueError, "current_personal_quota"):
                aux.evaluator_assets(f.root, {}, {})

    def test_human_confusion_keeps_abstentions_and_errors_in_confirmed_denominator(
        self,
    ):
        ids = [str(i) for i in range(60)]
        humans = dict(zip(ids, ["S"] * 30 + ["I"] * 20 + ["U"] * 10))
        model = dict(humans)
        model.update({"0": "U", "1": "judge_error", "30": "S", "50": "I"})
        p = {
            "audit_query_ids": ids,
            "labels": model,
            "technical_error_rate": 0.03,
            "package_sha256": "fixture",
        }
        out = aux.compare_context(p, humans)
        self.assertEqual(
            (out["confirmed_matches"], out["confirmed_n"], out["three_class_matches"]),
            (47, 50, 56),
        )
        self.assertEqual(out["matrix"]["S"]["judge_error"], 1)
        self.assertEqual(out["class_metrics"]["S"]["precision"], 28 / 29)
        self.assertEqual(out["balanced_accuracy"], (28 / 30 + 19 / 20) / 2)
        self.assertEqual(out["warnings"], ["full_judge_error_above_2pct"])
        with self.assertRaisesRegex(ValueError, "paired_frozen_60"):
            aux.compare_context(p, {**humans, "extra": "S"})
        uncertain = aux.compare_context(p, dict.fromkeys(ids, "U"))
        self.assertIsNone(uncertain["confirmed_agreement"])
        self.assertIsNone(uncertain["balanced_accuracy"])


if __name__ == "__main__":
    unittest.main()
