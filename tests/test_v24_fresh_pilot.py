"""소규모 합성 입력으로 이번 실행 전용 G1/G2, train 40 예비의 증거를 검사한다."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rag_thesis import fresh_pilot_v24 as fp
from rag_thesis.artifacts import file_sha256, write_bundle
from rag_thesis.contracts import (
    Query,
    Document,
    Retrieval,
    ScoredDocument,
    GenerationResult,
)
from rag_thesis.pilot import pilot_cost_report, plan_pilot
from rag_thesis.strategies import run_strategy

SOURCE = Path(__file__).resolve().parents[1]


class FreshPilotFixture:
    """선택 규칙을 그대로 사용하고 실제 KLUE 40개 ID 기준만 합성 ID로 바꾼다."""

    def __init__(self, root, validation=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.queries = [
            dict(
                query_id=f"train-{i:02}",
                question=f"연습 질문 {i}",
                source_doc_id=f"doc-{i}",
            )
            for i in range(40)
        ]
        self.labels = [
            dict(
                query_id=q["query_id"],
                is_impossible=bool(i % 2),
                split="train",
                references=[] if i % 2 else ["답"],
            )
            for i, q in enumerate(self.queries)
        ]
        self.eligible = [dict(query_id=q["query_id"]) for q in self.queries]
        if validation is not None:
            self.queries.extend(validation[0])
            self.labels.extend(validation[1])
            self.eligible.extend(validation[2])
        self.plan = plan_pilot(self.queries, self.labels, self.eligible)
        self.report_name = "diagnostics/pilot-" + "1" * 32 + ".json"

    def pin(self):
        value = (
            json.dumps(self.plan["query_ids"], separators=(",", ":")) + "\n"
        ).encode()
        return patch.object(fp, "PILOT_IDS_SHA", sha256(value).hexdigest())

    def save(self, name, value):
        target = self.root / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    def read(self, name):
        return json.loads((self.root / name).read_text())

    def produce(self, error_count=0, timeout_count=0, model_runtime_count=0):
        root = self.root
        for name in [
            *fp.VERSION_PINS,
            "src/rag_thesis/retrieval_audit.py",
            "scripts/prepare_data.py",
            "scripts/retrieve.py",
            "scripts/audit_retrieval.py",
            "scripts/run_pilot.py",
        ]:
            target = root / name
            target.parent.mkdir(exist_ok=True, parents=True)
            if not target.exists():
                shutil.copyfile(SOURCE / name, target)
        stamp = "2026-01-01T00:00:00+00:00"
        self.save(
            fp.FRESH_ENV,
            dict(
                gate_id="G1",
                status="passed",
                run_id=root.name,
                workspace=str(root),
                job_id="11",
                hostname="gpu1-pod-11",
                checked_at=stamp,
                evidence_sha256=fp.VERSION_PINS,
                probe=dict(
                    passed=True,
                    bf16_supported=True,
                    gpu=dict(name="RTX 4000 Ada"),
                    operations=dict(float32_matmul=True, bfloat16_matmul=True),
                ),
            ),
        )
        shutil.copyfile(root / fp.FRESH_ENV, root / fp.G1_COMPAT)
        docs = [dict(doc_id=f"doc{i}", text=f"가상 서울 {i}") for i in range(3)]
        hits = [
            dict(
                query_id=q["query_id"],
                document_ids=[d["doc_id"] for d in docs],
                scores=[0.8, 0.7, 0.6],
            )
            for q in self.queries
        ]
        g1 = file_sha256(root / fp.FRESH_ENV)
        write_bundle(
            root / fp.PREP,
            dict(queries=self.queries, labels=self.labels, corpus=docs),
            dict(
                g1_gate_sha256=g1,
                summary=dict(input_rows=dict(train=17554, validation=5841)),
            ),
        )
        ph = file_sha256(root / fp.PREP / "manifest.json")
        prompts = {k + ".txt": v for k, v in fp.PROMPT_HASHES.items()}
        shard_name = "documents/shard-00000000.npz"
        shard = root / fp.EMBEDDINGS / shard_name
        shard.parent.mkdir(exist_ok=True, parents=True)
        shard.write_bytes(b"only a synthetic integrity fixture")
        write_bundle(
            root / fp.RETRIEVAL,
            dict(retrievals=hits, eligible_ids=self.eligible),
            dict(
                prompt_sha256=prompts,
                embedding_config=dict(prepared_manifest_sha256=ph),
                shards_sha256={shard_name: file_sha256(shard)},
                synthetic=True,
            ),
        )
        rh = file_sha256(root / fp.RETRIEVAL / "manifest.json")
        prep, ret, audit = [
            "diagnostics/" + v + "-" + "2" * 32 + ".json"
            for v in ("prepare", "retrieve", "retrieval-audit")
        ]
        self.save(
            prep,
            dict(
                passed=True,
                output=str(root / fp.PREP),
                started_at=stamp,
                manifest_sha256=ph,
            ),
        )
        self.save(
            ret,
            dict(
                passed=True,
                output=str(root / fp.RETRIEVAL),
                started_at=stamp,
                manifest_sha256=rh,
            ),
        )
        self.save(
            audit,
            dict(
                passed=True,
                kind="G2_independent_artifact_audit",
                hostname="gpu1-pod-12",
                prepared_manifest_sha256=ph,
                retrieval_manifest_sha256=rh,
                started_at=stamp,
                summary=dict(
                    independent_rechecks=40,
                    document_count=15688,
                    query_count=20169,
                    eligible_count=20169,
                    excluded_count=0,
                ),
            ),
        )
        refs = [
            fp.FRESH_ENV,
            fp.G1_COMPAT,
            fp.PREP + "/manifest.json",
            fp.RETRIEVAL + "/manifest.json",
            "scripts/prepare_data.py",
            "scripts/retrieve.py",
            "scripts/audit_retrieval.py",
            "src/rag_thesis/retrieval_audit.py",
            prep,
            ret,
            audit,
        ]
        self.save(
            fp.FRESH_RETRIEVAL,
            dict(
                gate_id="G2",
                status="passed",
                run_id=root.name,
                workspace=str(root),
                checked_at=stamp,
                job_id="12",
                hostname="gpu1-pod-12",
                evidence_sha256=fp._hashes(root, refs),
                preparation_report=prep,
                retrieval_report=ret,
                audit_report=audit,
            ),
        )
        g2 = file_sha256(root / fp.FRESH_RETRIEVAL)
        self.save(
            fp.ORIGIN,
            dict(
                run_id=root.name,
                workspace=str(root),
                job_id="13",
                started_at=stamp,
                g2_sha256=g2,
            ),
        )
        timings = {}
        for q in self.plan["query_ids"]:
            filename = fp.PILOT_DIR + "/retrieval_measured/" + q + ".json"
            self.save(
                filename,
                dict(
                    query_id=q,
                    retrieval_ms=10,
                    document_ids=["doc0", "doc1", "doc2"],
                    scores=[0.8, 0.7, 0.6],
                    remeasured_scores=[0.8, 0.7, 0.6],
                ),
            )
            timings[q] = file_sha256(root / filename)
        code = [
            str(p.relative_to(root)) for p in (root / "src/rag_thesis").glob("*.py")
        ]
        config = {
            **fp.PILOT_SETTINGS,
            "code_commit": None,
            "prepared_manifest_sha256": ph,
            "retrieval_manifest_sha256": rh,
            "assets_sha256": fp.VERSION_PINS["configs/assets.json"],
            "environment_sha256": fp.VERSION_PINS["requirements.lock.txt"],
            "code_sha256": fp._hashes(root, [*code, "scripts/run_pilot.py"]),
            "G2_gate_sha256": g2,
            "prompt_sha256": prompts,
        }
        self.save(fp.PILOT_DIR + "/planning.json", dict(plan=self.plan, config=config))
        config = {**config, "retrieval_timing_sha256": timings}
        identity = sha256(
            json.dumps(
                dict(plan=self.plan, config=config), ensure_ascii=False, sort_keys=True
            ).encode()
        ).hexdigest()
        self.save(
            fp.PILOT_DIR + "/manifest.json",
            dict(run_config_id=identity, plan=self.plan, config=config),
        )
        self.save(
            fp.PILOT_DIR + "/events/worker-ab.json",
            dict(event="worker_ready", pid=41, startup_ms=500),
        )
        self.save(
            fp.PILOT_DIR + "/events/warmup-ab.json",
            dict(
                pid=41,
                dtype="torch.bfloat16",
                device="NVIDIA RTX 4000 Ada Generation",
                recorded_at=stamp,
                calls_excluded_from_research_latency=[
                    dict(query_id=q, stage=stage)
                    for q in self.plan["warmup_query_ids"]
                    for stage in ("answer", "abstain", "sufficiency")
                ],
            ),
        )
        self.save(
            fp.PILOT_DIR + "/events/bge-warmup-ab.json",
            dict(
                query_ids=self.plan["warmup_query_ids"],
                calls=5,
                excluded_from_research_latency=True,
            ),
        )
        predictions = []
        calls = 0

        def generate(messages, max_new_tokens, timeout_s):
            nonlocal calls
            calls += 1
            if calls <= timeout_count:
                elapsed = 300000.0 + calls
                self.save(
                    f"{fp.PILOT_DIR}/events/worker-{calls}.json",
                    dict(event="timeout", elapsed_ms=elapsed),
                )
                return GenerationResult("", "timeout", None, None, elapsed, "timeout")
            reason = "max_tokens" if calls <= error_count else "eos"
            if calls <= model_runtime_count:
                reason = "runtime_error"
            result = GenerationResult(
                '{"sufficient":true}' if max_new_tokens == 32 else "답",
                reason,
                7,
                2,
                calls * 1.0,
            )
            self.save(
                f"{fp.PILOT_DIR}/events/model-call-{calls}.json",
                dict(
                    recorded_at=stamp,
                    pid=41,
                    max_new_tokens=max_new_tokens,
                    finish_reason=reason,
                    input_tokens=7,
                    output_tokens=2,
                    elapsed_ms=result.elapsed_ms,
                ),
            )
            return result

        scored = tuple(
            ScoredDocument(Document(**d), s) for d, s in zip(docs, [0.8, 0.7, 0.6])
        )
        queries = {q["query_id"]: Query(**q) for q in self.queries}
        for ix, task in enumerate(self.plan["tasks"]):
            key, s = task["query_id"], task["strategy"]
            r = run_strategy(
                queries[key],
                Retrieval(key, scored, 10),
                s,
                self.plan["tau"],
                generate,
                run_config_id=identity,
            )
            predictions.append(r)
            prefix = f"{fp.PILOT_DIR}/attempts/{ix:032x}"
            self.save(
                prefix + "-started.json",
                dict(
                    query_id=key, strategy=s, run_config_id=identity, started_at=stamp
                ),
            )
            self.save(
                prefix + "-completed.json",
                dict(
                    query_id=key,
                    strategy=s,
                    run_config_id=identity,
                    completed_at=stamp,
                    status=r.status,
                ),
            )
        (root / fp.PILOT_DIR / "predictions.jsonl").write_text(
            "".join(
                json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in predictions
            )
        )
        self.save(
            self.report_name,
            dict(
                hostname="gpu1-pod-13",
                phase="pilot",
                passed=True,
                run_dir=str(root / fp.PILOT_DIR),
                started_at=stamp,
                run_config_id=identity,
                costs=pilot_cost_report(predictions),
                completed_predictions=160,
            ),
        )

    def publish(self, error_count=0):
        self.produce(error_count)
        value = fp._pilot_basis(self.root, self.report_name)
        self.save(fp.FRESH_PILOT, value)
        return fp.verify_fresh_pilot(self.root)


class FreshPilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fix = FreshPilotFixture(
            Path(self.tmp.name) / "korean-rag-thesis-fresh-fixture"
        )
        self.root = self.fix.root
        self.enterContext(self.fix.pin())

    def test_fresh_160_with_8_errors_passes_without_any_historical_prediction(self):
        result = self.fix.publish(8)
        self.assertEqual(
            (result["terminal_count"], result["error_rate"], result["job_id"]),
            (160, 0.05, "13"),
        )
        self.assertFalse((self.root / "runs/pilot-v2").exists())

    def test_missing_measured_warmup_blocks_gate(self):
        self.fix.produce()
        (self.root / fp.PILOT_DIR / "events/warmup-ab.json").unlink()
        with self.assertRaisesRegex(ValueError, "warmup_missing"):
            fp._pilot_basis(self.root, self.fix.report_name)

    def test_model_returned_runtime_error_with_observed_tokens_is_counted(self):
        self.fix.produce(model_runtime_count=1)
        record = fp._pilot_basis(self.root, self.fix.report_name)
        self.assertEqual((record["error_rate"], record["timeouts"]), (1 / 160, 0))

    def test_ninth_error_fails_before_gate_publication(self):
        self.fix.produce(9)
        with self.assertRaisesRegex(ValueError, "limit"):
            fp._pilot_basis(self.root, self.fix.report_name)
        self.assertFalse((self.root / fp.FRESH_PILOT).exists())

    def test_two_timeouts_fail_even_when_total_error_rate_is_low(self):
        self.fix.produce(timeout_count=2)
        with self.assertRaisesRegex(ValueError, "limit"):
            fp._pilot_basis(self.root, self.fix.report_name)
        self.assertFalse((self.root / fp.FRESH_PILOT).exists())

    def test_restarting_foreign_or_partial_pilot_never_rebrands_it(self):
        directory = self.root / fp.PILOT_DIR
        directory.mkdir(parents=True)
        (directory / "predictions.jsonl").write_text("external run")
        with self.assertRaisesRegex(ValueError, "foreign"):
            fp._start_pilot(self.root, "16")
        self.assertFalse((self.root / fp.ORIGIN).exists())

    def test_mutated_prediction_missing_or_duplicate_rejected(self):
        self.fix.publish()
        path = self.root / fp.PILOT_DIR / "predictions.jsonl"
        rows = path.read_bytes().splitlines(keepends=True)
        for payload in (b"".join(rows[:-1]), b"".join(rows + [rows[0]])):
            path.write_bytes(payload)
            with self.assertRaises(ValueError):
                fp.verify_fresh_pilot(self.root)

    def test_missing_actual_call_and_foreign_old_gate_rejected(self):
        self.fix.publish()
        calls = self.root / fp.PILOT_DIR / "events/model-call-1.json"
        old = calls.read_bytes()
        calls.unlink()
        with self.assertRaisesRegex(ValueError, "pilot_call"):
            fp.verify_fresh_pilot(self.root)
        calls.write_bytes(old)
        shutil.copyfile(self.root / fp.FRESH_RETRIEVAL, self.root / fp.G1_COMPAT)
        with self.assertRaisesRegex(ValueError, "environment"):
            fp.verify_fresh_pilot(self.root)

    def test_current_embedding_payload_changed_after_audit_is_detected(self):
        self.fix.publish()
        (self.root / fp.EMBEDDINGS / "documents/shard-00000000.npz").write_bytes(
            b"changed"
        )
        with self.assertRaisesRegex(ValueError, "hash_mismatch"):
            fp.verify_fresh_pilot(self.root)

    def test_old_workspace_origin_or_changed_report_disallowed(self):
        self.fix.publish()
        origin = self.fix.read(fp.ORIGIN)
        self.fix.save(fp.ORIGIN, {**origin, "workspace": "old"})
        with self.assertRaisesRegex(ValueError, "origin"):
            fp.verify_fresh_pilot(self.root)
        self.fix.save(fp.ORIGIN, origin)
        rpt = self.fix.read(self.fix.report_name)
        self.fix.save(self.fix.report_name, {**rpt, "run_dir": "runs/pilot-v2"})
        with self.assertRaisesRegex(ValueError, "job_or_origin"):
            fp.verify_fresh_pilot(self.root)

    def test_environment_worker_publishes_current_probe_only_and_refuses_old_alias(
        self,
    ):
        self.fix.produce()
        probe = self.fix.read(fp.FRESH_ENV)["probe"]
        (self.root / fp.FRESH_ENV).unlink()
        with (
            patch.dict(sys.modules, torch=object()),
            patch("rag_thesis.experiment_io.verify_execution_environment"),
            patch("rag_thesis.gpu_probe.probe_cuda", return_value=probe),
            patch.object(fp.platform, "node", return_value="gpu1-pod-55"),
        ):
            with self.assertRaisesRegex(ValueError, "preexisting"):
                fp.environment(self.root, "55")
            (self.root / fp.G1_COMPAT).unlink()
            result = fp.environment(self.root, "55")
            self.assertEqual((result["job_id"], result["probe"]), ("55", probe))
            self.assertEqual(fp.environment(self.root, "56"), result)
            self.assertEqual(
                (self.root / fp.G1_COMPAT).read_bytes(),
                (self.root / fp.FRESH_ENV).read_bytes(),
            )

    def test_retrieval_worker_reuses_fully_verified_inputs_and_publishes_after_current_audit(
        self,
    ):
        self.fix.produce()
        prior = self.fix.read(fp.FRESH_RETRIEVAL)
        audit = self.fix.read(prior["audit_report"])
        (self.root / fp.FRESH_RETRIEVAL).unlink()

        def run_audit(argv, *, check, cwd):
            self.assertEqual(
                (Path(argv[2]).name, check, cwd),
                ("audit_retrieval.py", True, self.root),
            )
            self.fix.save(
                "diagnostics/retrieval-audit-" + "3" * 32 + ".json",
                {**audit, "hostname": "gpu1-pod-14"},
            )

        with (
            patch.object(fp.subprocess, "run", side_effect=run_audit),
            patch.object(fp.platform, "node", return_value="gpu1-pod-14"),
        ):
            gate = fp.retrieval(self.root, "14")
        self.assertEqual((gate["gate_id"], gate["job_id"]), ("G2", "14"))
        self.assertEqual(fp.verify_retrieval(self.root), gate)

    def test_pilot_worker_publishes_after_verified_run_and_is_idempotent(self):
        self.fix.produce()
        report = self.fix.read(self.fix.report_name)
        (self.root / self.fix.report_name).unlink()

        def run_pilot(argv, *, check, cwd):
            self.assertEqual(
                (Path(argv[2]).name, check, cwd), ("run_pilot.py", True, self.root)
            )
            self.assertEqual(argv[-2:], ["--g2-gate", fp.FRESH_RETRIEVAL])
            self.fix.save(self.fix.report_name, report)

        with patch.object(fp.subprocess, "run", side_effect=run_pilot) as run:
            work = fp.pilot(self.root, "13")
            self.assertEqual(fp.pilot(self.root, "14"), work)
            self.assertEqual(run.call_count, 1)

    def test_local_entry_refuses_without_creating_output(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(SOURCE / "scripts/fresh_pilot_v24.py"),
                "environment",
                "--root",
                str(self.root),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("학교 GPU Job", proc.stderr)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
