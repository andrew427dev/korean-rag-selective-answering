"""Synthetic SSD end-to-end closure tests. No accepted school evidence or real validations."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rag_thesis import (
    execution_v24 as ex,
    sealed_complete_v24 as finish,
    sealed_worker_v24 as sw,
)
from test_sealed_worker_v24 import OPENSSL, keypair
from test_v24_sealed_receive import store


class SealedCompletionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "synthetic-run"
        self.root.mkdir(mode=0o700)
        (self.root / "diagnostics").mkdir(mode=0o700)
        (self.root / ex.G5A).write_text("synthetic-gate-fixture")
        self.op = self.root / finish.OP
        self.op.mkdir(mode=0o700)
        issuer, pub = keypair(self.op, "issuer")
        recipient, rec = keypair(self.op, "recipient")
        for k in (issuer, recipient):
            k.chmod(0o600)
        self.nonce = "a" * 32
        self.auth = "e0" * 32
        (self.op / "auth.hex").write_text(self.auth)
        (self.op / "auth.hex").chmod(0o600)
        self.tasks = [
            {"query_id": "fake-" + str(q), "strategy": s}
            for q in range(1200)
            for s in "ABCD"
        ]
        self.gate = {
            "execution_mode": "sealed_ssd_v24",
            "gate_id": "G5a",
            "status": "passed",
            "run_id": "synthetic-run",
            "sealed_tasks": self.tasks,
            "sealed_origin": str(self.root),
            "checked_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
            "source_sha256": "1" * 64,
            "issuer_sha256": finish.file_sha256(pub),
            "recipient_sha256": finish.file_sha256(rec),
            "auth_key_sha256": sw.digest(bytes.fromhex(self.auth)),
            "parent_plan_path": ex.PARENT,
            "parent_plan_sha256": "2" * 64,
        }
        gate_hash = finish.file_sha256(self.root / ex.G5A)
        self.binding = finish._binding(self.gate, gate_hash)
        for boundary in (
            # Keep the archived macOS operator unchanged; run real fixture crypto
            # with the platform-specific OpenSSL used to create these test keys.
            patch.object(finish, "OPENSSL", OPENSSL),
            patch.object(finish, "_local", side_effect=lambda p: Path(p)),
            patch.object(ex, "load_g5a", return_value=self.gate),
        ):
            boundary.start()
            self.addCleanup(boundary.stop)

    def test_genuine_method_required_before_making_an_operator_folder(self):
        with patch.object(
            ex, "load_g5a", side_effect=ValueError("school_preflight_missing")
        ):
            with self.assertRaisesRegex(ValueError, "school_preflight_missing"):
                finish.register_job(self.root, "42", self.nonce)
        self.assertFalse((self.op / "dispatches").exists())

    def test_unique_dispatch_observed_scheduler_and_idempotence(self):
        receipt = finish.register_job(self.root, "42", self.nonce)
        self.assertEqual(finish.register_job(self.root, "42", self.nonce), receipt)
        with self.assertRaisesRegex(ValueError, "duplicate_job"):
            finish.register_job(self.root, "42", "b" * 32)
        sched = {
            "job_id": "42",
            "state": "FAILED",
            "exit_code": "1:0",
            "started_at": receipt["issued_at"],
            "ended_at": datetime.now(timezone.utc).isoformat(),
        }
        b = sw.canonical(sched)
        with self.assertRaisesRegex(ValueError, "unverified_scheduler_evidence"):
            finish.record_job_observation(self.root, self.nonce, b, "0" * 64)
        finish.record_job_observation(self.root, self.nonce, b, sw.digest(b))
        changed = sw.canonical({**sched, "state": "TIMEOUT"})
        with self.assertRaisesRegex(ValueError, "immutable_sealed_file_changed"):
            finish.record_job_observation(
                self.root, self.nonce, changed, sw.digest(changed)
            )

    def test_dispatch_opens_only_with_frozen_keys_and_no_persisted_request(self):
        finish.register_job(self.root, "42", self.nonce)
        checkpoint = {
            "hashes": {},
            "receipts": [],
            "run_config_id": sw.digest(sw.canonical(self.binding)),
        }
        with patch.object(finish, "_recover", return_value=(checkpoint, {}, {})):
            signed = finish.dispatch_bytes(self.root, self.nonce)
            request = sw.verify_request(
                signed, (self.op / "issuer.pem").read_bytes(), finish.OPENSSL
            )
            self.assertEqual(request["binding"], self.binding)
            self.assertEqual(request["auth_key"], self.auth)
            self.assertFalse(
                any(
                    self.auth.encode() in f.read_bytes()
                    for f in (self.op / "dispatches").rglob("*")
                    if f.is_file()
                )
            )
        (self.op / "auth.hex").write_text("12" * 32)
        with patch.object(finish, "_recover", return_value=(checkpoint, {}, {})):
            with self.assertRaisesRegex(ValueError, "private_run_key_mismatch"):
                finish.dispatch_bytes(self.root, self.nonce)

    def test_signed_closure_verified_again_and_modified_prediction_rejected(self):
        # Isolate final publication from the already separately exercised crypto intake.
        spool = self.op / "ciphertexts"
        spool.mkdir(mode=0o700)
        rows = [
            {"query_id": t["query_id"], "strategy": t["strategy"], "status": "abstain"}
            for t in self.tasks
        ]
        result = {
            "predictions": rows,
            "hashes": {},
            "run_config_id": sw.digest(sw.canonical(self.binding)),
        }
        with patch.object(finish, "_recover", return_value=(result, {}, {})):
            record = finish.publish_complete(self.root)
            self.assertEqual(finish.publish_complete(self.root), record)
        self.assertEqual(record["terminal_count"], 4800)
        path = self.root / record["predictions_path"]
        with path.open("ab") as handle:
            handle.write(b"synthetic modification")
        with self.assertRaisesRegex(ValueError, "final_predictions_changed"):
            finish.load_complete(self.root, ex.G6)

    def test_full_1200_by_four_in_memory_authenticated_receipt_semantics(self):
        from dataclasses import asdict
        from rag_thesis.contracts import (
            Query,
            Document,
            Retrieval,
            ScoredDocument,
            GenerationResult,
        )
        from rag_thesis.strategies import run_strategy

        config = sw.digest(sw.canonical(self.binding))
        secret = bytes.fromhex(self.auth)
        validator = sw.ReceiptValidator(self.binding, self.auth)
        ciphertexts = {}

        def add(kind, sequence, attempt, data):
            record = {
                "protocol": sw.PROTOCOL,
                "run_id": self.binding["run_id"],
                "run_config_id": config,
                "job_nonce": self.nonce,
                "kind": kind,
                "sequence": sequence,
                "attempt_id": attempt,
                "data": data,
            }
            # Transport here is intentionally transparent. The separate subprocess receiver suite
            # exercises real CMS encryption while this case checks full-cohort ordering and MACs.
            name = validator.name(record)
            ciphertexts[name] = sw.canonical(
                {"record": record, "mac": sw._mac(secret, "record", record)}
            )

        hits = {}
        documents = tuple(
            ScoredDocument(Document(str(i), "합성 지문"), score)
            for i, score in enumerate((0.9, 0.7, 0.5))
        )

        def generate(messages, max_new_tokens, timeout_s):
            raw = '{"sufficient": true}' if max_new_tokens == 32 else "합성 답변"
            return GenerationResult(raw, "eos", 10, 2, 1.25)

        issued = datetime.now(timezone.utc).isoformat()
        for i, t in enumerate(self.tasks):
            q, strategy = t["query_id"], t["strategy"]
            if q not in hits:
                hits[q] = {
                    "query_id": q,
                    "document_ids": ["0", "1", "2"],
                    "scores": [0.9, 0.7, 0.5],
                }
                add(
                    "measurement",
                    i // 4,
                    None,
                    {
                        **hits[q],
                        "remeasured_scores": [0.9, 0.7, 0.5],
                        "retrieval_ms": 2.0,
                    },
                )
            attempt = f"{i:032x}"
            add(
                "attempt",
                i,
                attempt,
                {"key": t, "started_at": issued, "scheduler_job_id": "42"},
            )
            prediction = run_strategy(
                Query(q, "합성 질문", "0"),
                Retrieval(q, documents, 2.0),
                strategy,
                ex.TAU,
                generate,
                run_config_id=config,
            )
            add(
                "terminal",
                i,
                attempt,
                {"key": t, "prediction": asdict(prediction), "events": []},
            )
        result = store.verify_checkpoint(
            binding=self.binding,
            fixed_tasks=self.tasks,
            hits=hits,
            issued_nonces={self.nonce},
            auth_key=self.auth,
            ciphertexts=ciphertexts,
            previous_hashes={},
            decrypt=lambda blob: blob,
            require_complete=True,
        )
        self.assertEqual(
            result["count"],
            dict(
                tasks=4800, measurements=1200, attempts=4800, terminals=4800, failures=0
            ),
        )
        self.assertEqual(
            [(r["query_id"], r["strategy"]) for r in result["predictions"]],
            [(t["query_id"], t["strategy"]) for t in self.tasks],
        )
        self.assertFalse(result["human_release_authorized"])
