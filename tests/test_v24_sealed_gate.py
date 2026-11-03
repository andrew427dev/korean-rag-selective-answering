"""Only synthetic school receipts, keys, samples and review rows; no real study gate."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from rag_thesis import (
    execution_v24 as ex,
    sealed_gate_v24 as gate,
    sealed_basis_v24 as basis,
)
from rag_thesis import local_review_v24 as local
from rag_thesis.artifacts import file_sha256
from rag_thesis.review_store_v24 import read_inputs, transact
from test_sealed_worker_v24 import keypair, openssl
import test_v24_sealed_basis as stage_fixture


def dump(path, value):
    path.write_text(json.dumps(value) + "\n")


class SealedGateTests(unittest.TestCase):
    def setUp(self):
        f = stage_fixture.SealedBasisTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        base = self.base = f.base
        self.root = base / "output/research-private/sealed-runs-v24/sealed-run-fixture"
        source = base / "dedicated-method"
        expected_files = (
            basis.SEALED_METHOD_FILES
            | ex.REQUIRED_METHOD_FILES
            | {
                "src/rag_thesis/sealed_gate_v24.py",
                "tests/test_v24_sealed_gate.py",
                "prompts/fixture.txt",
            }
        )
        for name in expected_files:
            dest = source / name
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            dest.write_text("synthetic method file\n")
        stack = f.f.fx.stack
        stack.enter_context(
            patch.object(
                gate, "__file__", str(source / "src/rag_thesis/sealed_gate_v24.py")
            )
        )
        stack.enter_context(patch.object(local, "PROJECT", base))
        self.key, cert = keypair(base, "method-only-fixture")
        self.signer = cert
        recipient = hashlib.sha256(b"synthetic second certificate").hexdigest()
        req = basis.request_contract(
            f.origin,
            str(f.origin.with_name("worker-new")),
            gate.source_digest(source),
            recipient,
            "e" * 32,
            method_sha=ex.digest(ex.code_hashes(source)),
            issuer_sha=file_sha256(cert),
        )
        request = base / "request.json"
        dump(request, req)
        evidence = self.ev = base / "school-fixture"
        evidence.mkdir(mode=0o700)
        ids = req["public_train_warmup_ids"]
        minimum = ex._regression_requirements(True)[1]
        modules = [*ex._regression_requirements(True)[0], *basis.SEALED_CASES]
        (evidence / "tests.log").write_text(
            "\n".join(modules) + f"\nRan {minimum} tests in 1.0s\n\nOK\n"
        )
        dump(
            evidence / "warmups.json",
            {
                "gpu": "RTX 4000 Ada",
                "qwen_dtype": "bfloat16",
                "bge_dtype": "float32",
                "warmup_ids": ids,
                "calls": [
                    {"query_id": q, "stage": s}
                    for q in ids
                    for s in ("answer", "abstain", "sufficiency")
                ],
                "retrieval_ms": {q: 1.0 for q in ids},
                "synthetic_finish_reason": "eos",
                "synthetic_output_tokens": 2,
            },
        )
        storage = {
            "format": "sealed-integrated-storage-v1",
            "request_sha256": ex.digest(req),
            **{
                k: req[k]
                for k in ("recipient_sha256", "issuer_sha256", "release_sha256")
            },
            "real_inputs_used": False,
            "interrupt_job": "7701",
            "resume_job": "7702",
            "normal_verified": 4,
            "resumed_verified": 4,
            "plaintext_matches": 0,
            "tamper_rejected": True,
            "first_ciphertext_unchanged": True,
            **dict.fromkeys(
                (
                    "interrupt_scheduler_sha256",
                    "resume_scheduler_sha256",
                    "resume_checkpoint_sha256",
                    "control_checkpoint_sha256",
                    "first_cipher_before",
                    "first_cipher_after",
                ),
                "b" * 64,
            ),
            **dict.fromkeys(
                (
                    "interrupt_started_at",
                    "interrupt_ended_at",
                    "resume_started_at",
                    "resume_ended_at",
                ),
                req["issued_at"],
            ),
        }
        dump(evidence / "synthetic-storage.json", storage)
        shutil.copyfile(cert, evidence / "issuer.pem")
        (evidence / "storage-attestation.cms").write_bytes(self.sign(storage))
        from rag_thesis.sealed_school_preflight_v24 import FILES

        stamp = datetime.now(timezone.utc).isoformat()
        dump(
            evidence / "receipt.json",
            {
                "format": req["format"],
                "request_sha256": ex.digest(req),
                "release_sha256": req["release_sha256"],
                "recipient_sha256": recipient,
                "job_id": "7703",
                "hostname": "gpu3-pod-7703",
                "checked_at": stamp,
                "origin_workspace": req["origin_workspace"],
                "worker_workspace": req["worker_workspace"],
                "verified_origin_sha256": basis.PILOT_SHA,
                "evidence_sha256": {n: file_sha256(evidence / n) for n in FILES},
            },
        )
        dump(
            evidence / "scheduler.json",
            {
                "job_id": "7703",
                "state": "COMPLETED",
                "exit_code": "0:0",
                "started_at": stamp,
                "ended_at": stamp,
            },
        )
        basis.prepare(f.origin, f.frozen, f.dest)
        self.setup = {
            "origin": str(f.origin),
            "frozen": str(f.frozen),
            "staging": str(f.dest),
            "release": str(source),
            "request": str(request),
            "request_sha256": file_sha256(request),
            "evidence": str(evidence),
            "receipt_sha256": file_sha256(evidence / "receipt.json"),
            "scheduler_sha256": file_sha256(evidence / "scheduler.json"),
            "issuer_sha256": file_sha256(cert),
            "recipient_sha256": recipient,
            "auth_key_sha256": "a" * 64,
        }

        gate.register_authority(self.root, self.setup)

    def sign(self, value):
        return openssl(
            [
                "cms",
                "-sign",
                "-binary",
                "-nodetach",
                "-outform",
                "DER",
                "-signer",
                str(self.signer),
                "-inkey",
                str(self.key),
            ],
            json.dumps(value).encode(),
        )

    def publish(self):
        signed = self.sign(gate.make_intent(self.root, self.setup))
        result = gate.publish_method(self.root, self.setup, signed)
        return signed, result

    def test_signed_g5a_enables_first_ten_only_through_verified_ledger(self):
        signed, g = self.publish()
        self.assertEqual(gate.publish_method(self.root, self.setup, signed), g)
        self.assertEqual(ex.load_g5a(self.root, ex.G5A), g)
        self.assertEqual(
            (
                len(g["sealed_tasks"]),
                len(set(t["query_id"] for t in g["sealed_tasks"])),
            ),
            (4800, 1200),
        )
        self.assertEqual(g["execution_mode"], "sealed_ssd_v24")
        self.assertFalse((self.root / "검수함").exists())
        self.assertFalse((self.root / ex.PACKAGE / "review/first10.json").exists())
        self.assertFalse((self.root / ex.G6).exists())
        with self.assertRaises(ValueError):
            local.local_action(self.root, ex.G5A, None, "forms", "unreleased")
        req = json.dumps(
            {
                "phase": "context",
                "remaining_minutes": 300,
                "renewed_human_confirmation": False,
            }
        )
        batch = transact(self.root, ex.G5A, None, "gate-fixture-first", "release", req)
        self.assertEqual(len(batch["items"]), 10)
        local.local_action(self.root, ex.G5A, None, "forms", "gate-fixture-first")
        sheet = (self.root / local.LOCATION).read_text()
        self.assertEqual(sheet.count("### 지문 "), 30)
        self.assertNotIn("검수할 답변", sheet)
        self.assertFalse((Path(self.setup["staging"]) / ex.G5A).exists())
        review, _ = read_inputs(self.root, ex.G5A)
        self.assertFalse(review.received)

    def test_preflight_and_unsigned_intent_do_not_issue_real_method(self):
        intent = gate.make_intent(self.root, self.setup)
        self.assertFalse(self.root.exists())
        for invalid in (
            b"unsigned",
            self.sign({**intent, "root": "/mismatched"}),
            (self.ev / "storage-attestation.cms").read_bytes(),
        ):
            with self.assertRaises((ValueError, KeyError)):
                gate.publish_method(self.root, self.setup, invalid)
            self.assertFalse(self.root.exists())
        with self.assertRaises(ValueError):
            gate.make_intent(self.root, {**self.setup, "receipt_sha256": "0" * 64})
        self.root.mkdir(mode=0o700, parents=True)
        (self.root / "already-used").write_text("keep")
        with self.assertRaises((ValueError, FileNotFoundError)):
            gate.publish_method(self.root, self.setup, self.sign(intent))
        self.assertEqual([p.name for p in self.root.iterdir()], ["already-used"])

    def test_copy_and_receipt_tamper_cannot_open_a_batch(self):
        self.publish()
        items = self.root / ex.ITEMS
        raw = items.read_bytes()
        items.write_bytes(raw + b" ")
        with self.assertRaises(ValueError):
            ex.load_g5a(self.root, ex.G5A)
        items.write_bytes(raw)
        sig = self.ev / "storage-attestation.cms"
        sig.write_bytes(sig.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            read_inputs(self.root, ex.G5A)
        self.assertFalse((self.root / "검수함").exists())

    def test_legacy_plaintext_runner_cannot_use_sealed_gate(self):
        self.publish()
        with self.assertRaisesRegex(ValueError, "sealed_mode_requires_encrypted"):
            ex.run_final(self.root, ex.G5A)
        self.assertFalse((self.root / ex.RUN).exists())
