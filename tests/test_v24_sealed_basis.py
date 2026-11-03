"""All inputs are synthetic. No real validation IDs, school Job, or human review."""

from contextlib import redirect_stdout
from datetime import datetime, timezone
import importlib.util
import io
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import MagicMock, patch

from rag_thesis import (
    execution_v24 as ex,
    fresh_basis_v24 as basis,
    sealed_basis_v24 as sb,
)
from rag_thesis.artifacts import file_sha256
from rag_thesis.contracts import GenerationResult
from rag_thesis import sealed_school_preflight_v24 as pre
from test_sealed_worker_v24 import keypair, openssl
from rag_thesis.fresh_pilot_v24 import FRESH_PILOT
from test_v24_fresh_execution import FreshFinal


SOURCE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "sealed_basis_cli", SOURCE / "scripts/prepare_sealed_basis_v24.py"
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class SealedBasisTests(unittest.TestCase):
    def setUp(self):
        self.f = FreshFinal(self)
        self.origin = self.f.root
        self.base = Path(self.f.fx.tmp.name).resolve()
        self.f.fx.stack.enter_context(patch.object(sb, "PROJECT", self.base))
        self.f.fx.stack.enter_context(
            patch.object(sb, "PILOT_SHA", file_sha256(self.origin / FRESH_PILOT))
        )
        self.frozen = self.base / "ssd-calibration"
        self.dest = self.base / "ssd-staging"
        record = json.loads((self.origin / basis.G4B_RECORD).read_bytes())
        for rel in (
            set(record["evidence_sha256"])
            | set(basis.FIXED)
            | {
                "recovery-history/design-v24.md",
                "recovery-history/annotation-guide-v24.md",
                "runs/evaluator-pilot-v24-r2/report.json",
            }
        ):
            path = self.frozen / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.origin / rel, path)

    def request(self, issuer_sha="5" * 64):
        return sb.request_contract(
            self.origin,
            str(self.origin.with_name("worker-new")),
            "1" * 64,
            "2" * 64,
            "3" * 32,
            method_sha="4" * 64,
            issuer_sha=issuer_sha,
        )

    def test_stage_recomputes_pinned_inputs_without_exporting_first_batch_or_origin_writes(
        self,
    ):
        before = {p.relative_to(self.origin) for p in self.origin.rglob("*")}
        with redirect_stdout(io.StringIO()) as captured:
            cli.main(
                [
                    "stage",
                    "--origin",
                    str(self.origin),
                    "--frozen",
                    str(self.frozen),
                    "--destination",
                    str(self.dest),
                ]
            )
        self.assertEqual(
            json.loads(captured.getvalue()),
            {"status": "private_staging_only", "release_allowed": False},
        )
        meta = sb.prepare(self.origin, self.frozen, self.dest)
        self.assertEqual(meta, json.loads((self.dest / sb.BASIS_RECEIPT).read_bytes()))
        self.assertEqual(
            before, {p.relative_to(self.origin) for p in self.origin.rglob("*")}
        )
        for rel in (ex.G5A, ex.G6, ex.PACKAGE + "/review/first10.json"):
            self.assertFalse((self.dest / rel).exists())
            self.assertFalse((self.origin / rel).exists())
        self.assertEqual(
            len(json.loads((self.dest / ex.PARENT).read_bytes())["query_ids"]), 1200
        )
        plan = json.loads((self.dest / ex.SAMPLE).read_bytes())
        self.assertEqual(
            (len(plan["audit_query_ids"]), len(plan["repeat_query_ids"])), (60, 6)
        )
        item = self.dest / ex.ITEMS
        item.write_bytes(item.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            sb.prepare(self.origin, self.frozen, self.dest)

    def test_overlap_tampered_origins_and_unbound_preflight_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            sb.prepare(self.origin, self.frozen, self.origin / "staging")
        with self.assertRaisesRegex(ValueError, "separate_worker_root"):
            sb.request_contract(
                self.origin,
                str(self.origin),
                "0" * 64,
                "2" * 64,
                "3" * 32,
                method_sha="4" * 64,
                issuer_sha="5" * 64,
            )
        with self.assertRaisesRegex(ValueError, "ssd_project"):
            sb.prepare(self.base.parent, self.frozen, self.dest)
        raw = (self.origin / FRESH_PILOT).read_bytes()
        (self.origin / FRESH_PILOT).write_bytes(raw + b" ")
        with self.assertRaises(ValueError):
            sb.prepare(self.origin, self.frozen, self.dest)
        self.assertFalse(self.dest.exists())
        (self.origin / FRESH_PILOT).write_bytes(raw)
        gate = json.loads(raw)
        sample = self.origin / (gate["pilot_dir"] + "/manifest.json")
        sample.write_bytes(sample.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            sb.prepare(self.origin, self.frozen, self.dest)
        self.assertFalse(self.dest.exists())

    def test_receipt_checks_both_trusted_channels_and_cannot_issue_G5a(self):
        key, cert = keypair(self.base, "dummy-storage-attestor")
        req = self.request(file_sha256(cert))
        evidence = self.base / "public-job-receipt"
        evidence.mkdir()
        ids = req["public_train_warmup_ids"]
        modules, minimum = ex._regression_requirements(True)
        (evidence / "tests.log").write_text(
            "\n".join([*modules, *sb.SEALED_CASES])
            + f"\nRan {minimum} tests in 2.0s\n\nOK\n"
        )

        def save(name, value):
            (evidence / name).write_text(json.dumps(value) + "\n")

        save(
            "warmups.json",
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
                "retrieval_ms": {q: 2.0 for q in ids},
                "synthetic_finish_reason": "eos",
                "synthetic_output_tokens": 3,
            },
        )
        storage = {
            "format": "sealed-integrated-storage-v1",
            "request_sha256": ex.digest(req),
            "recipient_sha256": req["recipient_sha256"],
            "issuer_sha256": req["issuer_sha256"],
            "release_sha256": req["release_sha256"],
            "real_inputs_used": False,
            "interrupt_job": "981",
            "resume_job": "982",
            "normal_verified": 4,
            "resumed_verified": 4,
            "plaintext_matches": 0,
            "tamper_rejected": True,
            "first_ciphertext_unchanged": True,
            **{
                field: "a" * 64
                for field in (
                    "interrupt_scheduler_sha256",
                    "resume_scheduler_sha256",
                    "resume_checkpoint_sha256",
                    "control_checkpoint_sha256",
                    "first_cipher_before",
                    "first_cipher_after",
                )
            },
        }
        storage.update(
            dict.fromkeys(
                (
                    "interrupt_started_at",
                    "interrupt_ended_at",
                    "resume_started_at",
                    "resume_ended_at",
                ),
                req["issued_at"],
            )
        )
        save("synthetic-storage.json", storage)
        shutil.copyfile(cert, evidence / "issuer.pem")
        signed = openssl(
            [
                "cms",
                "-sign",
                "-binary",
                "-nodetach",
                "-outform",
                "DER",
                "-signer",
                str(cert),
                "-inkey",
                str(key),
            ],
            json.dumps(storage).encode(),
        )
        (evidence / "storage-attestation.cms").write_bytes(signed)
        stamp = datetime.now(timezone.utc).isoformat()
        report = {
            "format": req["format"],
            "request_sha256": ex.digest(req),
            "release_sha256": req["release_sha256"],
            "recipient_sha256": req["recipient_sha256"],
            "job_id": "987",
            "hostname": "gpu3-pod-987",
            "checked_at": stamp,
            "origin_workspace": req["origin_workspace"],
            "worker_workspace": req["worker_workspace"],
            "verified_origin_sha256": sb.PILOT_SHA,
            "evidence_sha256": {p: file_sha256(evidence / p) for p in pre.FILES},
        }
        save("receipt.json", report)
        save(
            "scheduler.json",
            {
                "job_id": "987",
                "state": "COMPLETED",
                "exit_code": "0:0",
                "started_at": stamp,
                "ended_at": stamp,
            },
        )

        def check(r=req):
            return sb.check_public_receipt(
                r,
                evidence,
                file_sha256(evidence / "receipt.json"),
                file_sha256(evidence / "scheduler.json"),
            )

        self.assertEqual(
            check(),
            {
                "public_preflight_verified": True,
                "research_gate_issued": False,
                "release_allowed": False,
            },
        )
        with self.assertRaisesRegex(ValueError, "request_mismatch"):
            check({**req, "challenge": "4" * 32})
        with self.assertRaises(ValueError):
            sb.check_public_receipt(
                req, evidence, "0" * 64, file_sha256(evidence / "scheduler.json")
            )
        with self.assertRaises(ValueError):
            sb.check_public_receipt(
                req, evidence, file_sha256(evidence / "receipt.json"), "0" * 64
            )
        cms_file = evidence / "storage-attestation.cms"
        signed = cms_file.read_bytes()
        cms_file.write_bytes(signed[:-9])
        report["evidence_sha256"][cms_file.name] = file_sha256(cms_file)
        save("receipt.json", report)
        with self.assertRaisesRegex(ValueError, "cms_operation_failed"):
            check()
        cms_file.write_bytes(signed)
        report["evidence_sha256"][cms_file.name] = file_sha256(cms_file)
        issuer_file = evidence / "issuer.pem"
        issuer = issuer_file.read_bytes()
        issuer_file.write_bytes(issuer + b" ")
        report["evidence_sha256"][issuer_file.name] = file_sha256(issuer_file)
        save("receipt.json", report)
        with self.assertRaisesRegex(ValueError, "issuer_changed"):
            check()
        issuer_file.write_bytes(issuer)
        report["evidence_sha256"][issuer_file.name] = file_sha256(issuer_file)
        save("receipt.json", report)
        wrong_warm = json.loads((evidence / "warmups.json").read_bytes())
        wrong_warm["warmup_ids"] = [str(i) for i in range(5)]
        save("warmups.json", wrong_warm)
        report["evidence_sha256"]["warmups.json"] = file_sha256(
            evidence / "warmups.json"
        )
        save("receipt.json", report)
        with self.assertRaisesRegex(ValueError, "school_warmup"):
            check()
        save(
            "scheduler.json",
            {
                "job_id": "987",
                "state": "FAILED",
                "exit_code": "1:0",
                "started_at": stamp,
                "ended_at": stamp,
            },
        )
        with self.assertRaisesRegex(ValueError, "school_job"):
            check()
        self.assertFalse((evidence / ex.G5A).exists())

    def test_private_frozen_input_and_exact_package_are_enforced(self):
        sb.prepare(self.origin, self.frozen, self.dest)
        private_file = self.dest / ex.SAMPLE
        private_file.chmod(0o640)
        with self.assertRaisesRegex(ValueError, "permissions"):
            sb.prepare(self.origin, self.frozen, self.dest)
        private_file.chmod(0o600)
        (self.dest / "accidental-export.json").touch(mode=0o600)
        with self.assertRaisesRegex(ValueError, "prepared_basis_changed"):
            sb.prepare(self.origin, self.frozen, self.dest)
        threshold = self.frozen / ex.THRESHOLD
        threshold.write_bytes(threshold.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            sb.prepare(self.origin, self.frozen, self.base / "other-stage")
        self.assertFalse((self.base / "other-stage").exists())

    def test_request_contains_only_public_train_warmups_and_cannot_accept_a_symlink(
        self,
    ):
        req_path = self.base / "public-request.json"
        with redirect_stdout(io.StringIO()) as captured:
            cli.main(
                [
                    "request",
                    "--origin",
                    str(self.origin),
                    "--worker-root",
                    str(self.origin.with_name("fixture-worker")),
                    "--release-sha",
                    "1" * 64,
                    "--recipient-sha",
                    "2" * 64,
                    "--issuer-sha",
                    "5" * 64,
                    "--method-sha",
                    "4" * 64,
                    "--output",
                    str(req_path),
                ]
            )
        self.assertFalse(json.loads(captured.getvalue())["release_allowed"])
        public = json.loads(req_path.read_bytes())
        self.assertEqual(len(public["public_train_warmup_ids"]), 5)
        self.assertTrue(
            all(q.startswith("train-") for q in public["public_train_warmup_ids"])
        )
        self.assertNotIn("audit_query_ids", public)
        self.assertNotIn("query_ids", public)
        self.assertFalse(public["real_inputs_allowed"])
        link = self.base / "link"
        link.symlink_to(self.origin, target_is_directory=True)
        with self.assertRaises(ValueError):
            sb.prepare(link, self.frozen, self.dest)
        self.assertFalse(self.dest.exists())

    def test_school_collector_requires_integrated_signed_proof_before_any_writes(self):
        from test_sealed_worker_v24 import OPENSSL
        from hashlib import sha256

        key, cert = keypair(self.base, "dummy-school-proof")
        recipient = b"public dummy recipient"
        req = self.request(file_sha256(cert))
        req["recipient_sha256"] = sha256(recipient).hexdigest()
        release = Path(req["worker_workspace"])
        release.mkdir()
        dest = release / "diagnostics/sealed-public-preflight/one"

        def sign(obj):
            return openssl(
                [
                    "cms",
                    "-sign",
                    "-binary",
                    "-nodetach",
                    "-outform",
                    "DER",
                    "-signer",
                    str(cert),
                    "-inkey",
                    str(key),
                ],
                json.dumps(obj).encode(),
            )

        fake_old = {"normal_verified": 3, "resumed_verified": 3, "jobs": [342, 343]}
        stack = self.f.fx.stack
        stack.enter_context(patch.object(ex, "current_job", return_value="989"))
        stack.enter_context(
            patch.object(pre, "source_digest", return_value=req["release_sha256"])
        )
        stack.enter_context(
            patch.object(
                ex,
                "code_hashes",
                return_value=dict.fromkeys(sb.SEALED_METHOD_FILES, "e" * 64),
            )
        )
        stack.enter_context(
            patch.object(sb, "school_origin_check", return_value=self.f.proof)
        )
        stack.enter_context(patch.object(pre, "verify_execution_environment"))
        real_verifier = pre.verify_storage
        stack.enter_context(
            patch.object(
                pre,
                "verify_storage",
                side_effect=lambda r, s, i, o: real_verifier(r, s, i, OPENSSL),
            )
        )
        req["method_sha256"] = ex.digest(
            dict.fromkeys(sb.SEALED_METHOD_FILES, "e" * 64)
        )
        with self.assertRaisesRegex(ValueError, "integrated_storage"):
            pre.collect(
                req,
                self.origin,
                release,
                dest,
                sign(fake_old),
                cert.read_bytes(),
                recipient,
            )
        self.assertFalse(dest.exists())
        storage = {
            "format": "sealed-integrated-storage-v1",
            "request_sha256": ex.digest(req),
            "release_sha256": req["release_sha256"],
            "issuer_sha256": req["issuer_sha256"],
            "recipient_sha256": req["recipient_sha256"],
            "interrupt_job": "981",
            "resume_job": "982",
            "real_inputs_used": False,
            "normal_verified": 4,
            "resumed_verified": 4,
            "plaintext_matches": 0,
            "tamper_rejected": True,
            "first_ciphertext_unchanged": True,
            **{
                f: "e" * 64
                for f in [
                    "interrupt_scheduler_sha256",
                    "resume_scheduler_sha256",
                    "resume_checkpoint_sha256",
                    "control_checkpoint_sha256",
                    "first_cipher_before",
                    "first_cipher_after",
                ]
            },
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
        sig = sign(storage)
        testlog = "\n".join([*ex._regression_requirements(True)[0], *sb.SEALED_CASES])
        testlog += "\nRan 340 tests in 1.0s\n\nOK\n"

        def regression(release, path):
            path.write_text(testlog)
            sb._check_regression_text(testlog)

        stack.enter_context(patch.object(pre, "_regression", side_effect=regression))
        ids = req["public_train_warmup_ids"]
        warm = {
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
            "synthetic_output_tokens": 1,
        }
        stack.enter_context(patch.object(pre, "school_warmup", return_value=warm))
        stack.enter_context(
            patch.object(pre.platform, "node", return_value="gpu3-pod-989")
        )
        with patch.object(ex, "code_hashes", return_value={}):
            with self.assertRaisesRegex(ValueError, "submitted_school_sources"):
                pre.collect(
                    req, self.origin, release, dest, sig, cert.read_bytes(), recipient
                )
        with patch.object(pre, "source_digest", return_value="a" * 64):
            with self.assertRaisesRegex(ValueError, "submitted_school_sources"):
                pre.collect(
                    req, self.origin, release, dest, sig, cert.read_bytes(), recipient
                )
        self.assertFalse(dest.exists())
        response = pre.collect(
            req, self.origin, release, dest, sig, cert.read_bytes(), recipient
        )
        self.assertEqual(
            response,
            {
                "receipt_sha256": file_sha256(dest / "receipt.json"),
                "research_gate_issued": False,
                "release_allowed": False,
            },
        )
        self.assertEqual(
            set(p.name for p in dest.iterdir()), set(pre.FILES) | {"receipt.json"}
        )
        with self.assertRaises(FileExistsError):
            pre.collect(
                req, self.origin, release, dest, sig, cert.read_bytes(), recipient
            )
        self.assertFalse((release / ex.G5A).exists())

    def test_missing_receipt_receiver_or_review_tests_cannot_pass(self):
        suites = ex._regression_requirements(True)[0] + list(sb.SEALED_CASES)
        for omitted in (
            "test_v24_sealed_receive",
            "test_v24_local_review",
            "test_v24_sealed_runtime",
            "test_v24_sealed_canary",
        ):
            with (
                self.subTest(omitted=omitted),
                self.assertRaisesRegex(ValueError, "regression"),
            ):
                sb._check_regression_text(
                    "\n".join(m for m in suites if m != omitted)
                    + "\nRan 340 tests in 2.0s\n\nOK\n"
                )

    def test_producer_reads_memory_backend_events_and_disposes_after_failed_smoke(self):
        req = self.request()
        ids = req["public_train_warmup_ids"]
        backend = MagicMock()
        backend.inputs = {"warmup_ids": ids}
        backend.measure.return_value = {q: {"retrieval_ms": 1.25} for q in ids}
        worker = backend.open_generator.return_value
        worker.return_value = GenerationResult("1", "eos", 8, 1, 1.25)
        worker.events = [
            {
                "event": "qwen_warmup",
                "calls": 15,
                "finish_reasons": ["eos"] * 15,
                "dtype": "torch.bfloat16",
                "device": "NVIDIA RTX 4000 Ada Generation",
            }
        ]
        with patch(
            "rag_thesis.sealed_runtime_v24.SchoolMemoryBackend", return_value=backend
        ):
            result = pre.school_warmup(self.origin, self.base / "worker", req)
            sb._check_warmup(result, req)
            worker.return_value = GenerationResult("", "timeout", None, None, 1.0)
            with self.assertRaisesRegex(ValueError, "memory_warmup_missing"):
                pre.school_warmup(self.origin, self.base / "worker", req)
        self.assertEqual(worker.dispose.call_count, 2)
        self.assertEqual(result["retrieval_ms"], {q: 1.25 for q in ids})
        self.assertNotIn("raw_output", result)
