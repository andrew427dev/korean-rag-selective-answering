"""All scheduler records below are synthetic fixtures, never evidence of a school run."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from rag_thesis import sealed_canary_v24 as c
from rag_thesis import sealed_worker_v24 as sw
from rag_thesis import sealed_school_preflight_v24 as pre
import test_sealed_worker_v24 as fixtures


class AbruptStop(BaseException):
    pass


class CanaryTests(unittest.TestCase):
    def setUp(self):
        fixtures.SCRATCH.mkdir(mode=0o700, exist_ok=True)
        area = tempfile.TemporaryDirectory(
            prefix="sealed-canary-fixture-", dir=fixtures.SCRATCH
        )
        self.addCleanup(area.cleanup)
        self.base = Path(area.name)
        project = patch.object(c.basis, "PROJECT", self.base)
        project.start()
        self.addCleanup(project.stop)
        self.op = self.base / "operator"
        self.op.mkdir(mode=0o700)
        self.capture = self.base / "captures"
        self.capture.mkdir()
        self.issue_key, self.issuer = fixtures.keypair(self.base, "issuer")
        self.decr_key, self.recipient = fixtures.keypair(self.base, "recipient")
        self.ssl = fixtures.OPENSSL
        self.request = {
            "format": "sealed-public-preflight-v1",
            "issued_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).isoformat(),
            "challenge": "b" * 32,
            "origin_gate_sha256": c.basis.PILOT_SHA,
            "origin_workspace": "/home/test/workspace/public",
            "worker_workspace": "/home/test/workspace/worker",
            "recipient_sha256": sw.digest(self.recipient.read_bytes()),
            "issuer_sha256": sw.digest(self.issuer.read_bytes()),
            "method_sha256": c.ex.digest(c.ex.code_hashes(c.ROOT)),
            "release_sha256": sw.source_digest(c.ROOT),
            "real_inputs_allowed": False,
            "public_train_warmup_ids": ["1", "2", "3", "4", "5"],
        }
        c.prepare(
            self.request, self.op, self.issuer, self.issue_key, self.recipient, self.ssl
        )
        self.plan = json.loads((self.op / "dispatch.json").read_bytes())
        self.params = (
            self.request,
            self.op,
            self.capture,
            self.issuer,
            self.issue_key,
            self.recipient,
            self.decr_key,
        )

    def run_worker(self, backend, phase, path, job):
        with (
            patch.object(sw.platform, "system", return_value="Linux"),
            patch.object(sw.platform, "node", return_value=f"gpu3-pod-{job}"),
            patch.dict(os.environ, {"SLURM_JOB_ID": job}),
        ):
            return sw.run_sealed_request(
                (self.op / (phase + "-request.cms")).read_bytes(),
                spool=path,
                issuer=self.issuer.read_bytes(),
                recipient=self.recipient.read_bytes(),
                issuer_sha256=self.request["issuer_sha256"],
                recipient_sha256=self.request["recipient_sha256"],
                source_sha256=self.request["release_sha256"],
                job_nonce=self.plan["nonces"][phase],
                mode="synthetic",
                backend=backend,
                openssl=self.ssl,
            )

    def scheduler(self, phase, job, start):
        info = {
            "job_id": job,
            "hostname": "gpu3-pod-" + job,
            "started_at": start.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "state": "FAILED" if phase == "interrupt" else "COMPLETED",
            "exit_code": "0:9" if phase == "interrupt" else "0:0",
        }
        folder = self.capture / phase
        info["log_sha256"] = {
            name: sw.digest((folder / name).read_bytes())
            for name in ("stdout.log", "stderr.log")
        }

        def inventory(name):
            return sw.digest(
                sw.canonical(
                    {
                        p.name: sw.digest(p.read_bytes())
                        for p in (folder / name).iterdir()
                    }
                )
            )

        names = ("spool",) if phase == "interrupt" else ("spool", "control")
        info["spool_inventory_sha256"] = {n: inventory(n) for n in names}
        raw = json.dumps(info).encode()
        (self.capture / phase / "scheduler.json").write_bytes(raw)
        return sw.digest(raw)

    def interrupt(self):
        where = self.capture / "interrupt"
        spool = where / "spool"
        spool.mkdir(parents=True)
        generator = fixtures.entry.FixtureGenerator()
        backend = fixtures.entry.FixtureBackend()

        def stop_after_one(*a, **kw):
            if generator.events:
                raise AbruptStop
            return generator(*a, **kw)

        class Wrapper:
            events = generator.events
            __call__ = staticmethod(stop_after_one)
            close = generator.close

        backend.open_generator = lambda rows: Wrapper()
        start = datetime.now(timezone.utc)
        with self.assertRaises(AbruptStop):
            self.run_worker(backend, "interrupt", spool, "342")
        forced = {
            "canary_event": "forced_stop",
            "request_sha256": c.ex.digest(self.request),
            "job_nonce": self.plan["nonces"]["interrupt"],
        }
        (where / "stdout.log").write_text(json.dumps(forced) + "\n")
        (where / "stderr.log").write_bytes(b"")
        return self.scheduler("interrupt", "342", start)

    def resume(self):
        where = self.capture / "resume"
        where.mkdir()
        spool = where / "spool"
        control = where / "control"
        shutil.copytree(self.capture / "interrupt" / "spool", spool)
        control.mkdir()
        start = datetime.now(timezone.utc)
        self.run_worker(fixtures.entry.FixtureBackend(), "resume", spool, "343")
        self.run_worker(fixtures.entry.FixtureBackend(), "control", control, "343")
        (where / "stdout.log").write_text(
            (json.dumps({"worker_status": "finished", "terminal_count": 8}) + "\n") * 2
        )
        (where / "stderr.log").write_bytes(b"")
        return self.scheduler("resume", "343", start)

    def test_good_attestation_and_fail_closed_on_rollback_leak_or_scheduler_change(
        self,
    ):
        before = self.interrupt()
        first = c.anchor(*self.params, before, self.ssl)
        self.assertEqual(first["interrupted_terminals"], 1)
        after = self.resume()
        log = self.capture / "resume" / "stderr.log"
        log.write_text("synthetic-private-question")
        with self.assertRaisesRegex(ValueError, "plaintext_canary"):
            c.attest(*self.params, before, after, self.ssl)
        self.assertFalse((self.op / "storage-attestation.cms").exists())
        log.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "independent_scheduler_hash"):
            c.attest(*self.params, before, "a" * 64, self.ssl)
        witness = json.loads((self.op / "interrupt-witness.json").read_bytes())
        first_file = (
            self.capture / "resume" / "spool" / witness["proof"]["first_object"]
        )
        original = first_file.read_bytes()
        first_file.write_bytes(original[:-1])
        with self.assertRaisesRegex(ValueError, "changed_or_removed"):
            c.attest(*self.params, before, after, self.ssl)
        first_file.write_bytes(original)
        report = c.attest(*self.params, before, after, self.ssl)
        self.assertEqual(report["normal_verified"], 8)
        self.assertEqual(report["first_cipher_before"], first["first_sha256"])
        self.assertEqual(
            pre.verify_storage(
                self.request,
                (self.op / "storage-attestation.cms").read_bytes(),
                self.issuer.read_bytes(),
                self.ssl,
            ),
            report,
        )
        self.assertEqual(c.attest(*self.params, before, after, self.ssl), report)

    def test_scheduler_attestation_must_match_encrypted_work_and_machine(self):
        original = self.interrupt()
        file = self.capture / "interrupt" / "scheduler.json"
        raw = json.loads(file.read_bytes())
        raw.update(job_id="999", hostname="gpu3-pod-999")
        changed = json.dumps(raw).encode()
        file.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "independent_scheduler_hash"):
            c.anchor(*self.params, original, self.ssl)
        with self.assertRaisesRegex(ValueError, "canary_attempt_job_mismatch"):
            c.anchor(*self.params, sw.digest(changed), self.ssl)
        self.assertFalse((self.op / "resume-request.cms").exists())

    def test_missing_intent_marker_and_challenge_replacement_do_not_issue_resume(self):
        original = self.interrupt()
        log = self.capture / "interrupt" / "stdout.log"
        log.write_bytes(b"unexpected loss\n")
        with self.assertRaisesRegex(ValueError, "forced_stop_event_missing"):
            c.anchor(*self.params, original, self.ssl)
        changed = dict(self.request, challenge="c" * 32)
        with self.assertRaisesRegex(ValueError, "operator_dispatch_changed"):
            c.anchor(changed, *self.params[1:], original, self.ssl)

    def test_clean_log_replacement_still_rejected_against_independent_digest(self):
        original = self.interrupt()
        log = self.capture / "interrupt" / "stderr.log"
        log.write_text("harmless but replaced")
        with self.assertRaisesRegex(ValueError, "scheduler_log_content_mismatch"):
            c.anchor(*self.params, original, self.ssl)
        log.write_bytes(b"")
        unfinished = self.capture / "interrupt" / "spool" / (".partial-" + "6" * 32)
        unfinished.write_bytes(b"extra arbitrary bytes")
        with self.assertRaisesRegex(ValueError, "interrupt_spool_inventory_changed"):
            c.anchor(*self.params, original, self.ssl)
        self.assertFalse((self.op / "resume-request.cms").exists())
