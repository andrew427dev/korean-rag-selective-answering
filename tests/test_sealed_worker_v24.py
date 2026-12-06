"""Exercise the real sealed CLI and four study strategies using disposable synthetic data."""

import importlib.util
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from rag_thesis.contracts import GenerationResult
from rag_thesis import sealed_worker_v24 as sw

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts" / "sealed_worker_v24.py"
# Synthetic receiver policy requires a literal tmp path component.
_SCRATCH_BASE = Path(os.environ.get("TMPDIR", str(ROOT / "tmp")))
SCRATCH = _SCRATCH_BASE if _SCRATCH_BASE.name == "tmp" else _SCRATCH_BASE / "tmp"
OPENSSL = (
    "/opt/homebrew/bin/openssl" if sys.platform == "darwin" else "/usr/bin/openssl"
)
spec = importlib.util.spec_from_file_location("test_sealed_entry", CLI)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def openssl(args, data=None):
    return subprocess.run(
        [OPENSSL, *args], input=data, capture_output=True, check=True
    ).stdout


def keypair(folder, name):
    key, cert = folder / (name + ".key"), folder / (name + ".pem")
    openssl(
        [
            "req",
            "-new",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-x509",
            "-days",
            "1",
            "-subj",
            "/CN=" + name,
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ]
    )
    return key, cert


class SealedWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SCRATCH.mkdir(mode=0o700, exist_ok=True)
        cls.area = tempfile.TemporaryDirectory(
            dir=SCRATCH, prefix="sealed-worker-fixture-"
        )
        cls.base = Path(cls.area.name)
        cls.issuer_key, cls.issuer = keypair(cls.base, "fixture-issuer")
        cls.key, cls.recipient = keypair(cls.base, "fixture-recipient")
        cls.pins = {
            "source_sha256": sw.source_digest(ROOT),
            "issuer_sha256": sw.digest(cls.issuer.read_bytes()),
            "recipient_sha256": sw.digest(cls.recipient.read_bytes()),
        }

    @classmethod
    def tearDownClass(cls):
        cls.area.cleanup()

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=self.base)
        self.addCleanup(temp.cleanup)
        self.spool = Path(temp.name)
        self.secret = secrets.token_hex(32)
        self.binding = {
            **self.pins,
            "protocol": sw.PROTOCOL,
            "mode": "synthetic",
            "run_id": "private-run-marker",
            "freeze_sha256": sw.digest(b"fixture-freeze"),
            "auth_key_sha256": sw.digest(bytes.fromhex(self.secret)),
            "tasks": [
                {"query_id": "private-id-" + str(i), "strategy": s}
                for i in range(2)
                for s in "ABCD"
            ],
        }
        self.nonce = secrets.token_hex(16)

    def request(self, receipts=(), nonce=None, binding=None, wrong_issuer=False):
        active = binding or self.binding
        req = {
            "binding": active,
            "auth_key": self.secret,
            "run_config_id": sw.digest(sw.canonical(active)),
            "job_nonce": nonce or self.nonce,
            "receipts": list(receipts),
        }
        return openssl(
            [
                "cms",
                "-sign",
                "-binary",
                "-nodetach",
                "-outform",
                "DER",
                "-signer",
                str(self.recipient if wrong_issuer else self.issuer),
                "-inkey",
                str(self.key if wrong_issuer else self.issuer_key),
            ],
            sw.canonical(req),
        )

    def argv(self, nonce):
        return [
            sys.executable,
            "-B",
            str(CLI),
            "--mode",
            "synthetic",
            "--spool",
            str(self.spool),
            "--issuer",
            str(self.issuer),
            "--issuer-sha256",
            self.pins["issuer_sha256"],
            "--recipient",
            str(self.recipient),
            "--recipient-sha256",
            self.pins["recipient_sha256"],
            "--source-sha256",
            self.pins["source_sha256"],
            "--nonce",
            nonce,
        ]

    def run_cli(self, request, nonce=None, success=True):
        proc = subprocess.run(
            self.argv(nonce or self.nonce), input=request, capture_output=True
        )
        self.assertEqual(proc.returncode, 0 if success else 1, proc.stdout)
        self.assertEqual(proc.stderr, b"")
        return json.loads(proc.stdout)

    def run_api(self, backend, request, nonce=None):
        return sw.run_sealed_request(
            request,
            spool=self.spool,
            issuer=self.issuer.read_bytes(),
            recipient=self.recipient.read_bytes(),
            job_nonce=nonce or self.nonce,
            mode="synthetic",
            backend=backend,
            openssl=OPENSSL,
            **self.pins,
        )

    def recover(self):
        validator = sw.ReceiptValidator(self.binding, self.secret)
        records = []
        for path in self.spool.iterdir():
            raw = path.read_bytes()
            for marker in (
                b"private-id-",
                b"private-run-marker",
                b"synthetic-private-answer",
                b"retrieval_ms",
                b"query_id",
                self.secret.encode(),
            ):
                self.assertNotIn(marker, raw)
                self.assertNotIn(marker, path.name.encode())
            if sw.PENDING.fullmatch(path.name):
                continue
            self.assertRegex(path.name, sw.OBJECT)
            plain = openssl(
                [
                    "cms",
                    "-decrypt",
                    "-binary",
                    "-inform",
                    "DER",
                    "-inkey",
                    str(self.key),
                ],
                raw,
            )
            records.append(validator.verify(plain, raw, path.name))
        return records

    def test_real_cli_results_preserve_strategies_timings_and_bounded_output(self):
        self.assertEqual(
            self.run_cli(self.request()),
            {"worker_status": "finished", "terminal_count": 8},
        )
        receipts = self.recover()
        self.assertEqual(len(receipts), 18)
        terms = [
            r["record"]["data"]["prediction"]
            for r in receipts
            if r["record"]["kind"] == "terminal"
        ]
        self.assertEqual(
            {(r["query_id"], r["strategy"]) for r in terms},
            {(t["query_id"], t["strategy"]) for t in self.binding["tasks"]},
        )
        for receipt in receipts:
            record = receipt["record"]
            if record["kind"] == "terminal":
                budgets = [event["budget"] for event in record["data"]["events"]]
                expected = (
                    [32, 64] if record["data"]["key"]["strategy"] == "D" else [64]
                )
                self.assertEqual(budgets, expected)
        for row in terms:
            self.assertEqual(row["timing_ms"]["retrieval"], 2.5)
            self.assertEqual(row["timing_ms"]["answer"], 3.5)
            self.assertEqual(
                row["timing_ms"]["judge"], 3.5 if row["strategy"] == "D" else 0
            )
            self.assertEqual(row["answer_text"], "synthetic-private-answer")
        before = {p.name: p.read_bytes() for p in self.spool.iterdir()}
        nonce = secrets.token_hex(16)
        self.run_cli(self.request(receipts, nonce), nonce)
        self.assertEqual({p.name: p.read_bytes() for p in self.spool.iterdir()}, before)

    def test_killed_cli_requires_checked_receipts_and_preserves_finished_cipher(self):
        # Long enough that an external supervisor can kill after a committed terminal.
        self.binding["tasks"] = [
            {"query_id": "private-id-" + str(i), "strategy": s}
            for i in range(7)
            for s in "ABCD"
        ]
        proc = subprocess.Popen(
            self.argv(self.nonce),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.addCleanup(lambda: proc.kill() if proc.poll() is None else None)
        proc.stdin.write(self.request())
        proc.stdin.close()
        name = sw._slot(
            bytes.fromhex(self.secret),
            sw.digest(sw.canonical(self.binding)),
            "terminal",
            0,
            self.nonce,
        )
        deadline = time.monotonic() + 15
        while (
            not (self.spool / name).is_file()
            and proc.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.002)
        self.assertTrue((self.spool / name).is_file())
        os.kill(proc.pid, signal.SIGKILL)
        self.assertEqual(proc.wait(timeout=10), -signal.SIGKILL)
        self.assertNotIn(b"private-id", proc.stdout.read() + proc.stderr.read())
        proc.stdout.close()
        proc.stderr.close()
        before = (self.spool / name).read_bytes()
        receipts = self.recover()
        self.assertLess(sum(r["record"]["kind"] == "terminal" for r in receipts), 28)
        nonce = secrets.token_hex(16)
        self.run_cli(self.request([], nonce), nonce, False)
        self.run_cli(self.request(receipts, nonce), nonce)
        self.assertEqual(
            len([r for r in self.recover() if r["record"]["kind"] == "terminal"]), 28
        )
        self.assertEqual((self.spool / name).read_bytes(), before)

    def test_reject_wrong_signer_nonce_and_stale_code_before_records(self):
        self.run_cli(self.request(wrong_issuer=True), success=False)
        self.run_cli(self.request(nonce=secrets.token_hex(16)), success=False)
        binding = dict(self.binding, source_sha256="0" * 64)
        self.run_cli(self.request(binding=binding), success=False)
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_mac_and_frozen_coordinates_reject_transplant_or_public_key_forgery(self):
        self.run_cli(self.request())
        path = next(self.spool.iterdir())
        raw = path.read_bytes()
        plain = openssl(
            ["cms", "-decrypt", "-binary", "-inform", "DER", "-inkey", str(self.key)],
            raw,
        )
        val = sw.ReceiptValidator(self.binding, self.secret)
        obj = json.loads(plain)
        obj["record"]["run_id"] = "other"
        with self.assertRaisesRegex(ValueError, "authentication"):
            val.verify(sw.canonical(obj), raw, path.name)
        with self.assertRaisesRegex(ValueError, "wrong_record_slot"):
            val.verify(plain, raw, "0" * 64 + ".cms")
        receipts = self.recover()
        path.write_bytes(raw + b"x")
        nonce = secrets.token_hex(16)
        self.run_cli(self.request(receipts, nonce), nonce, False)

    def test_timeout_budget_and_errors_survive_restart(self):
        class Fail(entry.FixtureGenerator):
            def __call__(self, *args, **kwargs):
                return GenerationResult("", "timeout", None, None, 12, "timeout")

        backend = entry.FixtureBackend()
        backend.open_generator = lambda rows: Fail()
        with self.assertRaisesRegex(ValueError, "repeated_timeouts"):
            self.run_api(backend, self.request())
        receipts = self.recover()
        terms = [r for r in receipts if r["record"]["kind"] == "terminal"]
        self.assertEqual(
            [r["record"]["data"]["prediction"]["error_type"] for r in terms],
            ["timeout", "timeout"],
        )
        before = set(self.spool.iterdir())
        nonce = secrets.token_hex(16)
        self.run_cli(self.request(receipts, nonce), nonce, False)
        self.assertEqual(set(self.spool.iterdir()), before)

    def test_unexpected_symlink_and_partial_never_become_terminal(self):
        symlink = self.spool / (".partial-" + "a" * 32)
        # Target is inside the approved fixture directory and will not be opened.
        symlink.symlink_to(self.spool)
        self.run_cli(self.request(), success=False)
        symlink.unlink()
        symlink.write_bytes(b"incomplete-synthetic-cipher")
        self.run_cli(self.request())
        self.assertTrue(symlink.exists())
        self.assertEqual(
            sum(r["record"]["kind"] == "terminal" for r in self.recover()), 8
        )

    def test_model_failure_attempt_is_preserved_before_retry(self):
        class Fail(entry.FixtureGenerator):
            def __call__(self, *args, **kwargs):
                self.events.append({"private_event": "synthetic-private-diagnostic"})
                raise RuntimeError("synthetic-private-diagnostic")

        self.binding["tasks"] = self.binding["tasks"][:1]
        backend = entry.FixtureBackend()
        backend.open_generator = lambda rows: Fail()
        with self.assertRaisesRegex(RuntimeError, "strategy_worker_failed"):
            self.run_api(backend, self.request())
        previous = self.recover()
        by_kind = {receipt["record"]["kind"]: receipt["record"] for receipt in previous}
        self.assertEqual(set(by_kind), {"measurement", "attempt", "failure"})
        self.assertEqual(
            by_kind["failure"]["attempt_id"], by_kind["attempt"]["attempt_id"]
        )
        nonce = secrets.token_hex(16)
        self.run_cli(self.request(previous, nonce), nonce)
        res = [receipt["record"] for receipt in self.recover()]
        finished = next(r for r in res if r["kind"] == "terminal")
        self.assertEqual(finished["job_nonce"], nonce)
        self.assertNotEqual(finished["attempt_id"], by_kind["attempt"]["attempt_id"])
        self.assertEqual(sum(r["kind"] == "attempt" for r in res), 2)
        self.assertTrue(any(r == by_kind["failure"] for r in res))

    def test_signed_request_via_a_disk_file_is_rejected(self):
        with tempfile.TemporaryFile(dir=self.base) as shared_job_script:
            shared_job_script.write(self.request())
            shared_job_script.seek(0)
            p = subprocess.run(
                self.argv(self.nonce), stdin=shared_job_script, capture_output=True
            )
        self.assertEqual(
            (p.returncode, p.stderr, json.loads(p.stdout)),
            (1, b"", {"worker_status": "failed"}),
        )
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_foreign_hardlink_rejected_before_reading(self):
        foreign = self.base / ("outside-spool-" + self.nonce)
        foreign.write_bytes(b"synthetic-private-secret-in-separate-file")
        os.link(foreign, self.spool / (".partial-" + "a" * 32))
        self.run_cli(self.request(), success=False)
        self.assertEqual(
            foreign.read_bytes(), b"synthetic-private-secret-in-separate-file"
        )

    def test_school_mode_on_mac_fails_closed_before_private_or_public_inputs(self):
        if sys.platform != "darwin":
            self.skipTest("local-only negative scheduler check")
        argv = self.argv(self.nonce)
        argv[argv.index("synthetic")] = "school"
        proc = subprocess.run(argv, input=self.request(), capture_output=True)
        self.assertEqual(
            (proc.returncode, proc.stderr, json.loads(proc.stdout)),
            (1, b"", {"worker_status": "failed"}),
        )
        self.assertEqual(list(self.spool.iterdir()), [])

    def test_variants_are_unchanged_with_refusal_and_model_error(self):
        from rag_thesis.contracts import Document, Query, Retrieval, ScoredDocument

        class Branching(entry.FixtureGenerator):
            def __call__(self, messages, *, max_new_tokens, timeout_s):
                self.events.append({"budget": max_new_tokens, "timeout_s": timeout_s})
                if max_new_tokens == 32:
                    return GenerationResult('{"sufficient":false}', "eos", 12, 4, 2.0)
                if len(self.events) == 2:
                    return GenerationResult(
                        "partial", "max_tokens", 12, 64, 4.0, "max_tokens"
                    )
                return GenerationResult("ABSTAIN", "eos", 12, 4, 4.0)

        # Match original semantics using a deterministic response per actual invocation.
        class LowScores(entry.FixtureBackend):
            def measure(self, ids, previous):
                copied = super().measure(ids, previous)
                for row in copied.values():
                    row["scores"] = row["remeasured_scores"] = [0.5, 0.4, 0.3]
                return copied

            def task_inputs(self, q, row):
                docs = tuple(
                    ScoredDocument(Document(d, "synthetic-private-passage"), score)
                    for d, score in zip(row["document_ids"], row["scores"], strict=True)
                )
                return Query(q, "synthetic-private-question", "0"), Retrieval(
                    q, docs, row["retrieval_ms"]
                )

            def open_generator(self, rows):
                return Branching()

        self.binding["tasks"] = self.binding["tasks"][:4]
        self.run_api(LowScores(), self.request())
        terms = {
            r["record"]["data"]["key"]["strategy"]: r["record"]["data"]
            for r in self.recover()
            if r["record"]["kind"] == "terminal"
        }
        self.assertEqual(terms["B"]["prediction"]["error_type"], "max_tokens")
        self.assertEqual(terms["C"]["events"], [])
        self.assertEqual(terms["C"]["prediction"]["status"], "abstain")
        self.assertEqual(terms["D"]["prediction"]["status"], "abstain")
        self.assertEqual(terms["D"]["prediction"]["gate_result"], False)
        self.assertEqual(terms["D"]["events"], [{"budget": 32, "timeout_s": 300}])

    def test_public_certificate_slot_never_accepts_key_material_or_another_certificate(
        self,
    ):
        raw = self.recipient.read_bytes()
        for extra in (self.issuer.read_bytes(), b"-----BEGIN PRIVATE KEY-----"):
            with self.assertRaisesRegex(ValueError, "single_public_certificate"):
                sw._encrypt(b"fixture", raw + extra, OPENSSL)
