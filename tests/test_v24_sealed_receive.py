"""Use the real ciphertext worker CLI and trusted SSD receiver, with synthetic data only."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rag_thesis import sealed_receive_v24 as store
import test_sealed_worker_v24 as worker_tests


class ReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        factory = worker_tests.SealedWorkerTests
        factory.setUpClass()
        cls.addClassCleanup(factory.tearDownClass)
        cls.fx = factory(
            "test_real_cli_results_preserve_strategies_timings_and_bounded_output"
        )
        cls.fx.setUp()
        cls.addClassCleanup(cls.fx.doCleanups)
        cls.fx.run_cli(cls.fx.request())
        cls.cipher, partial = store.read_spool(cls.fx.spool)
        if partial:
            raise AssertionError("unexpected interrupted artifact")
        cls.fx.key.chmod(0o600)
        cls.decrypt = staticmethod(store.decryptor(cls.fx.key, worker_tests.OPENSSL))
        cls.hits = {
            t["query_id"]: {
                "query_id": t["query_id"],
                "document_ids": ["0", "1", "2"],
                "scores": [0.86, 0.72, 0.51],
            }
            for t in cls.fx.binding["tasks"]
        }

    def check(self, **overrides):
        params = dict(
            binding=self.fx.binding,
            fixed_tasks=self.fx.binding["tasks"],
            hits=self.hits,
            issued_nonces={self.fx.nonce},
            auth_key=self.fx.secret,
            ciphertexts=self.cipher,
            previous_hashes={},
            decrypt=self.decrypt,
            require_complete=True,
        )
        return store.verify_checkpoint(**{**params, **overrides})

    def test_complete_worker_to_ssd_and_idempotent_private_publication(self):
        cp = self.check()
        self.assertEqual(
            cp["count"],
            {
                "tasks": 8,
                "measurements": 2,
                "attempts": 8,
                "terminals": 8,
                "failures": 0,
            },
        )
        self.assertFalse(cp["human_release_authorized"])
        with (
            TemporaryDirectory(dir=worker_tests.SCRATCH, prefix="sealed-receiver-") as d,
            patch.object(store, "PROJECT", Path(d).parents[1]),
        ):
            path = Path(d) / "operator-checkpoints" / "checkpoint.json"
            path.parent.mkdir(mode=0o700)
            for outside in [
                Path(d) / "검수함" / "result.json",
                Path(d) / "public.json",
            ]:
                with self.assertRaisesRegex(ValueError, "operator_checkpoint_path"):
                    store.save_private_checkpoint(outside, cp)
            store.save_private_checkpoint(path, cp)
            store.save_private_checkpoint(path, cp)
            with self.assertRaisesRegex(ValueError, "already_exists"):
                store.save_private_checkpoint(path, {**cp, "predictions": []})
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_independent_expectations_reject_rollback_or_unissued_job(self):
        cp = self.check()
        missing = dict(self.cipher)
        del missing[next(iter(missing))]
        with self.assertRaisesRegex(ValueError, "rollback"):
            self.check(ciphertexts=missing, previous_hashes=cp["hashes"])
        with self.assertRaisesRegex(ValueError, "unissued_worker_nonce"):
            self.check(issued_nonces=set())
        with self.assertRaisesRegex(ValueError, "frozen_tasks_changed"):
            self.check(fixed_tasks=list(reversed(self.fx.binding["tasks"])))

    def test_missing_measurement_or_attempt_cannot_authorize_completion(self):
        cp = self.check()
        for kind in ("measurement", "attempt", "terminal"):
            dropped = next(
                r["name"] for r in cp["receipts"] if r["record"]["kind"] == kind
            )
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.check(
                    ciphertexts={k: v for k, v in self.cipher.items() if k != dropped}
                )
        wrong = deepcopy(self.hits)
        next(iter(wrong.values()))["scores"][0] = 0.1
        with self.assertRaises(ValueError):
            self.check(hits=wrong)

    def test_tampering_and_symlink_are_rejected(self):
        broken = dict(self.cipher)
        n = next(iter(broken))
        blob = bytearray(broken[n])
        blob[-1] ^= 1
        broken[n] = bytes(blob)
        with self.assertRaisesRegex(ValueError, "authentication_failed"):
            self.check(ciphertexts=broken)
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder / n).symlink_to(folder / "empty")
            with self.assertRaises(OSError):
                store.read_spool(folder)
