from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import numpy as np

from rag_thesis import sealed_runtime_v24 as rt
from rag_thesis.contracts import Document, Query


class MemoryRuntimeTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.public = Path(self.temp.name) / "public"
        self.worker = Path(self.temp.name) / "worker"
        self.public.mkdir()
        self.worker.mkdir()
        ids = ["w0", "w1", "w2", "w3", "w4", "private-query"]
        self.hits = {
            q: {
                "query_id": q,
                "document_ids": ["a", "b", "c"],
                "scores": [1.0, 0.0, 0.0],
            }
            for q in ids
        }
        self.inputs = {
            "queries": {q: Query(q, q + " 질문", "a") for q in ids},
            "hits": self.hits,
            "documents": {d: Document(d, d + " 지문") for d in ("a", "b", "c")},
            "warmup_ids": ids[:5],
        }
        for name, kw in [
            ("require_school_job", {}),
            ("load_runtime_inputs", {"return_value": self.inputs}),
            ("configure_environment", {}),
        ]:
            patcher = mock.patch.object(rt, name, **kw)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.backend = rt.SchoolMemoryBackend(self.public, self.worker)
        self.row = {
            "query_id": ids[-1],
            "document_ids": ["a", "b", "c"],
            "scores": [1.0, 0.0, 0.0],
            "remeasured_scores": [1.0, 0.0, 0.0],
            "retrieval_ms": 3.5,
        }

    def test_cannot_mix_old_and_new_roots(self):
        with self.assertRaisesRegex(ValueError, "separate_school_worker_root"):
            rt.SchoolMemoryBackend(self.public, self.public)

    def test_resume_preserves_measurement_and_never_loads_bge(self):
        with mock.patch.object(
            rt, "_load_bge", side_effect=AssertionError("remeasured")
        ):
            self.assertEqual(
                self.backend.measure(["private-query"], {"private-query": self.row}),
                {"private-query": self.row},
            )
        self.assertEqual(
            self.backend.task_inputs("private-query", self.row)[1].retrieval_ms, 3.5
        )
        changed = {**self.row, "scores": [0.6, 0.2, 0.1]}
        with self.assertRaises(ValueError):
            self.backend.measure(["private-query"], {"private-query": changed})
        self.assertFalse(list(self.worker.iterdir()) or list(self.public.iterdir()))

    def test_measure_keeps_private_request_and_diagnostics_in_memory(self):
        torch, model = mock.Mock(), mock.Mock()
        torch.cuda.memory_allocated.return_value = 0
        torch.cuda.max_memory_allocated.return_value = 1
        torch.cuda.max_memory_reserved.return_value = 2
        model.encode.return_value = np.array([[1, 0, 0]], dtype=np.float32)
        with (
            mock.patch.object(rt, "_load_bge", return_value=(torch, model)),
            mock.patch.object(
                rt, "_frozen_vectors", return_value=np.eye(3, dtype=np.float32)
            ),
        ):
            rows = self.backend.measure(["private-query"], {})
        self.assertEqual(model.encode.call_count, 6)
        self.assertEqual(torch.cuda.synchronize.call_count, 2)
        self.assertEqual(
            self.backend.task_inputs("private-query", rows["private-query"])[1]
            .documents[0]
            .score,
            1.0,
        )
        self.assertEqual(len(self.backend.events), 1)
        self.assertTrue(self.backend.events[0]["excluded_from_research_latency"])
        self.assertFalse(list(self.worker.iterdir()) or list(self.public.iterdir()))

    def test_warmups_use_five_pilot_questions_and_fixed_budgets(self):
        with mock.patch.object(rt, "MemoryGenerator") as factory:
            self.backend.open_generator({"private-query": self.row})
        warmups = factory.call_args.args[2]
        self.assertEqual([x["budget"] for x in warmups], [64, 64, 32] * 5)
        self.assertTrue(all("private-query" not in repr(x) for x in warmups))
        self.assertFalse(list(self.worker.iterdir()) or list(self.public.iterdir()))
