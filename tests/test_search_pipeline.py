import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


class SearchPipelineTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.search_pipeline')
        except ModuleNotFoundError:
            self.fail('search_pipeline 구현이 아직 없습니다')
        self.docs = [{'doc_id': k, 'text': '지문 '+k} for k in ['z', 'a', 'b', 'gold']]
        self.queries = [{'query_id': 'q', 'question': '질문?', 'source_doc_id': 'gold'}]
        self.dv = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        self.qv = np.array([[1, 0]], dtype=np.float32)

    def test_exact_top_three_never_inserts_gold_and_does_not_invent_latency(self):
        data = self.subject.prepare_retrievals(self.queries, self.docs, self.qv, self.dv,
                                               lambda messages: 20, 262144)
        got = data['retrievals'][0]
        self.assertEqual(got['document_ids'], ['a', 'z', 'b'])
        self.assertEqual(got['scores'], [1.0, 1.0, 0.0])
        self.assertIsNone(got['retrieval_ms'])
        self.assertEqual(got['timing_status'], 'not_measured_for_research')
        self.assertEqual(data['eligible_ids'], [{'query_id': 'q'}])

    def test_every_actual_prompt_is_counted_with_same_documents_without_labels(self):
        calls = []
        def count(messages):
            calls.append(messages)
            return 16384
        data = self.subject.prepare_retrievals(self.queries, self.docs, self.qv, self.dv, count, 16448)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(m[1]['content'].count('[문서 ') == 3 for m in calls))
        self.assertTrue(all('gold' not in str(m) and 'source_doc_id' not in str(m) for m in calls))
        self.assertEqual(data['retrievals'][0]['generation_input_tokens'],
                         dict.fromkeys(['A', 'B', 'C', 'D_gate', 'D_answer'], 16384))

    def test_any_prompt_too_long_excludes_question_from_all_strategies(self):
        lengths = iter([20, 16385, 20])
        data = self.subject.prepare_retrievals(self.queries, self.docs, self.qv, self.dv,
                                               lambda messages: next(lengths), 262144)
        self.assertEqual(data['eligible_ids'], [])
        self.assertEqual(data['exclusions'], [{'query_id': 'q', 'reasons': ['generation_input_too_long:B']}])
        self.assertEqual(len(data['retrievals']), 1)

    def test_question_vector_alignment_and_label_leak_are_rejected(self):
        cases = [(self.queries, self.qv[:0], self.docs),
                 ([{**self.queries[0], 'answers': ['금지']}], self.qv, self.docs),
                 (self.queries, self.qv, [{**self.docs[0], 'is_impossible': True}, *self.docs[1:]])]
        for queries, qv, docs in cases:
            with self.subTest(queries=queries), self.assertRaises(ValueError):
                self.subject.prepare_retrievals(queries, docs, qv, self.dv, lambda m: 20, 262144)

    def test_context_reserve_failure_is_preserved(self):
        data = self.subject.prepare_retrievals(self.queries, self.docs, self.qv, self.dv,
                                               lambda m: 16384, 16447)
        self.assertEqual(data['exclusions'][0]['reasons'], ['insufficient_context_reserve'])

    def test_retrieval_cli_refuses_local_heavy_execution(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/retrieve.py'
        if not script.exists():
            self.fail('retrieve.py 구현이 아직 없습니다')
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'output'
            run = subprocess.run([sys.executable, str(script), '--root', temporary,
                                  '--prepared', temporary, '--embeddings', str(output / 'embeddings'),
                                  '--output', str(output)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn('학교 GPU Job', run.stderr)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
