import copy
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from rag_thesis.preparation import prepare_records
from rag_thesis.search_pipeline import prepare_retrievals


class RetrievalAuditTests(unittest.TestCase):
    def setUp(self):
        try:
            self.audit = importlib.import_module('rag_thesis.retrieval_audit').audit_retrieval
        except ModuleNotFoundError:
            self.fail('retrieval_audit 구현이 아직 없습니다')
        def row(key, text, impossible=False):
            return {'guid': key, 'question': key+' 질문', 'context': text,
                    'is_impossible': impossible,
                    'answers': {'text': [] if impossible else ['답'],
                                'answer_start': [] if impossible else [0]}}
        self.raw = {'train': [row('a', '첫 지문'), row('b', '둘째 지문', True)],
                    'validation': [row('c', '셋째 지문'), row('d', '넷째 지문', True)]}
        self.questions = {r['guid']: r['question'] for rows in self.raw.values() for r in rows}
        self.prepared = prepare_records(self.raw, lambda text: 10)
        self.prepared.pop('summary')
        self.dv = np.eye(4, dtype=np.float32)
        self.qv = np.eye(4, dtype=np.float32)
        self.retrieved = prepare_retrievals(self.prepared['queries'], self.prepared['corpus'],
                                           self.qv, self.dv, lambda m: 20, 262144)

    def run_audit(self):
        return self.audit(self.prepared, self.retrieved, self.dv, self.qv,
                          self.questions, lambda m: 20, dimension=4)

    def test_valid_bundle_reports_all_rows_and_checks_without_research_claim(self):
        result = self.run_audit()
        self.assertEqual(result['document_count'], 4)
        self.assertEqual(result['query_count'], 4)
        self.assertEqual(result['eligible_counts'], {'train': {'answerable': 1, 'impossible': 1},
                                                    'validation': {'answerable': 1, 'impossible': 1}})
        self.assertEqual(result['independent_rechecks'], 4)
        self.assertFalse(result['research_latency_measured'])

    def test_leaked_label_in_model_input_is_rejected(self):
        self.prepared['queries'][0]['references'] = ['누출']
        with self.assertRaisesRegex(ValueError, 'fields'):
            self.run_audit()

    def test_inconsistent_document_identity_is_rejected(self):
        self.prepared['corpus'][0]['text'] += ' 변조'
        with self.assertRaisesRegex(ValueError, 'document_identity'):
            self.run_audit()

    def test_source_question_mismatch_and_validation_overlap_are_rejected(self):
        self.questions['a'] = self.questions['c']
        with self.assertRaises(ValueError):
            self.run_audit()
        self.prepared['queries'][0]['question'] = self.questions['c']
        with self.assertRaisesRegex(ValueError, 'validation_overlap'):
            self.run_audit()

    def test_wrong_hit_or_score_is_rejected_even_when_three_ids_are_valid(self):
        baseline = copy.deepcopy(self.retrieved)
        hits = self.retrieved['retrievals'][0]
        hits['document_ids'] = list(reversed(hits['document_ids']))
        with self.assertRaises(ValueError):
            self.run_audit()
        self.retrieved = baseline
        self.retrieved['retrievals'][0]['scores'][0] = 0.9
        with self.assertRaisesRegex(ValueError, 'search_recheck'):
            self.run_audit()

    def test_missing_duplicate_and_misclassified_eligibility_are_rejected(self):
        baseline = copy.deepcopy(self.retrieved)
        for kind in ('missing', 'duplicate', 'wrong_class'):
            self.retrieved = copy.deepcopy(baseline)
            if kind == 'missing':
                self.retrieved['retrievals'].pop()
            elif kind == 'duplicate':
                self.retrieved['eligible_ids'].append({'query_id': 'a'})
            else:
                self.retrieved['eligible_ids'].pop(0)
                self.retrieved['exclusions'].append({'query_id': 'a', 'reasons': ['invented']})
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.run_audit()

    def test_bad_vectors_and_fabricated_latency_are_rejected(self):
        self.dv[0] *= 2
        with self.assertRaisesRegex(ValueError, 'embedding'):
            self.run_audit()
        self.dv[0] /= 2
        self.retrieved['retrievals'][0]['retrieval_ms'] = 0
        with self.assertRaisesRegex(ValueError, 'preparation_latency'):
            self.run_audit()

    def test_prompt_count_drift_is_rejected(self):
        self.retrieved['retrievals'][0]['generation_input_tokens']['B'] = 21
        with self.assertRaisesRegex(ValueError, 'prompt_length_recheck'):
            self.run_audit()

    def test_audit_cli_refuses_local_dataset_work_without_writes(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/audit_retrieval.py'
        if not script.exists():
            self.fail('audit_retrieval.py 구현이 아직 없습니다')
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, str(script), '--root', tmp,
                                     '--prepared', tmp, '--retrieval', tmp,
                                     '--embeddings', tmp], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('학교 GPU Job', result.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
