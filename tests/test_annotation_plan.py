import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CalibrationPlanTests(unittest.TestCase):
    def setUp(self):
        self.subject = importlib.import_module('rag_thesis.annotation')
        if not hasattr(self.subject, 'plan_calibration'):
            self.fail('calibration sampling plan is missing')
        self.queries = [{'query_id': f'q{i:03}', 'question': f'질문 {i}',
                         'source_doc_id': f'doc{i//2}'} for i in range(600)]
        self.labels = [{'query_id': f'q{i:03}', 'split': 'train' if i < 500 else 'validation',
                        'is_impossible': bool(i % 2)} for i in range(600)]
        self.eligible = [{'query_id': q['query_id']} for q in self.queries]
        self.pilot = {'query_ids': [f'q{i:03}' for i in range(0, 80, 2)],
                      'source_doc_ids': [f'doc{i}' for i in range(40)]}

    def plan(self):
        return self.subject.plan_calibration(self.queries, self.labels, self.eligible, self.pilot)

    def test_two_hundred_train_questions_exclude_every_pilot_source_not_only_ids(self):
        plan = self.plan()
        self.assertEqual(len(plan['query_ids']), 200)
        self.assertEqual(sum(int(q[1:]) % 2 for q in plan['query_ids']), 100)
        self.assertTrue(all(80 <= int(q[1:]) < 500 for q in plan['query_ids']))

    def test_first_ten_are_part_of_the_same_shuffled_two_hundred_not_extra_samples(self):
        plan = self.plan()
        self.assertEqual(set(plan['review_query_ids']), set(plan['query_ids']))
        self.assertEqual(plan['first10_query_ids'], plan['review_query_ids'][:10])
        self.assertEqual(len(plan['first10_query_ids']), 10)
        self.assertNotEqual(plan['review_query_ids'], plan['query_ids'])
        self.queries.reverse()
        self.labels.reverse()
        self.eligible.reverse()
        self.assertEqual(self.plan(), plan)

    def test_changed_pilot_source_mapping_cannot_silently_leak_into_calibration(self):
        self.pilot['source_doc_ids'].pop()
        with self.assertRaisesRegex(ValueError, 'pilot_source'):
            self.plan()

    def test_missing_candidates_or_duplicate_ids_are_rejected(self):
        self.eligible = self.eligible[:200]
        with self.assertRaisesRegex(ValueError, 'insufficient_candidates'):
            self.plan()
        self.queries.append(self.queries[0])
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.plan()

    def test_exported_first_ten_match_full_blinded_package_without_hidden_fields(self):
        if not hasattr(self.subject, 'export_calibration_package'):
            self.fail('calibration package exporter is missing')
        corpus = [{'doc_id': f'secret-doc{i}', 'text': f'검색 지문 {i}'} for i in range(3)]
        hits = [{'query_id': q['query_id'], 'document_ids': [d['doc_id'] for d in corpus],
                 'scores': [0.9, 0.8, 0.7]} for q in self.queries]
        prepared = {'queries': self.queries, 'labels': self.labels, 'corpus': corpus}
        retrieved = {'eligible_ids': self.eligible, 'retrievals': hits}
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / 'package'
            report = self.subject.export_calibration_package(prepared, retrieved, self.pilot, target)
            full = [json.loads(l) for l in (target / 'full/review/items.jsonl').read_text().splitlines()]
            first = [json.loads(l) for l in (target / 'first10/review/items.jsonl').read_text().splitlines()]
            self.assertEqual((len(full), len(first)), (200, 10))
            self.assertEqual(first, full[:10])
            self.assertEqual(first[-1]['annotation_id'], 'B-0010')
            for item in full:
                self.assertEqual(set(item), {'annotation_id', 'question', 'documents'})
                self.assertEqual([d['document_id'] for d in item['documents']],
                                 ['document_1', 'document_2', 'document_3'])
            mapping = json.loads((target / 'full/private/id_map.json').read_text())
            self.assertEqual(len(mapping), 200)
            self.assertEqual(report['query_count'], 200)
            self.assertFalse(report['human_annotations_completed'])
            self.assertNotIn('secret-doc', (target / 'full/review/검수표.md').read_text())
            before = (target / 'full/review/items.jsonl').read_bytes()
            with self.assertRaises(FileExistsError):
                self.subject.export_calibration_package(prepared, retrieved, self.pilot, target)
            self.assertEqual((target / 'full/review/items.jsonl').read_bytes(), before)

    def test_export_cli_requires_school_job_before_reading_real_data(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/export_annotations.py'
        if not script.exists():
            self.fail('export_annotations.py is missing')
        with tempfile.TemporaryDirectory() as temporary:
            run = subprocess.run([sys.executable, str(script), '--root', temporary,
                                  '--pilot', temporary, '--retrieval', temporary,
                                  '--gate', temporary, '--output', str(Path(temporary) / 'output')],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn('학교 GPU Job', run.stderr)
            self.assertFalse((Path(temporary) / 'output').exists())


if __name__ == '__main__':
    unittest.main()
