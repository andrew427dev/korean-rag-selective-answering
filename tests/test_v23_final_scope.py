"""최종 validation 표집에 사용하지 않는 train 정답 때문에 중단하지 않는다."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from rag_thesis.artifacts import file_sha256, write_bundle
from test_v23_audit import bind_G2_bundles, synthetic_inputs
import test_v23_protocol as protocol_fixture


class FinalScopeTests(unittest.TestCase):
    def run_plan(self, root, mutate=None):
        script = Path(__file__).resolve().parents[1] / 'scripts/final_audit.py'
        spec = importlib.util.spec_from_file_location('final_scope_cli', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        gates, approval = protocol_fixture.ProtocolTests().fixture(root, 'G4b')
        record = json.loads(approval.read_text())
        record['authorized_stages'].append('final_sampling')
        approval.write_text(json.dumps(record))
        queries, labels, eligible = synthetic_inputs()
        queries.append(dict(query_id='unused-train', question='가상 질문', source_doc_id='train-source'))
        labels.append(dict(query_id='unused-train', split='train', is_impossible=False,
                           references=['서울', '.']))
        eligible.append(dict(query_id='unused-train'))
        if mutate:
            mutate(queries, labels, eligible)
        write_bundle(root / 'prepared', {'queries': queries, 'labels': labels}, {})
        write_bundle(root / 'retrieved', {'eligible_ids': eligible}, {})
        bind_G2_bundles(root, gates, approval)
        before = file_sha256(root / 'prepared/labels.jsonl')
        result = module.run_request(root, 'plan', {'approval': str(approval.relative_to(root)),
                                    'prepared': 'prepared', 'retrieved': 'retrieved', 'output': 'plan.json'})
        self.assertEqual(file_sha256(root / 'prepared/labels.jsonl'), before)
        return result

    def test_unused_train_reference_does_not_block_validation_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            try:
                result = self.run_plan(Path(directory))
            except ValueError as error:
                self.fail(f'최종 평가와 무관한 train 정답을 검증하여 표집을 막음: {error}')
            for key, count in [('query_ids', 1200), ('audit_query_ids', 100), ('repeat_query_ids', 10)]:
                self.assertEqual(len(result[key]), count)
                self.assertNotIn('unused-train', result[key])
                self.assertEqual(sum(result['original_types'][q] for q in result[key]), count // 2)
            self.assertEqual(result['sampling_seeds'], {'final': 42, 'audit': 43, 'repeat': 44})

    def test_invalid_validation_reference_still_blocks_without_output(self):
        def mutate(queries, labels, eligible):
            labels[0]['references'] = ['서울', '.']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'answerable_reference_required'):
                self.run_plan(root, mutate)
            self.assertFalse((root / 'plan.json').exists())

    def test_duplicate_eligible_train_id_is_not_hidden_by_scope_filter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'invalid_final_identity'):
                self.run_plan(root, lambda q, l, e: e.append(dict(query_id='unused-train')))
            self.assertFalse((root / 'plan.json').exists())

    def test_unknown_split_is_not_silently_discarded(self):
        def mutate(queries, labels, eligible):
            labels[-1]['split'] = 'unknown'
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'invalid_original_label'):
                self.run_plan(Path(directory), mutate)


if __name__ == '__main__':
    unittest.main()
