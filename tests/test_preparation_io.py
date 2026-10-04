import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_preparation import row


class PreparationIOTests(unittest.TestCase):
    def setUp(self):
        self.subject = importlib.import_module('rag_thesis.preparation')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.target = Path(self.tmp.name) / 'prepared'

    def test_wrong_source_row_counts_stop_before_writing(self):
        if not hasattr(self.subject, 'prepare_to_directory'):
            self.fail('prepare_to_directory 구현이 아직 없습니다')
        with self.assertRaisesRegex(ValueError, 'source_row_count'):
            self.subject.prepare_to_directory({'train': [], 'validation': []}, lambda text: 5,
                                              self.target, {'revision': 'fixture'}, {'train': 1, 'validation': 1})
        self.assertFalse(self.target.exists())

    def test_real_bundle_has_no_answers_in_inputs_and_is_read_back(self):
        if not hasattr(self.subject, 'prepare_to_directory'):
            self.fail('prepare_to_directory 구현이 아직 없습니다')
        result = self.subject.prepare_to_directory(
            {'train': [row('t')], 'validation': [row('v', '다른 문서', '다른 질문')]},
            lambda text: 5, self.target, {'revision': 'fixture'}, {'train': 1, 'validation': 1})
        self.assertEqual(result['metadata']['summary']['eligible_documents'], 2)
        from rag_thesis.artifacts import read_bundle
        records, metadata = read_bundle(self.target)
        self.assertEqual(metadata['revision'], 'fixture')
        self.assertTrue(all(set(r) == {'query_id', 'question', 'source_doc_id'} for r in records['queries']))
        self.assertTrue(all(set(r) == {'doc_id', 'text'} for r in records['corpus']))

    def test_cli_refuses_local_execution_without_creating_output(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/prepare_data.py'
        if not script.exists():
            self.fail('prepare_data.py 구현이 아직 없습니다')
        run = subprocess.run([sys.executable, str(script), '--root', self.tmp.name,
                              '--output', str(self.target)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn('학교 GPU Job', run.stderr)
        self.assertFalse(self.target.exists())


if __name__ == '__main__':
    unittest.main()
