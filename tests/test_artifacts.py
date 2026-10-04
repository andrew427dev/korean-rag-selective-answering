"""기록 파일을 실제 임시 폴더에서 작성·변조하여 동결 경계를 검증합니다."""

from hashlib import sha256
import importlib
import json
from pathlib import Path
import tempfile
import unittest


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.artifacts')
        except ModuleNotFoundError:
            self.fail('artifacts 구현이 아직 없습니다')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.destination = Path(self.tmp.name) / 'prepared'

    def test_bundle_roundtrip_verifies_count_and_hash(self):
        rows = {'queries': [{'query_id': 'q', 'question': '질문', 'source_doc_id': 'd'}],
                'corpus': [{'doc_id': 'd', 'text': '문서'}]}
        manifest = self.subject.write_bundle(self.destination, rows, {'purpose': 'fixture'})
        self.assertEqual(manifest['files']['queries.jsonl']['rows'], 1)
        data = (self.destination / 'queries.jsonl').read_bytes()
        self.assertEqual(manifest['files']['queries.jsonl']['sha256'], sha256(data).hexdigest())
        self.assertEqual(self.subject.read_bundle(self.destination), (rows, {'purpose': 'fixture'}))

    def test_existing_destination_is_not_overwritten(self):
        self.subject.write_bundle(self.destination, {'records': [{'x': 1}]}, {})
        original = (self.destination / 'records.jsonl').read_bytes()
        with self.assertRaises(FileExistsError):
            self.subject.write_bundle(self.destination, {'records': [{'x': 2}]}, {})
        self.assertEqual((self.destination / 'records.jsonl').read_bytes(), original)

    def test_tampering_is_rejected_before_rows_are_exposed(self):
        self.subject.write_bundle(self.destination, {'records': [{'x': 1}]}, {})
        (self.destination / 'records.jsonl').write_text('{"x":2}\n')
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.subject.read_bundle(self.destination)

    def test_wrong_row_count_is_rejected(self):
        self.subject.write_bundle(self.destination, {'records': [{'x': 1}]}, {})
        p = self.destination / 'manifest.json'
        m = json.loads(p.read_text()); m['files']['records.jsonl']['rows'] = 2
        p.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, 'row_count'):
            self.subject.read_bundle(self.destination)

    def test_path_escape_names_fail_without_creating_destination(self):
        for name in ['../escape', '/escape', 'a/b', '', '..']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.subject.write_bundle(self.destination, {name: []}, {})
        self.assertFalse(self.destination.exists())

    def test_symlink_target_is_rejected(self):
        self.subject.write_bundle(self.destination, {'records': [{'x': 1}]}, {})
        p = self.destination / 'records.jsonl'
        other = Path(self.tmp.name) / 'outside'; other.write_bytes(p.read_bytes())
        p.unlink(); p.symlink_to(other)
        with self.assertRaisesRegex(ValueError, 'path'):
            self.subject.read_bundle(self.destination)

    def test_no_manifest_means_incomplete_not_usable(self):
        self.destination.mkdir()
        (self.destination / 'records.jsonl').write_text('{"x":1}\n')
        with self.assertRaises(FileNotFoundError):
            self.subject.read_bundle(self.destination)


if __name__ == '__main__':
    unittest.main()
