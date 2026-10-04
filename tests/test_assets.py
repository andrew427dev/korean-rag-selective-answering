"""틀린 버전·파일·경로가 모델 적재 게이트를 통과하는 회귀를 막습니다."""

import copy
import importlib
from pathlib import Path
import tempfile
import unittest


class AssetTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.assets')
        except ModuleNotFoundError:
            self.fail('고정 자산의 무결성 검증 구현이 아직 없습니다')
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / 'models/example').mkdir(parents=True)
        (self.root / 'models/example/config.json').write_bytes(b'abc')
        self.manifest = {'schema_version': 1, 'assets': [{
            'id': 'example', 'repo': 'org/example', 'repo_type': 'model',
            'revision': 'a' * 40, 'license': 'mit', 'directory': 'models/example',
            'files': [{'path': 'config.json', 'size': 3,
                       'git_blob_sha1': 'f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f'}]}]}

    def test_success_checks_git_blob_and_records_independent_sha256(self):
        result = self.subject.verify_assets(self.root, self.manifest)
        self.assertEqual(result['total_bytes'], 3)
        self.assertEqual(result['assets'][0]['files'][0]['sha256'],
                         'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')

    def test_large_file_sha256_contract(self):
        item = self.manifest['assets'][0]['files'][0]
        del item['git_blob_sha1']
        item['sha256'] = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
        self.assertEqual(self.subject.verify_assets(self.root, self.manifest)['total_bytes'], 3)

    def test_same_size_corruption_is_rejected(self):
        (self.root / 'models/example/config.json').write_bytes(b'abd')
        with self.assertRaisesRegex(ValueError, 'hash_mismatch'):
            self.subject.verify_assets(self.root, self.manifest)

    def test_truncated_file_is_rejected(self):
        (self.root / 'models/example/config.json').write_bytes(b'ab')
        with self.assertRaisesRegex(ValueError, 'size_mismatch'):
            self.subject.verify_assets(self.root, self.manifest)

    def test_mutable_revision_is_rejected_before_reading_files(self):
        self.manifest['assets'][0]['revision'] = 'main'
        with self.assertRaisesRegex(ValueError, 'revision'):
            self.subject.verify_assets(self.root, self.manifest)

    def test_path_escape_is_rejected(self):
        for field in ('directory', 'path'):
            with self.subTest(field=field):
                manifest = copy.deepcopy(self.manifest)
                owner = manifest['assets'][0] if field == 'directory' else manifest['assets'][0]['files'][0]
                owner[field] = '../outside'
                with self.assertRaisesRegex(ValueError, 'path'):
                    self.subject.verify_assets(self.root, manifest)

    def test_symlink_escape_is_rejected(self):
        (self.root / 'outside').write_bytes(b'abc')
        (self.root / 'models/example/link').symlink_to(self.root / 'outside')
        self.manifest['assets'][0]['files'][0]['path'] = 'link'
        with self.assertRaisesRegex(ValueError, 'path'):
            self.subject.verify_assets(self.root, self.manifest)

    def test_duplicate_asset_or_file_is_rejected(self):
        for level in ('assets', 'files'):
            with self.subTest(level=level):
                manifest = copy.deepcopy(self.manifest)
                items = manifest['assets'] if level == 'assets' else manifest['assets'][0]['files']
                items.append(copy.deepcopy(items[0]))
                with self.assertRaisesRegex(ValueError, 'duplicate'):
                    self.subject.verify_assets(self.root, manifest)


if __name__ == '__main__':
    unittest.main()
