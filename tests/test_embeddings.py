"""중단된 임베딩의 완료 shard만 재사용하고 설정·입력 변경을 거부합니다."""

import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.embeddings')
        except ModuleNotFoundError:
            self.fail('embeddings 구현이 아직 없습니다')
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.destination = Path(self.tmp.name) / 'embeddings'
        self.items = [('a', '본문 a'), ('b', '본문 b'), ('c', '본문 c')]
        self.config = {'model_revision': 'fixture', 'dtype': 'float32'}

    def test_resumption_encodes_only_missing_shards(self):
        observed = []
        def interrupted(texts):
            observed.extend(texts)
            if '본문 c' in texts:
                raise RuntimeError('simulated interruption')
            return np.array([[1, 0], [0, 1]], dtype=np.float32)
        with self.assertRaisesRegex(RuntimeError, 'interruption'):
            self.subject.embed_shards(self.items, interrupted, self.destination, self.config, dimension=2, shard_size=2)
        self.assertEqual(len(list(self.destination.glob('shard-*.npz'))), 1)
        called = []
        def resumed(texts):
            called.extend(texts)
            return np.array([[-1, 0]], dtype=np.float32)
        matrix = self.subject.embed_shards(self.items, resumed, self.destination, self.config, dimension=2, shard_size=2)
        self.assertEqual(called, ['본문 c'])
        np.testing.assert_array_equal(matrix, [[1, 0], [0, 1], [-1, 0]])

    def test_changed_text_order_settings_and_dimension_are_rejected(self):
        self.subject.embed_shards(self.items, lambda t: np.array([[1, 0]] * len(t), dtype=np.float32),
                                  self.destination, self.config, dimension=2, shard_size=2)
        for items, config, dim in [(list(reversed(self.items)), self.config, 2),
                                   ([('a', '수정'), *self.items[1:]], self.config, 2),
                                   (self.items, {'model_revision': 'other'}, 2),
                                   (self.items, self.config, 3)]:
            with self.subTest(items=items, config=config, dim=dim), self.assertRaisesRegex(ValueError, 'identity'):
                self.subject.embed_shards(items, lambda t: self.fail('changed input must not encode'),
                                          self.destination, config, dimension=dim, shard_size=2)

    def test_wrong_shape_dtype_nonfinite_and_nonunit_are_not_checkpointed(self):
        for index, value in enumerate([np.ones((1, 2), dtype=np.float32),
                                      np.ones((3, 2), dtype=np.float16),
                                      np.full((3, 2), np.nan, dtype=np.float32),
                                      np.ones((3, 2), dtype=np.float32)]):
            target = self.destination / str(index)
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.subject.embed_shards(self.items, lambda t: value, target, self.config, dimension=2)
            self.assertFalse(list(target.glob('shard-*.npz')))

    def test_duplicate_ids_fail_before_creation(self):
        with self.assertRaises(ValueError):
            self.subject.embed_shards([('a', '가'), ('a', '나')], lambda t: None,
                                      self.destination, self.config, dimension=2)
        self.assertFalse(self.destination.exists())

    def test_completed_shard_reuses_checked_values_without_model_call(self):
        encoder = lambda t: np.array([[0, 1]] * len(t), dtype=np.float32)
        self.subject.embed_shards(self.items, encoder, self.destination, self.config, dimension=2)
        result = self.subject.embed_shards(self.items, lambda t: self.fail('unnecessary model call'),
                                           self.destination, self.config, dimension=2)
        np.testing.assert_array_equal(result, [[0, 1], [0, 1], [0, 1]])

    def test_corrupt_shard_is_rejected_not_silently_recomputed(self):
        self.subject.embed_shards(self.items, lambda t: np.array([[0, 1]] * len(t), dtype=np.float32),
                                  self.destination, self.config, dimension=2)
        path = next(self.destination.glob('shard-*.npz'))
        path.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            self.subject.embed_shards(self.items, lambda t: self.fail('corruption must stay visible'),
                                      self.destination, self.config, dimension=2)

    def test_valid_zip_with_changed_vectors_fails_internal_digest(self):
        self.subject.embed_shards(self.items, lambda t: np.array([[0, 1]] * len(t), dtype=np.float32),
                                  self.destination, self.config, dimension=2)
        path = next(self.destination.glob('shard-*.npz'))
        with np.load(path, allow_pickle=False) as archive:
            changed = {k: archive[k].copy() for k in archive.files}
        changed['vectors'] = np.array([[1, 0]] * 3, dtype=np.float32)
        np.savez(path, **changed)
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.subject.embed_shards(self.items, lambda t: self.fail('changed bytes must not re-encode'),
                                      self.destination, self.config, dimension=2)


if __name__ == '__main__':
    unittest.main()
