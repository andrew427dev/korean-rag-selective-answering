"""실제 모델 없이 정확 FP32 cosine 검색의 수학·입력 계약 검증."""

import importlib
import unittest

import numpy as np


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.retrieval')
        except ModuleNotFoundError:
            self.fail('rag_thesis.retrieval 구현이 아직 없습니다')

    def test_l2_normalization_is_fp32_and_does_not_change_source(self):
        vectors = np.array([[3, 4], [0, 2]], dtype=np.float32)
        normalized = self.subject.normalize_vectors(vectors)
        self.assertEqual(normalized.dtype, np.dtype('float32'))
        np.testing.assert_allclose(normalized, [[0.6, 0.8], [0, 1]], atol=1e-7)
        np.testing.assert_array_equal(vectors, [[3, 4], [0, 2]])

    def test_normalization_rejects_zero_nonfinite_wrong_dtype_and_shape(self):
        invalid = [np.array([[0, 0]], dtype=np.float32),
                   np.array([[np.nan, 1]], dtype=np.float32),
                   np.array([[1, np.inf]], dtype=np.float32),
                   np.array([[1, 2]], dtype=np.float16),
                   np.array([1, 2], dtype=np.float32),
                   np.empty((0, 2), dtype=np.float32)]
        for vectors in invalid:
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                self.subject.normalize_vectors(vectors)

    def test_exact_top_three_scores_and_doc_id_tie_order(self):
        query = np.array([1, 0], dtype=np.float32)
        docs = np.array([[0, 1], [1, 0], [1, 0], [-1, 0]], dtype=np.float32)
        self.assertEqual(self.subject.exact_top_k(query, docs, ['middle', 'z', 'a', 'last']),
                         [('a', 1.0), ('z', 1.0), ('middle', 0.0)])

    def test_negative_cosines_are_retained_and_k_is_respected(self):
        query = np.array([1, 0], dtype=np.float32)
        docs = np.array([[0.6, 0.8], [-1, 0]], dtype=np.float32)
        result = self.subject.exact_top_k(query, docs, ['a', 'b'], k=2)
        self.assertEqual([key for key, _ in result], ['a', 'b'])
        self.assertAlmostEqual(result[0][1], 0.6, places=6)
        self.assertEqual(result[1][1], -1.0)

    def test_search_rejects_non_unit_vectors_instead_of_changing_frozen_embeddings(self):
        query = np.array([1, 0], dtype=np.float32)
        docs = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        for q, d in [(query * 2, docs), (query, docs * 2),
                     (np.array([np.nan, 0], dtype=np.float32), docs)]:
            with self.subTest(q=q, d=d), self.assertRaises(ValueError):
                self.subject.exact_top_k(q, d, ['a', 'b', 'c'])

    def test_search_rejects_duplicate_ids_dimension_mismatch_bad_dtype_and_bad_k(self):
        query = np.array([1, 0], dtype=np.float32)
        docs = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        invalid = [(query, docs, ['a', 'a', 'c'], 3),
                   (query, docs, ['a', 'b'], 3),
                   (query[:1], docs, ['a', 'b', 'c'], 3),
                   (query.astype(np.float64), docs, ['a', 'b', 'c'], 3),
                   (query, docs.astype(np.float16), ['a', 'b', 'c'], 3),
                   (query, docs, ['a', 'b', 'c'], 4),
                   (query, docs, ['a', 'b', 'c'], 0)]
        for q, d, ids, k in invalid:
            with self.subTest(ids=ids, k=k), self.assertRaises(ValueError):
                self.subject.exact_top_k(q, d, ids, k)


if __name__ == '__main__':
    unittest.main()
