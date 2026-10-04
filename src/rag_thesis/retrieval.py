"""FP32 dense 검색의 순수 수치 계층. 모델 적재·실제 임베딩은 별도입니다."""

import numpy as np


def _validate_matrix(vectors: np.ndarray) -> None:
    if (not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32
            or vectors.ndim != 2 or min(vectors.shape) <= 0
            or not np.all(np.isfinite(vectors))):
        raise ValueError('expected_finite_nonempty_fp32_matrix')


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    _validate_matrix(vectors)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError('invalid_vector_norm')
    return (vectors / norms).astype(np.float32)


def exact_top_k(query_vector: np.ndarray, document_vectors: np.ndarray,
                doc_ids: list[str], k: int = 3) -> list[tuple[str, float]]:
    _validate_matrix(document_vectors)
    if (not isinstance(query_vector, np.ndarray) or query_vector.dtype != np.float32
            or query_vector.ndim != 1 or query_vector.shape[0] != document_vectors.shape[1]
            or not np.all(np.isfinite(query_vector))):
        raise ValueError('invalid_query_vector')
    if (len(doc_ids) != len(document_vectors) or len(set(doc_ids)) != len(doc_ids)
            or any(not isinstance(i, str) or not i for i in doc_ids)):
        raise ValueError('invalid_document_ids')
    if type(k) is not int or not 1 <= k <= len(doc_ids):
        raise ValueError('invalid_top_k')
    if (not np.isclose(np.linalg.norm(query_vector), 1, atol=1e-5, rtol=0)
            or not np.allclose(np.linalg.norm(document_vectors, axis=1), 1,
                               atol=1e-5, rtol=0)):
        raise ValueError('embeddings_not_l2_normalized')
    scores = document_vectors @ query_vector
    order = sorted(range(len(doc_ids)), key=lambda i: (-float(scores[i]), doc_ids[i]))[:k]
    return [(doc_ids[i], float(scores[i])) for i in order]
