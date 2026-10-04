"""검색 산출물의 전체 구조와 결정적 표본의 순위·실제 입력 길이를 재검증합니다."""

from collections import Counter
from hashlib import sha256
import unicodedata

import numpy as np

from .contracts import Document, Query, Retrieval, ScoredDocument
from .strategies import build_messages


def _index(rows, key, fields=None):
    if fields is not None and any(set(r) != set(fields) for r in rows):
        raise ValueError('unexpected_fields')
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate_identity')
    return result


def _norm(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def audit_retrieval(prepared, retrieved, document_vectors, query_vectors,
                    source_questions, count_tokens, *, dimension=1024,
                    max_context_tokens=262144, recheck_count=40):
    docs = _index(prepared['corpus'], 'doc_id', ('doc_id', 'text'))
    queries = _index(prepared['queries'], 'query_id', ('query_id', 'question', 'source_doc_id'))
    labels = _index(prepared['labels'], 'query_id')
    qlengths = _index(prepared['query_lengths'], 'query_id')
    dlengths = _index(prepared['document_lengths'], 'doc_id')
    excluded = _index(prepared['query_exclusions'], 'query_id')
    dexcluded = _index(prepared['document_exclusions'], 'doc_id')
    if not docs or not queries or set(source_questions) != set(labels) or set(qlengths) != set(labels):
        raise ValueError('source_identity_coverage')
    if set(queries) & set(excluded) or set(queries) | set(excluded) != set(labels):
        raise ValueError('preparation_partition')
    if set(docs) & set(dexcluded) or set(docs) | set(dexcluded) != set(dlengths):
        raise ValueError('document_partition')
    for key, doc in docs.items():
        if sha256(_norm(doc['text']).encode()).hexdigest() != key:
            raise ValueError('document_identity')
    for key, row in dlengths.items():
        n = row['bge_tokens']
        if type(n) is not int or n <= 0 or (key in docs) != (n <= 8192):
            raise ValueError('document_length_eligibility')
    val_sources = {r['source_doc_id'] for r in labels.values() if r['split'] == 'validation'}
    val_questions = {_norm(source_questions[k]) for k, r in labels.items() if r['split'] == 'validation'}
    for key, label in labels.items():
        if label['split'] not in ('train', 'validation') or type(label['is_impossible']) is not bool:
            raise ValueError('invalid_label_metadata')
        if label['is_impossible'] and label['references']:
            raise ValueError('impossible_reference_leak')
        reasons = []
        if label['split'] == 'train':
            if label['source_doc_id'] in val_sources:
                reasons.append('validation_source_overlap')
            if _norm(source_questions[key]) in val_questions:
                reasons.append('validation_question_overlap')
        n = qlengths[key]['bge_tokens']
        if type(n) is not int or n <= 0:
            raise ValueError('query_length')
        if n > 8192:
            reasons.append('bge_query_too_long')
        if label['source_doc_id'] not in docs:
            reasons.append('source_document_excluded')
        if key in queries:
            q = queries[key]
            if q['question'] != source_questions[key] or q['source_doc_id'] != label['source_doc_id']:
                raise ValueError('source_question_mismatch')
            if reasons:
                raise ValueError('validation_overlap_or_ineligible_query')
        elif excluded[key]['reasons'] != reasons or not reasons:
            raise ValueError('preparation_exclusion_reasons')
    for array, count in ((document_vectors, len(docs)), (query_vectors, len(queries))):
        if (not isinstance(array, np.ndarray) or array.dtype != np.float32
                or array.shape != (count, dimension) or not np.isfinite(array).all()
                or not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5, rtol=0)):
            raise ValueError('invalid_embedding')
    hits = _index(retrieved['retrievals'], 'query_id',
                  ('query_id', 'document_ids', 'scores', 'generation_input_tokens', 'retrieval_ms', 'timing_status'))
    eligible = _index(retrieved['eligible_ids'], 'query_id', ('query_id',))
    rejected = _index(retrieved['exclusions'], 'query_id', ('query_id', 'reasons'))
    if (set(hits) != set(queries) or set(eligible) & set(rejected)
            or set(eligible) | set(rejected) != set(queries)):
        raise ValueError('retrieval_partition')
    doc_set = set(docs)
    for key, row in hits.items():
        ids, scores, lengths = row['document_ids'], row['scores'], row['generation_input_tokens']
        if (len(ids) != 3 or len(set(ids)) != 3 or not set(ids) <= doc_set
                or len(scores) != 3 or not np.isfinite(scores).all()
                or any(abs(s) > 1.000001 for s in scores)):
            raise ValueError('invalid_top_three')
        if list(zip(ids, scores)) != sorted(zip(ids, scores), key=lambda x: (-x[1], x[0])):
            raise ValueError('invalid_hit_order')
        if row['retrieval_ms'] is not None or row['timing_status'] != 'not_measured_for_research':
            raise ValueError('preparation_latency_misrepresented')
        keys = ('A', 'B', 'C', 'D_gate', 'D_answer')
        if (set(lengths) != set(keys) or any(type(n) is not int or n < 1 for n in lengths.values())
                or not lengths['A'] == lengths['C'] == lengths['D_answer']):
            raise ValueError('invalid_prompt_lengths')
        reasons = ['generation_input_too_long:'+k for k in keys if lengths[k] > 16384]
        if max(lengths.values()) + 64 > max_context_tokens:
            reasons.append('insufficient_context_reserve')
        if (bool(reasons) != (key in rejected)
                or (reasons and reasons != rejected[key]['reasons'])):
            raise ValueError('generation_eligibility_mismatch')
    # 등간격의 결정적 검증 표본이며 연구 표집 seed 42/43과는 무관합니다.
    indices = np.unique(np.linspace(0, len(queries)-1, min(recheck_count, len(queries)), dtype=int))
    query_order, doc_order = list(queries), list(docs)
    for i in indices:
        key = query_order[i]
        row = hits[key]
        scores = document_vectors @ query_vectors[i]
        ranked = np.lexsort((np.asarray(doc_order), -scores))[:3]
        if ([doc_order[j] for j in ranked] != row['document_ids']
                or not np.allclose(scores[ranked], row['scores'], rtol=0, atol=2e-6)):
            raise ValueError('search_recheck_mismatch')
        q = Query(**queries[key])
        retrieval = Retrieval(key, tuple(ScoredDocument(Document(**docs[d]), s)
                                         for d, s in zip(row['document_ids'], row['scores'])), 0)
        for stage, strategy in (('answer', 'A'), ('abstain', 'B'), ('sufficiency', 'D_gate')):
            if count_tokens(build_messages(q, retrieval, stage)) != row['generation_input_tokens'][strategy]:
                raise ValueError('prompt_length_recheck_mismatch')
    counts = {split: {'answerable': 0, 'impossible': 0} for split in ('train', 'validation')}
    for key in eligible:
        label = labels[key]
        counts[label['split']]['impossible' if label['is_impossible'] else 'answerable'] += 1
    def distribution(values):
        return dict(zip(('min', 'p50', 'p95', 'max'),
                        [float(v) for v in np.percentile(list(values), [0, 50, 95, 100])]))
    return {'document_count': len(docs), 'query_count': len(queries),
            'eligible_count': len(eligible), 'excluded_count': len(rejected),
            'eligible_counts': counts, 'independent_rechecks': len(indices),
            'recheck_query_ids': [query_order[i] for i in indices],
            'research_latency_measured': False,
            'preparation_exclusion_reasons': dict(Counter(r for v in excluded.values() for r in v['reasons'])),
            'retrieval_exclusion_reasons': dict(Counter(r for v in rejected.values() for r in v['reasons'])),
            'bge_document_tokens': distribution(dlengths[d]['bge_tokens'] for d in docs),
            'generation_input_tokens': {k: distribution(v['generation_input_tokens'][k] for v in hits.values())
                                        for k in ('A', 'B', 'C', 'D_gate', 'D_answer')}}
