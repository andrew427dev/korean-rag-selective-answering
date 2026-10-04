"""사전 적격 질의의 고정 검색과 생성 입력 길이 검사. 모델 정답은 받지 않습니다."""

import numpy as np

from .contracts import Document, Query, Retrieval, ScoredDocument
from .data import generation_exclusion_reasons
from .retrieval import exact_top_k
from .strategies import build_messages


def prepare_retrievals(queries, corpus, query_vectors, document_vectors,
                       count_generation_tokens, max_context_tokens):
    if (not queries or not corpus
            or any(set(q) != {'query_id', 'question', 'source_doc_id'} for q in queries)
            or any(set(d) != {'doc_id', 'text'} for d in corpus)
            or len({q['query_id'] for q in queries}) != len(queries)
            or not isinstance(query_vectors, np.ndarray)
            or query_vectors.shape[0] != len(queries)):
        raise ValueError('invalid_or_leaky_search_inputs')
    documents = {d['doc_id']: Document(**d) for d in corpus}
    doc_ids = [d['doc_id'] for d in corpus]
    retrievals, eligible_ids, exclusions = [], [], []
    for index, row in enumerate(queries):
        query = Query(**row)
        hits = exact_top_k(query_vectors[index], document_vectors, doc_ids, k=3)
        # 이 객체는 프롬프트 길이 검사 전용입니다. 연구 지연은 별도 측정합니다.
        retrieval = Retrieval(query.query_id, tuple(ScoredDocument(documents[d], s) for d, s in hits), 0)
        lengths = {stage: count_generation_tokens(build_messages(query, retrieval, stage))
                   for stage in ('answer', 'abstain', 'sufficiency')}
        inputs = {'A': lengths['answer'], 'B': lengths['abstain'], 'C': lengths['answer'],
                  'D_gate': lengths['sufficiency'], 'D_answer': lengths['answer']}
        reasons = generation_exclusion_reasons(inputs, max_context_tokens)
        retrievals.append({'query_id': query.query_id, 'document_ids': [d for d, _ in hits],
                           'scores': [s for _, s in hits], 'generation_input_tokens': inputs,
                           'retrieval_ms': None, 'timing_status': 'not_measured_for_research'})
        if reasons:
            exclusions.append({'query_id': query.query_id, 'reasons': list(reasons)})
        else:
            eligible_ids.append({'query_id': query.query_id})
        if (index + 1) % 500 == 0:
            print(f'검색 및 생성 길이 검사 {index + 1}/{len(queries)}', flush=True)
    return {'retrievals': retrievals, 'eligible_ids': eligible_ids, 'exclusions': exclusions}
