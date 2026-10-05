"""최종 평가/감사/반복의 독립 시드 층화 표집. 결과를 이용한 재표집은 없다."""
from hashlib import sha256
import json
import numpy as np

from .contracts import Candidate, Query
from .data import sample_ids
from .evaluation_contracts import OriginalLabel
from .protocol_v23 import PROTOCOL_ID


def validate_final_plan(plan):
    if plan.get('protocol_id') != PROTOCOL_ID or plan.get('schema_version') != 1:
        raise ValueError('invalid_final_plan_protocol')
    if plan.get('final_outputs_observed_at_sampling') is not False:
        raise ValueError('outputs_observed_before_sampling')
    types = plan.get('original_types', {})
    for key, count in [('query_ids', 1200), ('audit_query_ids', 100), ('repeat_query_ids', 10)]:
        ids = plan.get(key, [])
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError('invalid_final_sample_count')
        if any(type(types.get(q)) is not bool for q in ids) or sum(types[q] for q in ids) != count // 2:
            raise ValueError('invalid_final_type_balance')
    if not set(plan['repeat_query_ids']) <= set(plan['audit_query_ids']) <= set(plan['query_ids']):
        raise ValueError('invalid_nested_samples')
    if set(types) != set(plan['query_ids']) or set(plan.get('source_mapping', {})) != set(plan['query_ids']):
        raise ValueError('invalid_source_mapping')
    digest = sha256(json.dumps(plan['source_mapping'], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != plan.get('source_mapping_sha256'):
        raise ValueError('source_mapping_changed')
    for prefix, key, tag in [('first', 'audit', 'F'), ('repeat', 'repeat', 'R')]:
        mapping = plan.get(prefix + '_id_by_query', {})
        if mapping != {qid: f'{tag}-{n:04d}' for n, qid in enumerate(sorted(plan[key + '_query_ids']), 1)}:
            raise ValueError('internal_identity_changed')
    expected = {plan['repeat_id_by_query'][qid]: plan['first_id_by_query'][qid] for qid in plan['repeat_query_ids']}
    if plan.get('repeat_mapping') != expected:
        raise ValueError('repeat_mapping_changed')


def plan_final(queries: list[dict], labels: list[dict], eligible_ids: list[dict]) -> dict:
    qmap = {q['query_id']: q for q in queries}
    lmap = {q['query_id']: q for q in labels}
    eligible = {q['query_id'] for q in eligible_ids}
    if (len(qmap) != len(queries) or len(lmap) != len(labels) or len(eligible) != len(eligible_ids)
            or not eligible <= set(qmap) or not set(qmap) <= set(lmap)):
        raise ValueError('invalid_final_identity')
    candidates = []
    for qid in sorted(eligible):
        label = lmap[qid]
        original = OriginalLabel(label['split'], label['is_impossible'], tuple(label['references']))
        if original.split == 'validation':
            candidates.append(Candidate(Query(**qmap[qid]), original.is_impossible))
    chosen = sample_ids(candidates, {False: 600, True: 600}, 42, set())
    chosen_set = set(chosen)
    audit = sample_ids([c for c in candidates if c.query.query_id in chosen_set], {False: 50, True: 50}, 43, set())
    audit_set = set(audit)
    repeats = sample_ids([c for c in candidates if c.query.query_id in audit_set], {False: 5, True: 5}, 44, set())
    audit_order = np.random.Generator(np.random.PCG64(43)).permutation(audit).tolist()
    repeat_order = np.random.Generator(np.random.PCG64(44)).permutation(repeats).tolist()
    # 표시 ID는 표집/표시 순서 생성기와 별개다. F/R 내부 ID를 화면에서 사용하지 않는다.
    used = set()
    def display_ids(ids, seed):
        rng = np.random.Generator(np.random.PCG64(seed))
        result = {}
        for qid in ids:
            while True:
                value = f'V-{int(rng.integers(0, 1000000)):06d}'
                if value not in used:
                    break
            used.add(value)
            result[qid] = value
        return result
    first_ids = {qid: f'F-{i:04d}' for i, qid in enumerate(audit, 1)}
    repeat_ids = {qid: f'R-{i:04d}' for i, qid in enumerate(repeats, 1)}
    source_mapping = {qid: qmap[qid]['source_doc_id'] for qid in chosen}
    return {'protocol_id': PROTOCOL_ID, 'schema_version': 1,
            'query_ids': chosen, 'audit_query_ids': audit, 'repeat_query_ids': repeats,
            'audit_display_order': audit_order, 'repeat_display_order': repeat_order,
            'audit_display_ids': display_ids(audit_order, 43),
            'repeat_display_ids': display_ids(repeat_order, 44),
            'first_id_by_query': first_ids, 'repeat_id_by_query': repeat_ids,
            'repeat_mapping': {repeat_ids[q]: first_ids[q] for q in repeats},
            'original_types': {q: lmap[q]['is_impossible'] for q in chosen},
            'source_mapping': source_mapping,
            'source_mapping_sha256': sha256(json.dumps(source_mapping, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            'sampling_seeds': {'final': 42, 'audit': 43, 'repeat': 44},
            'numpy_version': np.__version__, 'rng': 'NumPy_PCG64',
            'final_outputs_observed_at_sampling': False}
