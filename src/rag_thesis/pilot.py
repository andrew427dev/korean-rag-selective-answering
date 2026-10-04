"""예비 표집·실행 순서와 계산 예산. 최종 검수/평가 게이트를 대신하지 않습니다."""

from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np

from .contracts import Candidate, Query
from .data import sample_ids
from .artifacts import file_sha256, read_bundle, write_json_new
from .journal import append_completed, load_completed
from .strategies import run_strategy


def load_gated_retrieval(root, retrieval_dir, gate_path):
    """새 프롬프트 검색 묶음은 그 묶음을 감사한 G2 기록으로만 엽니다."""
    root, retrieval_dir, gate_path = (Path(p).resolve() for p in (root, retrieval_dir, gate_path))
    if root not in retrieval_dir.parents or root not in gate_path.parents:
        raise ValueError('outside_experiment_root')
    gate = json.loads(gate_path.read_text())
    if gate.get('gate_id') != 'G2' or gate.get('status') != 'passed':
        raise ValueError('prerequisite_not_passed')
    manifest = str((retrieval_dir / 'manifest.json').relative_to(root))
    evidence = gate['evidence_sha256']
    if manifest not in evidence:
        raise ValueError('retrieval_not_in_gate')
    for relative, expected in evidence.items():
        path = (root / relative).resolve()
        if root not in path.parents or file_sha256(path) != expected:
            raise ValueError('gate_evidence_changed:' + relative)
    retrieved, metadata = read_bundle(retrieval_dir)
    for name, expected in metadata['prompt_sha256'].items():
        if file_sha256(root / 'prompts' / name) != expected:
            raise ValueError('prompt_changed_requires_length_recheck')
    for name, expected in metadata['code_sha256'].items():
        if file_sha256(root / name) != expected:
            raise ValueError('retrieval_code_changed')
    return retrieved, metadata


def execution_order(query_ids):
    if not query_ids or len(set(query_ids)) != len(query_ids) or any(not q for q in query_ids):
        raise ValueError('invalid_query_identity')
    rng = np.random.Generator(np.random.PCG64(48))
    order = rng.permutation(sorted(query_ids)).tolist()
    strategies = ['A', 'B', 'C', 'D']
    return [(q, s) for index, q in enumerate(order)
            for s in strategies[index % 4:] + strategies[:index % 4]]


def plan_pilot(queries, labels, eligible_ids):
    qmap = {r['query_id']: r for r in queries}
    lmap = {r['query_id']: r for r in labels}
    eligible = {r['query_id'] for r in eligible_ids}
    if (len(qmap) != len(queries) or len(lmap) != len(labels) or len(eligible) != len(eligible_ids)
            or not eligible <= set(qmap) or not set(qmap) <= set(lmap)):
        raise ValueError('invalid_pilot_identity')
    candidates = [Candidate(Query(**qmap[k]), lmap[k]['is_impossible'])
                  for k in sorted(eligible) if lmap[k]['split'] == 'train']
    selected = sample_ids(candidates, {False: 20, True: 20}, 42, set())
    return {'phase': 'pilot', 'query_ids': selected, 'warmup_query_ids': selected[:5],
            'warmup_rule': 'lexicographically_first_five_selected_pilot_ids',
            'sampling_seed': 42, 'order_seed': 48, 'rng': 'NumPy_PCG64', 'numpy': np.__version__,
            'tau': -1.000001, 'tau_is_calibrated': False,
            'tasks': [{'query_id': q, 'strategy': s} for q, s in execution_order(selected)],
            'source_doc_ids': sorted({qmap[q]['source_doc_id'] for q in selected})}


def pilot_cost_report(predictions):
    by_query = {}
    configs = {p.run_config_id for p in predictions}
    for p in predictions:
        row = by_query.setdefault(p.query_id, {})
        if p.strategy in row or p.strategy not in {'A', 'B', 'C', 'D'}:
            raise ValueError('duplicate_or_unknown_strategy')
        if (set(p.timing_ms) != {'retrieval', 'judge', 'gate', 'answer'}
                or any(not isinstance(t, (float, int)) or not math.isfinite(t) or t < 0
                       for t in p.timing_ms.values())):
            raise ValueError('invalid_timing')
        row[p.strategy] = p
    if not by_query or len(configs) != 1 or any(set(row) != {'A', 'B', 'C', 'D'} for row in by_query.values()):
        raise ValueError('incomplete_or_mixed_pilot')
    observed, conservative = 0.0, 0.0
    for row in by_query.values():
        if len({p.timing_ms['retrieval'] for p in row.values()}) != 1:
            raise ValueError('inconsistent_shared_retrieval_timing')
        measured = row['A'].timing_ms['retrieval'] + sum(
            p.timing_ms[s] for p in row.values() for s in ('judge', 'gate', 'answer'))
        observed += measured
        conservative += measured + (row['A'].timing_ms['answer']
                                     if row['D'].finish_reason['answer'] == 'not_called' else 0)
    errors = Counter(p.error_type for p in predictions if p.status == 'error')
    error_rate = sum(errors.values()) / len(predictions)
    return {'questions': len(by_query), 'predictions': len(predictions),
            'observed_compute_ms': observed, 'all_d_generate_estimate_ms': conservative,
            'projection_seconds': {str(n): conservative / len(by_query) * n / 1000 for n in (1200, 600)},
            'error_rate': error_rate, 'error_types': dict(errors),
            'runtime_diagnostics_passed': error_rate <= .05 and errors['timeout'] < 2,
            'excluded_from_projection': ['model_loading', 'warmup', 'queue', 'io_and_orchestration'],
            'cost_is_guaranteed_upper_bound': False,
            'final_evaluation_size_decided': False}


def execute_pilot(plan, queries, retrievals, generator, directory, frozen_config):
    """질문-전략별 시작/종결을 보존합니다. 예외로 중단된 미완료 시도는 덮지 않습니다."""
    tasks = [(t['query_id'], t['strategy']) for t in plan['tasks']]
    expected = execution_order(plan['query_ids'])
    if tasks != expected or set(plan['query_ids']) != set(queries) or set(queries) != set(retrievals):
        raise ValueError('invalid_execution_plan')
    if plan['tau'] != -1.000001 or frozen_config.get('phase') != 'pilot':
        raise ValueError('not_pilot_configuration')
    payload = {'plan': plan, 'config': frozen_config}
    config_id = sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    manifest = {'run_config_id': config_id, **payload}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'run.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = directory / 'manifest.json'
        if target.exists():
            if json.loads(target.read_text()) != manifest:
                raise ValueError('frozen_run_changed')
        else:
            write_json_new(target, manifest)
        path = directory / 'predictions.jsonl'
        completed = load_completed(path, config_id)
        if not set(completed) <= set(tasks):
            raise ValueError('unexpected_completed_key')
        attempts = directory / 'attempts'
        attempts.mkdir(exist_ok=True)
        for query_id, strategy in tasks:
            if sum(p.error_type == 'timeout' for p in completed.values()) >= 2:
                raise RuntimeError('repeated_timeouts_require_diagnosis')
            if (query_id, strategy) in completed:
                continue
            attempt = uuid4().hex
            write_json_new(attempts / f'{attempt}-started.json', {
                'query_id': query_id, 'strategy': strategy, 'run_config_id': config_id,
                'started_at': datetime.now(timezone.utc).isoformat()})
            prediction = run_strategy(queries[query_id], retrievals[query_id], strategy,
                                      plan['tau'], generator, run_config_id=config_id, timeout_s=300)
            append_completed(path, prediction)
            completed[(query_id, strategy)] = prediction
            write_json_new(attempts / f'{attempt}-completed.json', {
                'query_id': query_id, 'strategy': strategy, 'run_config_id': config_id,
                'completed_at': datetime.now(timezone.utc).isoformat(), 'status': prediction.status})
            print(f'예비 종결 기록 {len(completed)}/{len(tasks)}: {strategy} {prediction.status}', flush=True)
        return {'run_config_id': config_id, 'predictions': [completed[t] for t in tasks]}
