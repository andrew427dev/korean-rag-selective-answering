"""v2.3 보정/본 평가 전용 실행기. 종결 오류도 불변 기록으로 보존한다."""
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from uuid import uuid4

from .artifacts import write_json_new
from .data import model_payload
from .journal import append_completed, load_completed
from .pilot import execution_order
from .protocol_v23 import PROTOCOL_ID, make_run_config_id, _object
from .strategies import run_strategy


def _ids(values):
    return (isinstance(values, list) and bool(values)
            and all(isinstance(x, str) and x.strip() for x in values)
            and len(values) == len(set(values)))


def build_experiment_plan(phase, query_ids, warmup_ids, tau):
    if phase not in ('calibration', 'final') or not _ids(query_ids):
        raise ValueError('invalid_experiment_phase_or_ids')
    if not _ids(warmup_ids) or len(warmup_ids) != 5:
        raise ValueError('invalid_warmup_ids')
    if phase == 'calibration':
        if tau is not None:
            raise ValueError('calibration_threshold_not_yet_selected')
        threshold = -1.000001  # A 분기에서 무시되는 유한 placeholder.
    else:
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau) or abs(tau) > 1.000002:
            raise ValueError('invalid_final_threshold')
        threshold = float(tau)
    ordered = execution_order(query_ids)
    if phase == 'calibration':
        ordered = [(q, s) for q, s in ordered if s == 'A']
    return {'protocol_id': PROTOCOL_ID, 'schema_version': 1, 'phase': phase,
            'query_ids': sorted(query_ids), 'warmup_query_ids': list(warmup_ids),
            'warmup_rule': 'unchanged_G3_pilot_five', 'order_seed': 48, 'rng': 'NumPy_PCG64',
            'tau': threshold, 'tau_is_calibrated': phase == 'final',
            'tasks': [{'query_id': q, 'strategy': s} for q, s in ordered]}


def execute_experiment(plan, queries, retrievals, generator, directory, frozen_config):
    expected = build_experiment_plan(plan['phase'], plan['query_ids'], plan['warmup_query_ids'],
                                     plan['tau'] if plan['phase'] == 'final' else None)
    if plan != expected or frozen_config.get('phase') != plan['phase']:
        raise ValueError('invalid_execution_plan')
    if plan['warmup_query_ids'] != frozen_config.get('g3_warmup_query_ids'):
        raise ValueError('fixed_G3_warmup_changed')
    if plan['phase'] == 'final' and any(
            not re.fullmatch(r'[0-9a-f]{64}', str(frozen_config.get(name, '')))
            for name in ('threshold_evidence_sha256', 'audit_manifest_sha256')):
        raise ValueError('final_freeze_required')
    ids = set(plan['query_ids'])
    if set(queries) != ids or set(retrievals) != ids:
        raise ValueError('experiment_input_ids_mismatch')
    # 전달받은 질문/검색값도 설정에 결합하여 재개 때 입력 변경을 숨기지 못하게 한다.
    inputs = {}
    for qid in sorted(ids):
        query, retrieval = queries[qid], retrievals[qid]
        if query.query_id != qid or retrieval.query_id != qid:
            raise ValueError('experiment_input_identity_changed')
        model_payload(query, retrieval)
        if (not math.isfinite(retrieval.retrieval_ms) or retrieval.retrieval_ms < 0
                or any(not math.isfinite(x.score) for x in retrieval.documents)):
            raise ValueError('invalid_retrieval_measurement')
        inputs[qid] = {'query': asdict(query), 'retrieval': asdict(retrieval)}
    input_hash = sha256(json.dumps(inputs, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                   separators=(',', ':')).encode()).hexdigest()
    tasks = [(row['query_id'], row['strategy']) for row in plan['tasks']]
    identity = {'protocol_id': PROTOCOL_ID, 'schema_version': 1, 'plan': plan,
                'config': frozen_config, 'model_inputs_sha256': input_hash,
                'expected_keys': [list(x) for x in tasks]}
    config_id = make_run_config_id(identity)
    manifest = {**identity, 'run_config_id': config_id}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = directory / 'manifest.json'
        if manifest_path.exists():
            if _object(manifest_path) != manifest:
                raise ValueError('frozen_run_changed')
        else:
            if (directory / 'predictions.jsonl').exists():
                raise ValueError('orphan_predictions_without_manifest')
            write_json_new(manifest_path, manifest)
        journal = directory / 'predictions.jsonl'
        completed = load_completed(journal, config_id)
        if not set(completed).issubset(set(tasks)):
            raise ValueError('unexpected_completed_prediction')
        if sum(p.error_type == 'timeout' for p in completed.values()) >= 2:
            raise RuntimeError('repeated_timeouts_requires_review')
        attempts = directory / 'attempts'
        attempts.mkdir(exist_ok=True)
        for query_id, strategy in tasks:
            if (query_id, strategy) in completed:
                continue
            attempt_id = uuid4().hex
            start = {'attempt_id': attempt_id, 'query_id': query_id, 'strategy': strategy,
                     'run_config_id': config_id, 'started_at': datetime.now(timezone.utc).isoformat()}
            write_json_new(attempts / (attempt_id + '-started.json'), start)
            result = run_strategy(queries[query_id], retrievals[query_id], strategy, plan['tau'],
                                  generator, run_config_id=config_id, timeout_s=300)
            append_completed(journal, result)
            completed[(query_id, strategy)] = result
            write_json_new(attempts / (attempt_id + '-completed.json'),
                           {**start, 'completed_at': datetime.now(timezone.utc).isoformat(),
                            'status': result.status, 'error_type': result.error_type})
            if sum(p.error_type == 'timeout' for p in completed.values()) >= 2:
                raise RuntimeError('repeated_timeouts_requires_review')
        predictions = [completed[key] for key in tasks]
        return {'run_config_id': config_id, 'predictions': predictions,
                'expected_count': len(tasks), 'complete': len(completed) == len(tasks)}
