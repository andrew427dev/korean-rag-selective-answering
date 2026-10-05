"""실행·분석 CLI의 고정 입력과 증거 검증. 모델 호출과 사람 판정은 하지 않는다."""
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
from pathlib import Path
import platform
from types import SimpleNamespace
from uuid import uuid4

from .artifacts import file_sha256, read_bundle, write_json_new
from .assets import verify_assets

from .evaluation_contracts import CalibrationRow, OriginalLabel
from .evaluation_statistics import calibration_oob
from .experiment_runner import build_experiment_plan, execute_experiment
from .experiment_runtime import (G2_PATH, G3_PATH, cached_retrieval, load_runtime_inputs,
                                 require_school_job, measure_retrieval, make_generator)
from .final_sampling import validate_final_plan
from .journal import load_completed
from .protocol_v23 import PROTOCOL_ID, contained_path, make_run_config_id, verify_protocol_inputs, _hash_matches, _object
from .qa_calibration import select_qa_threshold

CALIBRATION_PLAN_PATH = 'data/annotations/calibration-v1/private/plan.json'
CALIBRATION_PLAN_SHA256 = '135edb54639ab0a39879967d23a62b2139c53c634ad74bff059351f6e86177ac'


def load_calibration_plan(root):
    path = contained_path(Path(root), Path(CALIBRATION_PLAN_PATH))
    _hash_matches(path, CALIBRATION_PLAN_SHA256)
    return _object(path)


def validate_calibration_inputs(plan, queries, labels, eligible_ids, pilot):
    ids = plan.get('query_ids', [])
    if (plan.get('phase') != 'calibration' or len(ids) != 200 or len(set(ids)) != 200
            or not set(ids).issubset(set(queries) & set(labels) & set(eligible_ids))):
        raise ValueError('fixed_calibration_200_required')
    excluded = set(pilot['source_doc_ids'])
    if (set(plan.get('excluded_pilot_source_ids', [])) != excluded
            or any(queries[q].source_doc_id in excluded for q in ids)
            or set(ids) & set(pilot['query_ids'])):
        raise ValueError('calibration_pilot_source_overlap')
    originals = [OriginalLabel(labels[q]['split'], labels[q]['is_impossible'],
                               tuple(labels[q]['references'])) for q in ids]
    if any(x.split != 'train' for x in originals) or sum(x.is_impossible for x in originals) != 100:
        raise ValueError('calibration_train_100_100_required')


def calibration_rows(predictions, ids, queries, labels, hits):
    if (len(ids) != 200 or len(set(ids)) != 200 or len(predictions) != 200
            or {(p.query_id, p.strategy) for p in predictions} != {(q, 'A') for q in ids}
            or len({p.run_config_id for p in predictions}) != 1):
        raise ValueError('calibration_200_terminal_A_required')
    if sum(p.error_type == 'timeout' for p in predictions) >= 2:
        raise ValueError('repeated_timeouts_requires_review')
    if sum(p.status == 'error' for p in predictions) > 10:
        raise ValueError('calibration_error_rate_exceeds_5_percent')
    originals = {q: OriginalLabel(labels[q]['split'], labels[q]['is_impossible'],
                                  tuple(labels[q]['references'])) for q in ids}
    if any(x.split != 'train' for x in originals.values()) or sum(x.is_impossible for x in originals.values()) != 100:
        raise ValueError('calibration_train_100_100_required')
    return [CalibrationRow(p.query_id, queries[p.query_id].source_doc_id, originals[p.query_id],
                           hits[p.query_id]['scores'][0], p) for p in predictions]


def read_experiment_run(root, run_dir):
    root = Path(root)
    run_dir = contained_path(root, Path(run_dir))
    manifest = _object(contained_path(root, run_dir / 'manifest.json'))
    identity = {k: v for k, v in manifest.items() if k != 'run_config_id'}
    if manifest.get('protocol_id') != PROTOCOL_ID or make_run_config_id(identity) != manifest.get('run_config_id'):
        raise ValueError('run_identity_changed')
    plan = manifest['plan']
    expected = build_experiment_plan(plan['phase'], plan['query_ids'], plan['warmup_query_ids'],
                                     plan['tau'] if plan['phase'] == 'final' else None)
    if plan != expected or manifest['expected_keys'] != [[r['query_id'], r['strategy']] for r in plan['tasks']]:
        raise ValueError('run_identity_plan_changed')
    for field in ('input_sha256', 'code_sha256', 'retrieval_timing_sha256'):
        for relative, digest in manifest['config'].get(field, {}).items():
            _hash_matches(contained_path(root, Path(relative)), digest)
    completed = load_completed(contained_path(root, run_dir / 'predictions.jsonl'), manifest['run_config_id'])
    keys = [tuple(x) for x in manifest['expected_keys']]
    if set(completed) != set(keys):
        raise ValueError('incomplete_or_unexpected_terminal_keys')
    return manifest, [completed[key] for key in keys]


def _check_approval(root, path, stage):
    path = contained_path(root, Path(path))
    record = _object(path)
    checked = verify_protocol_inputs(root, tuple(Path(x['path']) for x in record['required_prerequisites']), path)
    if stage not in checked['approval']['authorized_stages']:
        raise ValueError('stage_not_authorized')
    return checked


def _final_freezes(root, g4b, g5, inputs, labels, eligible):
    threshold_path = contained_path(root, Path(g4b['threshold_path']))
    sample_path = contained_path(root, Path(g5['final_sample_plan_path']))
    audit_path = contained_path(root, Path(g5['audit_manifest_path']))
    for gate, path in [(g4b, threshold_path), (g5, sample_path), (g5, audit_path)]:
        rel = str(path.relative_to(root.resolve()))
        if rel not in gate['evidence_sha256']:
            raise ValueError('final_inputs_missing_from_gate')
        _hash_matches(path, gate['evidence_sha256'][rel])
    threshold, sample, audit = _object(threshold_path), _object(sample_path), _object(audit_path)
    if (threshold.get('protocol_id') != PROTOCOL_ID or threshold.get('sample_count') != 200
            or threshold.get('calibration_error_count', 201) > 10
            or threshold.get('selection', {}).get('selection_rule') != 'max_original_char_f1_then_em_then_min_tau'):
        raise ValueError('invalid_frozen_qa_threshold')
    validate_final_plan(sample)
    if (sample.get('final_outputs_observed_at_sampling') is not False
            or audit.get('protocol_id') != PROTOCOL_ID or audit.get('schema_version') != 1
            or audit.get('first_count') != 100 or audit.get('repeat_count') != 10
            or audit.get('AI_evidence_labels_created') is not False
            or audit.get('human_attestation', {}).get('model_outputs_unseen') is not True
            or audit.get('human_attestation', {}).get('confirmed_by') != 'human'):
        raise ValueError('human_audit_freeze_required')
    hashes = audit.get('sha256', {})
    required = {'first-original.json', 'repeat-original.json', 'resolutions.json', 'final-labels.json', 'plan.json'}
    if set(hashes) != required:
        raise ValueError('incomplete_audit_freeze')
    for relative, digest in hashes.items():
        path = contained_path(root, audit_path.parent / relative)
        _hash_matches(path, digest)
        if g5['evidence_sha256'].get(str(path.relative_to(root.resolve()))) != digest:
            raise ValueError('audit_files_missing_from_G5')
    audit_plan = _object(audit_path.parent / 'plan.json')
    if any(audit_plan.get(key) != value for key, value in sample.items()):
        raise ValueError('audited_sample_changed')
    ids = sample['query_ids']
    if not set(ids).issubset(set(inputs['queries']) & set(labels) & set(eligible)):
        raise ValueError('final_ids_not_eligible')
    for q in ids:
        label = OriginalLabel(labels[q]['split'], labels[q]['is_impossible'], tuple(labels[q]['references']))
        if (label.split != 'validation' or sample['original_types'][q] != label.is_impossible
                or sample['source_mapping'][q] != inputs['queries'][q].source_doc_id):
            raise ValueError('frozen_final_identity_changed')
    for name, path in [('prepared', root / 'data/prepared/v1/manifest.json'),
                       ('retrieved', root / 'data/retrieval/v2/manifest.json')]:
        if sample['input_sha256'][name] != file_sha256(path):
            raise ValueError('frozen_final_input_changed')
    return sample, threshold['selection']['tau'], {
        'threshold_evidence_sha256': file_sha256(threshold_path),
        'audit_manifest_sha256': file_sha256(audit_path),
        'final_sample_sha256': file_sha256(sample_path)}, [threshold_path, sample_path, audit_path]


def prepare_experiment(root, args):
    """읽기 전용 사전 점검. 실제 모델/파일 쓰기는 run_request 뒤쪽에서 수행한다."""
    args = SimpleNamespace(**vars(args))
    for name in ('run_dir', 'approval', 'g2_gate', 'g3_gate', 'g4b_gate', 'g5_gate'):
        if getattr(args, name) is not None:
            setattr(args, name, contained_path(Path(root), Path(getattr(args, name))))
    root = Path(root).resolve()
    stage = {'calibration': 'calibration', 'final': 'final_evaluation'}.get(args.phase)
    if stage is None:
        raise ValueError('invalid_experiment_phase')
    if args.phase == 'final' and (args.g4b_gate is None or args.g5_gate is None):
        raise ValueError('final_requires_G4b_and_G5')
    run_dir = contained_path(root, Path(args.run_dir))
    checked = _check_approval(root, args.approval, stage)
    declared = {x['gate_id']: contained_path(root, Path(x['path']))
                for x in checked['approval']['required_prerequisites']}
    for gate_id, supplied, fixed in [('G2', args.g2_gate, G2_PATH), ('G3', args.g3_gate, G3_PATH)]:
        if contained_path(root, Path(supplied)) != declared[gate_id] or declared[gate_id] != root / fixed:
            raise ValueError('approved_gate_path_mismatch')
    inputs = load_runtime_inputs(root)
    prepared, _ = read_bundle(root / 'data/prepared/v1')
    retrieved, _ = read_bundle(root / 'data/retrieval/v2')
    labels = {x['query_id']: x for x in prepared['labels']}
    eligible = {x['query_id'] for x in retrieved['eligible_ids']}
    if len(labels) != len(prepared['labels']) or len(eligible) != len(retrieved['eligible_ids']):
        raise ValueError('duplicate_input_identity')
    extra_config, extra_paths = {}, []
    if args.phase == 'calibration':
        sample = load_calibration_plan(root)
        pilot = _object(root / 'runs/pilot-v2/manifest.json')['plan']
        validate_calibration_inputs(sample, inputs['queries'], labels, eligible, pilot)
        tau = None
        extra_paths.append(root / CALIBRATION_PLAN_PATH)
    else:
        for gate_id, supplied in [('G4b', args.g4b_gate), ('G5', args.g5_gate)]:
            if gate_id not in declared or contained_path(root, Path(supplied)) != declared[gate_id]:
                raise ValueError('final_requires_approved_G4b_and_G5')
        sample, tau, extra_config, extra_paths = _final_freezes(
            root, _object(declared['G4b']), _object(declared['G5']), inputs, labels, eligible)
    plan = build_experiment_plan(args.phase, sample['query_ids'], inputs['warmup_ids'], tau)
    code_files = sorted((root / 'src/rag_thesis').glob('*.py'))
    code_files += [root / 'scripts/run_experiment.py', root / 'scripts/analyze_experiment.py']
    if not code_files or any(not p.is_file() for p in code_files):
        raise ValueError('execution_code_required')
    input_paths = [root / p for p in inputs['input_sha256']]
    input_paths += [root / p for p in checked['prerequisite_sha256']]
    input_paths += [contained_path(root, Path(args.approval)), root / 'requirements.lock.txt',
                    root / 'configs/assets.json', *extra_paths]
    for bundle in ('data/prepared/v1', 'data/retrieval/v2'):
        input_paths += [contained_path(root, root / bundle / p) for p in _object(root / bundle / 'manifest.json')['files']]
    frozen = {'phase': args.phase, 'approval_path': str(contained_path(root, Path(args.approval)).relative_to(root)),
              'approval_sha256': checked['approval_sha256'], 'g2_gate_path': G2_PATH, 'g3_gate_path': G3_PATH,
              'g3_warmup_query_ids': inputs['warmup_ids'], 'advisor_approval': checked['approval'].get('advisor_approval'),
              'code_sha256': {str(p.relative_to(root)): file_sha256(contained_path(root, p)) for p in code_files},
              'input_sha256': {str(p.relative_to(root)): file_sha256(contained_path(root, p)) for p in sorted(set(input_paths))},
              'gpu': 'RTX 4000 Ada', 'bge_dtype': 'float32', 'qwen_dtype': 'bfloat16',
              'batch_size': 1, 'do_sample': False, 'answer_max_new_tokens': 64, 'judge_max_new_tokens': 32,
              'model_call_timeout_s': 300, 'warmup_stages_each_of_five_questions': ['answer', 'abstain', 'sufficiency'],
              **extra_config}
    return {'plan': plan, 'frozen': frozen, 'queries': {q: inputs['queries'][q] for q in plan['query_ids']},
            'labels': labels, 'runtime_inputs': inputs, 'run_dir': run_dir}


def analyze_calibration(root, run_dir, approval_path):
    """실제 200건 종결 기록으로만 QA 보정·OOB와 G4b를 생성한다."""
    approval_path = contained_path(Path(root), Path(approval_path))
    root, run_dir = Path(root).resolve(), contained_path(Path(root), Path(run_dir))
    checked = _check_approval(root, approval_path, 'analysis')
    verify_execution_environment(root)
    manifest, predictions = read_experiment_run(root, run_dir)
    if manifest['plan']['phase'] != 'calibration':
        raise ValueError('calibration_run_required')
    config = manifest['config']
    args = SimpleNamespace(phase='calibration', approval=approval_path, run_dir=run_dir,
                           g2_gate=config['g2_gate_path'], g3_gate=config['g3_gate_path'],
                           g4b_gate=None, g5_gate=None)
    context = prepare_experiment(root, args)
    if ({k: v for k, v in config.items() if k != 'retrieval_timing_sha256'} != context['frozen']
            or manifest['plan'] != context['plan'] or checked['approval_sha256'] != config['approval_sha256']):
        raise ValueError('calibration_frozen_context_changed')
    rows = calibration_rows(predictions, context['plan']['query_ids'], context['queries'],
                            context['labels'], context['runtime_inputs']['hits'])
    threshold_path, oob_path = run_dir / 'threshold.json', run_dir / 'oob.json'
    gate_path = root / 'diagnostics/G4b-gate-v23.json'
    if any(p.exists() for p in (threshold_path, oob_path, gate_path)):
        raise FileExistsError('preserve_existing_analysis')
    selection = select_qa_threshold(rows)
    oob = calibration_oob(rows, seed=47, repetitions=1000)
    threshold = {'protocol_id': PROTOCOL_ID, 'schema_version': 1, 'sample_count': 200,
                 'calibration_run_config_id': manifest['run_config_id'],
                 'calibration_error_count': sum(p.status == 'error' for p in predictions),
                 'original_type_counts': {'answerable': 100, 'impossible': 100},
                 'uses_human_evidence_labels': False, 'selection': selection}
    write_json_new(threshold_path, threshold)
    write_json_new(oob_path, oob)
    paths = {run_dir / 'manifest.json', run_dir / 'predictions.jsonl', threshold_path, oob_path}
    for field in ('input_sha256', 'code_sha256', 'retrieval_timing_sha256'):
        paths.update(contained_path(root, Path(p)) for p in config.get(field, {}))
    hashes = {str(p.relative_to(root)): file_sha256(p) for p in sorted(paths)}
    gate = {'protocol_id': PROTOCOL_ID, 'schema_version': 1, 'gate_id': 'G4b', 'status': 'passed',
            'checked_at': datetime.now(timezone.utc).isoformat(), 'reviewer': 'AI_automatic_protocol_checks',
            'approval_sha256': checked['approval_sha256'], 'run_config_id': manifest['run_config_id'],
            'threshold_path': str(threshold_path.relative_to(root)), 'oob_path': str(oob_path.relative_to(root)),
            'evidence_paths': list(hashes), 'evidence_sha256': hashes,
            'checks': {'unique_A_predictions': 200, 'original_types': '100/100', 'error_count': threshold['calibration_error_count'],
                       'second_timeout': False, 'selection_rule': selection['selection_rule'],
                       'oob_seed': 47, 'oob_repetitions': 1000, 'human_annotations_used': False}}
    write_json_new(gate_path, gate)
    return {'gate_path': str(gate_path), 'tau': selection['tau'], 'sample_count': 200}


def verify_execution_environment(root):
    """새 설치/다운로드 없이 이미 고정한 파일·배포 버전을 대조한다."""
    if platform.python_version() != '3.12.14':
        raise ValueError('python_version_changed')
    verify_assets(root, _object(root / 'configs/assets.json'))
    for line in (root / 'requirements.lock.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        name, expected = line.split('==')
        if importlib.metadata.version(name) != expected:
            raise ValueError('environment_version_changed:' + name)


def _resume_preflight(root, run_dir, context):
    path = run_dir / 'manifest.json'
    if not path.exists():
        if (run_dir / 'predictions.jsonl').exists():
            raise ValueError('orphan_predictions_without_manifest')
        return False
    manifest = _object(path)
    identity = {k: v for k, v in manifest.items() if k != 'run_config_id'}
    if make_run_config_id(identity) != manifest.get('run_config_id'):
        raise ValueError('run_identity_changed')
    config = manifest['config']
    if (manifest['plan'] != context['plan']
            or {k: v for k, v in config.items() if k != 'retrieval_timing_sha256'} != context['frozen']):
        raise ValueError('frozen_run_changed')
    for relative, digest in config.get('retrieval_timing_sha256', {}).items():
        _hash_matches(contained_path(root, Path(relative)), digest)
    expected = {(x['query_id'], x['strategy']) for x in context['plan']['tasks']}
    if manifest['expected_keys'] != [[x['query_id'], x['strategy']] for x in context['plan']['tasks']]:
        raise ValueError('invalid_expected_keys')
    done = load_completed(run_dir / 'predictions.jsonl', manifest['run_config_id'])
    if not set(done).issubset(expected):
        raise ValueError('unexpected_completed_prediction')
    if sum(p.error_type == 'timeout' for p in done.values()) >= 2:
        raise RuntimeError('repeated_timeouts_requires_review')
    return set(done) == expected


def run_request(root, args):
    require_school_job(root)
    context = prepare_experiment(root, args)
    root, run_dir = Path(root).resolve(), context['run_dir']
    verify_execution_environment(root)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / 'orchestration.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        planning = {'protocol_id': PROTOCOL_ID, 'plan': context['plan'], 'config': context['frozen']}
        planning_path = run_dir / 'planning.json'
        if planning_path.exists():
            if _object(planning_path) != planning:
                raise ValueError('frozen_planning_changed')
        else:
            write_json_new(planning_path, planning)
        if _resume_preflight(root, run_dir, context):
            manifest, predictions = read_experiment_run(root, run_dir)
            if args.phase == 'calibration':
                calibration_rows(predictions, context['plan']['query_ids'], context['queries'],
                                 context['labels'], context['runtime_inputs']['hits'])
            print(json.dumps({'complete': True, 'new_model_calls': 0, 'run_config_id': manifest['run_config_id'],
                              'predictions': len(predictions)}), flush=True)
            return 0
        event_dir = run_dir / 'events'
        event_dir.mkdir(exist_ok=True)
        report = {'phase': args.phase, 'started_at': datetime.now(timezone.utc).isoformat(),
                  'run_dir': str(run_dir.relative_to(root)), 'complete': False}
        isolated = None
        event_count = 0
        def persist_events():
            nonlocal event_count
            if isolated is not None:
                for event in isolated.events[event_count:]:
                    write_json_new(event_dir / f'worker-{uuid4().hex}.json', event)
                event_count = len(isolated.events)
        try:
            ids, warmups = context['plan']['query_ids'], context['plan']['warmup_query_ids']
            measured = run_dir / 'retrieval_measured'
            retrievals = measure_retrieval(root, ids, warmups, measured)
            frozen = {**context['frozen'], 'retrieval_timing_sha256': {
                str((measured / (q + '.json')).relative_to(root)): file_sha256(measured / (q + '.json')) for q in ids}}
            inputs = context['runtime_inputs']
            isolated = make_generator(root, {q: inputs['queries'][q] for q in warmups},
                                      {q: cached_retrieval(inputs, q) for q in warmups}, event_dir)
            def generate(messages, max_new_tokens, timeout_s):
                try:
                    return isolated(messages, max_new_tokens, timeout_s)
                finally:
                    persist_events()
            result = execute_experiment(context['plan'], context['queries'], retrievals, generate, run_dir, frozen)
            if args.phase == 'calibration':
                calibration_rows(result['predictions'], ids, context['queries'], context['labels'], inputs['hits'])
            report.update(complete=True, run_config_id=result['run_config_id'],
                          predictions=len(result['predictions']),
                          error_count=sum(p.status == 'error' for p in result['predictions']))
        except Exception as error:
            report.update(error_type=type(error).__name__, error=str(error))
            raise
        finally:
            try:
                if isolated is not None:
                    isolated.close()
                    persist_events()
            finally:
                report['finished_at'] = datetime.now(timezone.utc).isoformat()
                write_json_new(event_dir / f'execution-report-{uuid4().hex}.json', report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return 0
