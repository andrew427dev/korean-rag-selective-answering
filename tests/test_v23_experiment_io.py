import copy
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import shutil
from types import SimpleNamespace

from rag_thesis.artifacts import file_sha256, write_bundle
from rag_thesis.contracts import Document, GenerationResult, Query, Retrieval, ScoredDocument
from rag_thesis.experiment_runner import build_experiment_plan, execute_experiment


class ExperimentIOTests(unittest.TestCase):
    def setUp(self):
        self.subject = importlib.import_module('rag_thesis.experiment_io')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ids = [f'q{i:03}' for i in range(200)]
        self.queries = {q: Query(q, '가상 질문', 's' + q) for q in self.ids}
        self.labels = {q: {'split': 'train', 'is_impossible': i % 2 == 0,
                          'references': [] if i % 2 == 0 else ['서울']} for i, q in enumerate(self.ids)}
        self.pilot = {'query_ids': ['p'], 'source_doc_ids': ['pilot-source']}
        self.plan = {'phase': 'calibration', 'query_ids': self.ids,
                     'excluded_pilot_source_ids': ['pilot-source']}

    def test_fixed_200_requires_balance_train_eligible_and_source_disjoint(self):
        self.subject.validate_calibration_inputs(self.plan, self.queries, self.labels, set(self.ids), self.pilot)
        for mutate in ('199', 'duplicate', 'validation', 'imbalance', 'source_overlap', 'ineligible'):
            plan, queries, labels, eligible = copy.deepcopy(self.plan), dict(self.queries), copy.deepcopy(self.labels), set(self.ids)
            if mutate == '199':
                plan['query_ids'] = self.ids[:-1]
            elif mutate == 'duplicate':
                plan['query_ids'] = [self.ids[0]] * 200
            elif mutate == 'validation':
                labels[self.ids[0]]['split'] = 'validation'
            elif mutate == 'imbalance':
                labels[self.ids[0]].update(is_impossible=False, references=['서울'])
            elif mutate == 'source_overlap':
                queries[self.ids[0]] = replace(queries[self.ids[0]], source_doc_id='pilot-source')
            else:
                eligible.remove(self.ids[0])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.subject.validate_calibration_inputs(plan, queries, labels, eligible, self.pilot)

    def test_pinned_calibration_plan_hash_cannot_silently_resample(self):
        path = self.root / 'data/annotations/calibration-v1/private/plan.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(self.plan))
        with self.assertRaisesRegex(ValueError, 'evidence_hash_mismatch'):
            self.subject.load_calibration_plan(self.root)
        with patch.object(self.subject, 'CALIBRATION_PLAN_SHA256', file_sha256(path)):
            self.assertEqual(self.subject.load_calibration_plan(self.root), self.plan)
            path.write_text(json.dumps({**self.plan, 'query_ids': self.ids[::-1]}))
            with self.assertRaisesRegex(ValueError, 'evidence_hash_mismatch'):
                self.subject.load_calibration_plan(self.root)

    def test_calibration_analysis_requires_200_terminals_and_error_limit(self):
        warmups = ['w1', 'w2', 'w3', 'w4', 'w5']
        plan = build_experiment_plan('calibration', self.ids, warmups, None)
        docs = tuple(ScoredDocument(Document(str(i), '지문'), .9 - i / 10) for i in range(3))
        retrievals = {q: Retrieval(q, docs, 1.) for q in self.ids}
        config = {'phase': 'calibration', 'g3_warmup_query_ids': warmups}
        result = execute_experiment(plan, self.queries, retrievals,
                                    lambda *a, **k: GenerationResult('서울', 'eos', 10, 1, 10.),
                                    self.root / 'run', config)
        rows = self.subject.calibration_rows(result['predictions'], self.ids, self.queries, self.labels,
                                             {q: {'scores': [.9, .8, .7]} for q in self.ids})
        self.assertEqual(len(rows), 200)
        with self.assertRaisesRegex(ValueError, '200_terminal'):
            self.subject.calibration_rows(result['predictions'][:-1], self.ids, self.queries, self.labels, {})
        def corrupted(n):
            return [replace(p, status='error', answer_text='', error_type='max_tokens') if i < n else p
                    for i, p in enumerate(result['predictions'])]
        self.assertEqual(len(self.subject.calibration_rows(corrupted(10), self.ids, self.queries, self.labels, {q: {'scores': [.9]} for q in self.ids})), 200)
        with self.assertRaisesRegex(ValueError, 'calibration_error_rate'):
            self.subject.calibration_rows(corrupted(11), self.ids, self.queries, self.labels, {})
        timed = [replace(p, status='error', answer_text='', error_type='timeout') if i < 2 else p
                 for i, p in enumerate(result['predictions'])]
        with self.assertRaisesRegex(ValueError, 'repeated_timeouts'):
            self.subject.calibration_rows(timed, self.ids, self.queries, self.labels, {})

    def test_run_identity_and_completed_keys_checked_before_analysis(self):
        warmups = ['w1', 'w2', 'w3', 'w4', 'w5']
        plan = build_experiment_plan('calibration', self.ids[:1], warmups, None)
        query = {q: self.queries[q] for q in plan['query_ids']}
        docs = tuple(ScoredDocument(Document(str(i), '지문'), .9 - i / 10) for i in range(3))
        retrievals = {q: Retrieval(q, docs, 1.) for q in query}
        run = self.root / 'run'
        execute_experiment(plan, query, retrievals,
                           lambda *a, **k: GenerationResult('서울', 'eos', 10, 1, 10.),
                           run, {'phase': 'calibration', 'g3_warmup_query_ids': warmups})
        manifest, predictions = self.subject.read_experiment_run(self.root, run)
        self.assertEqual(len(predictions), 1)
        manifest['plan']['tau'] = .8
        (run / 'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'run_identity'):
            self.subject.read_experiment_run(self.root, run)

    def test_cli_mac_rejects_before_model_or_output(self):
        scripts = Path(__file__).resolve().parents[1] / 'scripts'
        commands = [
            [str(scripts / 'run_experiment.py'), '--phase', 'calibration', '--g2-gate', 'none',
             '--g3-gate', 'none', '--approval', 'none'],
            [str(scripts / 'analyze_experiment.py'), 'calibrate', '--approval', 'none'],
            [str(scripts / 'analyze_experiment.py'), 'report', '--audit', 'none',
             '--g6-gate', 'none', '--destination', str(self.root / 'report')],
        ]
        for args in commands:
            run = subprocess.run([sys.executable, *args, '--root', str(self.root),
                                  '--run-dir', str(self.root / 'run')], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn('학교 GPU Job', run.stderr)
        self.assertEqual(list(self.root.iterdir()), [])

    def fixture(self):
        from rag_thesis.protocol_v23 import PROTOCOL_ID
        source = Path(__file__).resolve().parents[1]
        def save(relative, value):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, ensure_ascii=False))
            return path
        for folder in ('src', 'prompts'):
            shutil.copytree(source / folder, self.root / folder, ignore=shutil.ignore_patterns('__pycache__'))
        (self.root / 'scripts').mkdir()
        for name in ('run_experiment.py', 'analyze_experiment.py'):
            shutil.copy2(source / 'scripts' / name, self.root / 'scripts' / name)
        save('configs/assets.json', {})
        (self.root / 'requirements.lock.txt').write_text('numpy==2.3.5\n')
        pids = [f'p{i:02}' for i in range(40)]
        queries = {**self.queries, **{q: Query(q, '예비 가상 질문', 'pilot-source') for q in pids}}
        labels = {**self.labels, **{q: {'split': 'train', 'is_impossible': False, 'references': ['서울']} for q in pids}}
        write_bundle(self.root / 'data/prepared/v1', {
            'queries': [asdict(x) for x in queries.values()],
            'labels': [{'query_id': q, **label} for q, label in labels.items()],
            'corpus': [{'doc_id': str(i), 'text': '서울은 가상 정답'} for i in range(3)]}, {})
        prompt_hashes = {p.name: file_sha256(p) for p in (self.root / 'prompts').iterdir()}
        write_bundle(self.root / 'data/retrieval/v2', {
            'eligible_ids': [{'query_id': q} for q in queries],
            'retrievals': [{'query_id': q, 'document_ids': ['0', '1', '2'], 'scores': [.9, .8, .7]} for q in queries]},
            {'prompt_sha256': prompt_hashes, 'code_sha256': {}, 'embedding_config': {}})
        save('runs/pilot-v2/manifest.json', {'plan': {'query_ids': pids, 'warmup_query_ids': pids[:5], 'source_doc_ids': ['pilot-source']}})
        cplan = save(self.subject.CALIBRATION_PLAN_PATH, self.plan)
        evidence = ['data/prepared/v1/manifest.json', 'data/retrieval/v2/manifest.json',
                    'runs/pilot-v2/manifest.json', 'requirements.lock.txt', 'configs/assets.json']
        evidence += ['prompts/' + x for x in prompt_hashes]
        required = []
        for gate_id, rel in [('G1', 'diagnostics/G1.json'), ('G2', 'diagnostics/G2-gate-v2-20261005.json'),
                             ('G3', 'diagnostics/G3-gate-20261005.json')]:
            hashes = {x: file_sha256(self.root / x) for x in evidence}
            path = save(rel, {'gate_id': gate_id, 'status': 'passed', 'evidence_paths': evidence,
                              'evidence_sha256': hashes})
            required.append({'gate_id': gate_id, 'path': rel, 'sha256': file_sha256(path)})
        approval = save('diagnostics/approval.json', {
            'protocol_id': PROTOCOL_ID, 'schema_version': 1, 'design_approved': True, 'implementation_approved': True,
            'authorized_stages': ['calibration', 'analysis', 'final_evaluation'],
            'user_statement': '합성 검사용 승인', 'evidence_reference': 'synthetic-only',
            'recorded_at': '2026-10-05T13:00:00+09:00', 'required_prerequisites': required})
        args = SimpleNamespace(phase='calibration', approval=approval, run_dir=self.root / 'runs/calibration',
                               g2_gate=self.root / required[1]['path'], g3_gate=self.root / required[2]['path'],
                               g4b_gate=None, g5_gate=None)
        return args, file_sha256(cplan)

    def test_preflight_is_read_only_and_links_real_approval_and_fixed_ids(self):
        args, digest = self.fixture()
        with patch.object(self.subject, 'CALIBRATION_PLAN_SHA256', digest):
            context = self.subject.prepare_experiment(self.root, args)
            self.assertEqual(context['plan']['query_ids'], self.ids)
            self.assertEqual(len(context['plan']['tasks']), 200)
            self.assertEqual(context['frozen']['g3_warmup_query_ids'], [f'p{i:02}' for i in range(5)])
            self.assertEqual(context['frozen']['input_sha256'][self.subject.CALIBRATION_PLAN_PATH], digest)
            self.assertFalse(args.run_dir.exists())
            args.phase = 'final'
            with self.assertRaisesRegex(ValueError, 'G4b_and_G5'):
                self.subject.prepare_experiment(self.root, args)
            args.phase = 'calibration'
            args.g2_gate = args.g3_gate
            with self.assertRaisesRegex(ValueError, 'gate_path'):
                self.subject.prepare_experiment(self.root, args)

    def test_calibrate_writes_verifiable_v23_gate_not_old_human_flag(self):
        args, digest = self.fixture()
        # Synthetic lock contains numpy==2.3.5; the school runtime check runs unmocked elsewhere.
        with (
            patch.object(self.subject, 'CALIBRATION_PLAN_SHA256', digest),
            patch.object(self.subject.platform, 'python_version', return_value='3.12.14'),
            patch.object(self.subject.importlib.metadata, 'version', side_effect={'numpy': '2.3.5'}.__getitem__),
        ):
            context = self.subject.prepare_experiment(self.root, args)
            docs = tuple(ScoredDocument(Document(str(i), '서울은 가상 정답'), .9 - i / 10) for i in range(3))
            retrievals = {q: Retrieval(q, docs, 1.) for q in self.ids}
            execute_experiment(context['plan'], context['queries'], retrievals,
                               lambda *a, **k: GenerationResult('서울', 'eos', 10, 1, 10.),
                               args.run_dir, context['frozen'])
            with patch.object(self.subject, 'verify_assets'), patch.object(self.subject, 'calibration_oob', return_value={'synthetic_stub': True}) as oob:
                result = self.subject.analyze_calibration(self.root, args.run_dir, args.approval)
            oob.assert_called_once()
            self.assertEqual(oob.call_args.kwargs, {'seed': 47, 'repetitions': 1000})
            gate = json.loads((self.root / 'diagnostics/G4b-gate-v23.json').read_text())
            self.assertEqual(gate['gate_id'], 'G4b')
            self.assertEqual(gate['protocol_id'], 'korean-rag-v2.3')
            self.assertEqual(gate['status'], 'passed')
            self.assertNotIn('human_annotations_completed', gate)
            for name, expected in gate['evidence_sha256'].items():
                self.assertEqual(file_sha256(self.root / name), expected)
            threshold = json.loads((args.run_dir / 'threshold.json').read_text())
            self.assertEqual(threshold['selection']['all_abstain_baseline']['mean_char_f1'], .5)
            with self.assertRaisesRegex(FileExistsError, 'preserve_existing_analysis'):
                with patch.object(self.subject, 'verify_assets'):
                    self.subject.analyze_calibration(self.root, args.run_dir, args.approval)

    def test_calibration_analysis_rejects_wrong_installed_environment_before_statistics(self):
        args, digest = self.fixture()
        # Synthetic lock contains numpy==2.3.5; the school runtime check runs unmocked elsewhere.
        with (
            patch.object(self.subject, 'CALIBRATION_PLAN_SHA256', digest),
            patch.object(self.subject.platform, 'python_version', return_value='3.12.14'),
            patch.object(self.subject.importlib.metadata, 'version', side_effect={'numpy': '2.3.5'}.__getitem__),
        ):
            context = self.subject.prepare_experiment(self.root, args)
            docs = tuple(ScoredDocument(Document(str(i), '서울은 가상 정답'), .9 - i / 10) for i in range(3))
            retrievals = {q: Retrieval(q, docs, 1.) for q in self.ids}
            execute_experiment(context['plan'], context['queries'], retrievals,
                               lambda *a, **k: GenerationResult('서울', 'eos', 10, 1, 10.),
                               args.run_dir, context['frozen'])
            with patch.object(self.subject, 'verify_assets'), patch('importlib.metadata.version', return_value='0.0.0'), patch.object(self.subject, 'calibration_oob', return_value={'synthetic_stub': True}) as oob:
                with self.assertRaisesRegex(ValueError, 'environment_version_changed'):
                    self.subject.analyze_calibration(self.root, args.run_dir, args.approval)
                oob.assert_not_called()
            with patch.object(self.subject, 'verify_assets'), patch('platform.python_version', return_value='3.14.0'), patch.object(self.subject, 'calibration_oob') as oob:
                with self.assertRaisesRegex(ValueError, 'python_version_changed'):
                    self.subject.analyze_calibration(self.root, args.run_dir, args.approval)
                oob.assert_not_called()
            self.assertFalse((args.run_dir / 'threshold.json').exists())
            self.assertFalse((self.root / 'diagnostics/G4b-gate-v23.json').exists())

    def test_run_request_checks_environment_and_completed_resume_never_loads_models(self):
        args, digest = self.fixture()
        calls = []
        class FakeGenerator:
            events = []
            def __call__(self, messages, max_new_tokens, timeout_s):
                calls.append(max_new_tokens)
                return GenerationResult('서울', 'eos', 10, 1, 10.)
            def close(self):
                pass
        def measurement(root, ids, warmup_ids, destination):
            destination.mkdir()
            docs = tuple(ScoredDocument(Document(str(i), '서울은 가상 정답'), .9 - i / 10) for i in range(3))
            for q in ids:
                (destination / (q + '.json')).write_text(json.dumps({'synthetic': q}))
            return {q: Retrieval(q, docs, 1.) for q in ids}
        with patch.object(self.subject, 'CALIBRATION_PLAN_SHA256', digest), patch.object(self.subject, 'require_school_job'), patch.object(self.subject, 'verify_execution_environment') as env, patch.object(self.subject, 'measure_retrieval', side_effect=measurement) as measure, patch.object(self.subject, 'make_generator', return_value=FakeGenerator()) as make:
            self.assertEqual(self.subject.run_request(self.root, args), 0)
            self.assertEqual(len(calls), 200)
            manifest, predictions = self.subject.read_experiment_run(self.root, args.run_dir)
            self.assertEqual(len(predictions), 200)
            self.assertEqual(len(manifest['config']['retrieval_timing_sha256']), 200)
            before = (args.run_dir / 'predictions.jsonl').read_bytes()
            self.assertEqual(self.subject.run_request(self.root, args), 0)
            measure.assert_called_once()
            make.assert_called_once()
            self.assertEqual(env.call_count, 2)
            self.assertEqual((args.run_dir / 'predictions.jsonl').read_bytes(), before)
            self.assertEqual(len(calls), 200)

    def test_final_freeze_requires_actual_nested_audit_files_and_qa_threshold(self):
        from test_v23_audit import AuditTests
        audit_test = AuditTests()
        audit_test.setUp()
        plan, first, repeats = audit_test.fixture()
        for name in ('prepared', 'retrieval'):
            path = self.root / ('data/' + name + '/v1/manifest.json' if name == 'prepared' else 'data/retrieval/v2/manifest.json')
            path.parent.mkdir(parents=True)
            path.write_text('{}')
        plan['input_sha256'] = {
            'prepared': file_sha256(self.root / 'data/prepared/v1/manifest.json'),
            'retrieved': file_sha256(self.root / 'data/retrieval/v2/manifest.json')}
        sample = {k: v for k, v in plan.items() if k not in ('document_texts', 'human_attestation', 'review_events')}
        sample_path = self.root / 'sample.json'
        sample_path.write_text(json.dumps(sample))
        audit_dir = self.root / 'audit'
        audit_test.a.freeze_audit(first, repeats, [], plan, audit_dir)
        threshold_path = self.root / 'threshold.json'
        threshold_path.write_text(json.dumps({'protocol_id': 'korean-rag-v2.3', 'sample_count': 200,
            'calibration_error_count': 0, 'selection': {'selection_rule': 'max_original_char_f1_then_em_then_min_tau', 'tau': .5}}))
        g4b = {'threshold_path': 'threshold.json', 'evidence_sha256': {'threshold.json': file_sha256(threshold_path)}}
        g5 = {'final_sample_plan_path': 'sample.json', 'audit_manifest_path': 'audit/manifest.json',
              'evidence_sha256': {str(p.relative_to(self.root)): file_sha256(p)
                                 for p in [sample_path, *audit_dir.iterdir()]}}
        inputs = {'queries': {x['query_id']: Query(**x) for x in audit_test.inputs[0]}}
        labels = {x['query_id']: x for x in audit_test.inputs[1]}
        result = self.subject._final_freezes(self.root, g4b, g5, inputs, labels, set(inputs['queries']))
        self.assertEqual(len(result[0]['query_ids']), 1200)
        self.assertEqual(result[1], .5)
        self.assertEqual(result[2]['audit_manifest_sha256'], file_sha256(audit_dir / 'manifest.json'))
        invalid_labels = copy.deepcopy(labels)
        invalid_labels[sample['query_ids'][0]]['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'frozen_final_identity_changed'):
            self.subject._final_freezes(self.root, g4b, g5, inputs, invalid_labels, set(inputs['queries']))
        (audit_dir / 'final-labels.json').write_text('[]')
        with self.assertRaisesRegex(ValueError, 'evidence_hash_mismatch'):
            self.subject._final_freezes(self.root, g4b, g5, inputs, labels, set(inputs['queries']))


if __name__ == '__main__':
    unittest.main()
