"""합성 입력으로 버전 혼합·무단 경로·정답 계약 위반을 차단한다."""
from dataclasses import replace
from hashlib import sha256
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from rag_thesis.contracts import Prediction, Query


def prediction(query_id='q', strategy='A', status='answer', answer='서울'):
    return Prediction(query_id, strategy, 'run', status, answer, answer, '', None,
                      {'retrieval': 100., 'gate': 2., 'judge': 0., 'answer': 1000.},
                      {'answer': 4}, {'answer': 2}, {'answer': 'stop'}, None)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        try:
            self.c = importlib.import_module('rag_thesis.evaluation_contracts')
            self.p = importlib.import_module('rag_thesis.protocol_v23')
        except ModuleNotFoundError as error:
            self.fail(f'v2.3 구현 부재: {error.name}')

    def fixture(self, root, extra_gate=None):
        def save(name, value):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding='utf-8')
            return path
        evidence = {}
        original = Path(__file__).resolve().parents[1]
        for name in ('system', 'answer', 'abstain', 'sufficiency'):
            rel = f'prompts/{name}.txt'
            path = root / rel
            path.parent.mkdir(exist_ok=True)
            path.write_bytes((original / rel).read_bytes())
            evidence[rel] = sha256(path.read_bytes()).hexdigest()
        gates = []
        required = []
        for name in ['G1', 'G2', 'G3'] + ([extra_gate] if extra_gate else []):
            gate = {'gate_id': name, 'status': 'passed',
                    'evidence_paths': list(evidence), 'evidence_sha256': evidence}
            if name == 'G4b':
                gate.update(protocol_id='korean-rag-v2.3', schema_version=1)
            path = save(f'diagnostics/{name}.json', gate)
            gates.append(path)
            required.append({'gate_id': name, 'path': str(path.relative_to(root)),
                             'sha256': sha256(path.read_bytes()).hexdigest()})
        approval = save('approvals/implementation.json', {
            'protocol_id': 'korean-rag-v2.3', 'schema_version': 1,
            'design_approved': True, 'implementation_approved': True,
            'authorized_stages': ['implementation', 'calibration'],
            'user_statement': '구현 진행해',
            'recorded_at': '2026-10-05T13:30:02+09:00',
            'evidence_reference': 'conversation:synthetic-test',
            'advisor_approval': None, 'required_prerequisites': required})
        return tuple(gates), approval

    def test_rejects_changed_prompt_and_old_human_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gates, approval = self.fixture(root)
            result = self.p.verify_protocol_inputs(root, gates, approval)
            self.assertEqual(result['verified_gate_ids'], ['G1', 'G2', 'G3'])
            self.assertIsNone(result['approval']['advisor_approval'])
            (root / 'prompts/answer.txt').write_text('changed', encoding='utf-8')
            with self.assertRaises(ValueError):
                self.p.verify_protocol_inputs(root, gates, approval)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gates, approval = self.fixture(root, 'G4b')
            gate = json.loads(gates[-1].read_text())
            gate.update(gate_id='G4', protocol_id='korean-rag-v2.2')
            gates[-1].write_text(json.dumps(gate))
            record = json.loads(approval.read_text())
            record['required_prerequisites'][-1]['sha256'] = sha256(gates[-1].read_bytes()).hexdigest()
            approval.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                self.p.verify_protocol_inputs(root, gates, approval)

    def test_requires_actual_approval_and_exact_prerequisites(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gates, approval = self.fixture(root)
            with self.assertRaises(ValueError):
                self.p.verify_protocol_inputs(root, gates[:-1], approval)
            record = json.loads(approval.read_text())
            for field, bad in [('design_approved', 1), ('implementation_approved', False),
                               ('user_statement', ''), ('recorded_at', '2026-10-05'),
                               ('authorized_stages', []), ('evidence_reference', '')]:
                with self.subTest(field=field):
                    approval.write_text(json.dumps({**record, field: bad}))
                    with self.assertRaises(ValueError):
                        self.p.verify_protocol_inputs(root, gates, approval)

    def test_rejects_path_escape_symlink_and_evidence_mismatch(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as other:
            root = Path(directory)
            gates, approval = self.fixture(root)
            outside = Path(other) / 'approval.json'
            outside.write_bytes(approval.read_bytes())
            (root / 'link.json').symlink_to(outside)
            for path in [outside, root / 'link.json', root / '..' / root.name / 'approvals/implementation.json']:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    self.p.verify_protocol_inputs(root, gates, path)
            record = json.loads(approval.read_text())
            record['required_prerequisites'][0]['sha256'] = '0' * 64
            approval.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                self.p.verify_protocol_inputs(root, gates, approval)

    def test_config_id_is_canonical_and_tracks_all_inputs(self):
        baseline = {'protocol_id': 'korean-rag-v2.3', 'tau': .5, 'sample': 'a', 'code': 'b'}
        known = self.p.make_run_config_id(baseline)
        self.assertEqual(known, self.p.make_run_config_id(dict(reversed(list(baseline.items())))))
        for field, value in [('tau', .6), ('sample', 'x'), ('code', 'x')]:
            self.assertNotEqual(known, self.p.make_run_config_id({**baseline, field: value}))
        with self.assertRaises(ValueError):
            self.p.make_run_config_id({**baseline, 'tau': float('nan')})

    def test_original_label_and_calibration_reject_malformed_fields(self):
        label = self.c.OriginalLabel('train', False, ('서울',))
        row = self.c.CalibrationRow('q', 'doc', label, .5, prediction())
        self.assertEqual(row.original.references, ('서울',))
        for args in [('test', False, ('서울',)), ('train', 0, ('서울',)),
                     ('train', False, ()), ('train', False, ('!!!',))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.c.OriginalLabel(*args)
        for kw in [dict(score=float('nan')), dict(score=1.01), dict(query_id='other'),
                   dict(prediction=prediction(strategy='B')), dict(source_doc_id='')]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                replace(row, **kw)

    def test_evaluation_rejects_mixed_prediction_identity_and_bad_event(self):
        label = self.c.OriginalLabel('validation', False, ('서울',))
        query = Query('q', '가상 질문', 'doc')
        row = self.c.EvaluationRow(query, label, {'A': prediction()}, None)
        self.assertEqual(row.query.query_id, 'q')
        for preds in [{}, {'B': prediction()}, {'A': prediction('other')},
                      {'A': prediction(), 'B': replace(prediction(strategy='B'), run_config_id='other')}]:
            with self.subTest(preds=preds), self.assertRaises(ValueError):
                self.c.EvaluationRow(query, label, preds, None)
        event = self.c.ReviewEvent('e', 'item', 'first', 3.8, '2026-10-05T13:00:00+09:00')
        for kw in [dict(active_minutes=-1), dict(active_minutes=float('nan')),
                   dict(recorded_at='2026-10-05T13:00:00'), dict(kind='unknown'), dict(event_id='')]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                replace(event, **kw)
