"""실제 문항·판정 없이 최종 표집과 사람 입력 보존 경계를 검증한다."""
from collections import Counter
from dataclasses import asdict, replace
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rag_thesis.contracts import Annotation, Document, EvidenceSpan, Query, Retrieval, ScoredDocument
from rag_thesis.evaluation_contracts import ReviewEvent
from rag_thesis.artifacts import file_sha256, write_bundle
import test_v23_protocol as protocol_fixture


def synthetic_inputs():
    queries, labels = [], []
    for impossible in (False, True):
        for n in range(650):
            qid = f'synthetic-{int(impossible)}-{n:04d}'
            queries.append(dict(query_id=qid, question='가상 도시 이름은?', source_doc_id='source-' + qid))
            labels.append(dict(query_id=qid, split='validation', is_impossible=impossible,
                               references=[] if impossible else ['서울']))
    return queries, labels, [dict(query_id=q['query_id']) for q in queries]


def annotation(identity, label='insufficient', stamp='2026-10-05T13:00:00+09:00'):
    sufficient = label == 'sufficient'
    return Annotation(identity, label, ('document_1',) if sufficient else (),
                      (EvidenceSpan('document_1', '서울'),) if sufficient else (),
                      ('서울',) if sufficient else (), '가상 사유', stamp, 'synthetic-v1')


def bind_G2_bundles(root, gates, approval, prepared='prepared', retrieved='retrieved'):
    gate = json.loads(gates[1].read_text())
    for folder in (prepared, retrieved):
        relative = folder + '/manifest.json'
        gate['evidence_paths'].append(relative)
        gate['evidence_sha256'][relative] = file_sha256(root / relative)
    gates[1].write_text(json.dumps(gate))
    record = json.loads(approval.read_text())
    record['required_prerequisites'][1]['sha256'] = file_sha256(gates[1])
    approval.write_text(json.dumps(record))


class AuditTests(unittest.TestCase):
    def setUp(self):
        try:
            self.s = importlib.import_module('rag_thesis.final_sampling')
            self.a = importlib.import_module('rag_thesis.audit_workflow')
        except ModuleNotFoundError as error:
            self.fail(f'최종 감사 구현 부재: {error.name}')
        self.inputs = synthetic_inputs()

    def fixture(self):
        plan = self.s.plan_final(*self.inputs)
        first = [annotation(aid) for aid in plan['first_id_by_query'].values()]
        repeat = [annotation(aid, stamp='2026-10-07T13:00:00+09:00') for aid in plan['repeat_id_by_query'].values()]
        plan['document_texts'] = {x.annotation_id: {'document_1': '서울', 'document_2': '가상 문서2', 'document_3': '가상 문서3'} for x in first + repeat}
        plan['human_attestation'] = {'model_outputs_unseen': True, 'confirmed_by': 'human',
                                     'recorded_at': '2026-10-07T14:00:00+09:00', 'reference': 'synthetic-confirmation'}
        plan['review_events'] = [asdict(ReviewEvent('time-' + x.annotation_id, x.annotation_id,
                                'first' if x.annotation_id.startswith('F-') else 'repeat', 3.8,
                                x.annotated_at)) for x in first + repeat]
        return plan, first, repeat

    def test_nested_balanced_sample_is_order_invariant(self):
        plan = self.s.plan_final(*self.inputs)
        reverse = self.s.plan_final(*(list(reversed(x)) for x in self.inputs))
        self.assertEqual(plan, reverse)
        labels = {x['query_id']: x['is_impossible'] for x in self.inputs[1]}
        for key, size in [('query_ids', 1200), ('audit_query_ids', 100), ('repeat_query_ids', 10)]:
            self.assertEqual(len(plan[key]), size)
            self.assertEqual(len(set(plan[key])), size)
            self.assertEqual(Counter(labels[q] for q in plan[key]), {False: size//2, True: size//2})
        self.assertLessEqual(set(plan['repeat_query_ids']), set(plan['audit_query_ids']))
        self.assertLessEqual(set(plan['audit_query_ids']), set(plan['query_ids']))
        self.assertEqual(plan['sampling_seeds'], {'final': 42, 'audit': 43, 'repeat': 44})

    def test_shortage_duplicate_and_nonboolean_type_are_rejected(self):
        q, labels, eligible = self.inputs
        for args in [(q, labels, eligible[:600]), (q + [q[0]], labels, eligible),
                     (q, labels + [labels[0]], eligible), (q, labels, eligible + [eligible[0]]),
                     (q, [{**labels[0], 'is_impossible': 0}] + labels[1:], eligible)]:
            with self.subTest(), self.assertRaises(ValueError):
                self.s.plan_final(*args)

    def test_export_hides_labels_scores_sources_strategy_and_repeat_identity(self):
        plan = self.s.plan_final(*self.inputs)
        plan['first_annotations'] = [asdict(annotation(aid, stamp='2000-01-01T00:00:00+00:00')) for aid in plan['first_id_by_query'].values()]
        queries = {x['query_id']: Query(**x) for x in self.inputs[0]}
        retrievals = {q: Retrieval(q, tuple(ScoredDocument(Document(f'hidden-doc-{i}', f'가상 지문 {i}'), .9-i/10) for i in range(3)), 123.) for q in plan['audit_query_ids']}
        with tempfile.TemporaryDirectory() as directory:
            displays = []
            for phase, size in [('first', 100), ('repeat', 10)]:
                dest = Path(directory) / phase
                report = self.a.export_audit(plan, queries, retrievals, dest, phase)
                self.assertFalse(report['AI_evidence_labels_created'])
                items = [json.loads(line) for line in (dest / 'review/items.jsonl').read_text().splitlines()]
                self.assertEqual(len(items), size)
                for item in items:
                    self.assertEqual(set(item), {'annotation_id', 'question', 'documents'})
                    self.assertRegex(item['annotation_id'], r'^V-\d{6}$')
                    self.assertEqual(set(item['documents'][0]), {'document_id', 'text'})
                visible = (dest / 'review/검수표.md').read_text()
                for leak in ['synthetic-', 'hidden-doc-', 'F-0001', 'R-0001', '반복', 'is_impossible', 'score', '이전 판정']:
                    self.assertNotIn(leak, visible)
                displays += [x['annotation_id'] for x in items]
                with self.assertRaises(FileExistsError):
                    self.a.export_audit(plan, queries, retrievals, dest, phase)
            self.assertEqual(len(set(displays)), 110)

    def test_repeat_is_not_released_before_48h(self):
        plan = self.s.plan_final(*self.inputs)
        plan['first_annotations'] = [asdict(annotation(aid, stamp='2099-01-01T00:00:00+00:00')) for aid in plan['first_id_by_query'].values()]
        queries = {x['query_id']: Query(**x) for x in self.inputs[0]}
        retrievals = {q: Retrieval(q, tuple(ScoredDocument(Document(f'd{i}', '가상 지문'), .9-i/10) for i in range(3)), 0.) for q in plan['repeat_query_ids']}
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / 'release'
            with self.assertRaisesRegex(ValueError, '48'):
                self.a.export_audit(plan, queries, retrievals, dest, 'repeat')
            self.assertFalse(dest.exists())

    def test_freeze_rejects_mutated_plan(self):
        plan, first, repeats = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / 'frozen'
            changed = {**plan, 'query_ids': [plan['query_ids'][0]] * 1200}
            with self.assertRaises(ValueError):
                self.a.freeze_audit(first, repeats, [], changed, dest)

    def test_freeze_requires_all_review_time_events(self):
        plan, first, repeats = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / 'frozen'
            no_times = {**plan, 'review_events': []}
            with self.assertRaises(ValueError):
                self.a.freeze_audit(first, repeats, [], no_times, dest)

    def test_repeat_exactly_48_hours_and_early_rejection(self):
        first = {'F-0001': annotation('F-0001')}
        repeat = {'R-0001': annotation('R-0001', stamp='2026-10-07T13:00:00+09:00')}
        report = self.a.validate_repeats(first, repeat, {'R-0001': 'F-0001'})
        self.assertEqual(report['agreement_count'], 1)
        self.assertEqual(report['repeat_count'], 1)
        repeat['R-0001'] = replace(repeat['R-0001'], annotated_at='2026-10-07T12:59:00+09:00')
        with self.assertRaises(ValueError):
            self.a.validate_repeats(first, repeat, {'R-0001': 'F-0001'})
        for mapping in [{}, {'R-0001': 'F-9999'}]:
            with self.assertRaises(ValueError):
                self.a.validate_repeats(first, repeat, mapping)

    def test_quality_warnings_are_not_fake_approval_or_relabeling(self):
        for counts, warning in [({'uncertain': 21, 'sufficient': 39, 'insufficient': 40}, 'uncertain_over_20_percent'),
                                ({'uncertain': 20, 'sufficient': 19, 'insufficient': 61}, 'too_few_sufficient')]:
            result = self.a.audit_quality(counts)
            self.assertTrue(result['valid_structure'])
            self.assertIn(warning, result['warnings'])
            self.assertEqual(result['counts'], counts)
        for counts in [{}, {'uncertain': 0, 'sufficient': 0, 'insufficient': 0}]:
            with self.assertRaises(ValueError):
                self.a.audit_quality(counts)

    def test_review_budget_boundaries_and_duplicate_events(self):
        event = ReviewEvent('e', 'summary', 'results', 599, '2026-10-05T13:00:00+09:00')
        self.assertEqual(self.a.review_budget([event], 0)['status'], 'within_budget')
        self.assertEqual(self.a.review_budget([replace(event, active_minutes=600)], 0)['status'], 'review_required')
        self.assertEqual(self.a.review_budget([replace(event, active_minutes=720)], 0)['status'], 'stop')
        self.assertEqual(self.a.review_budget([event], 122)['status'], 'renegotiate_before_next_batch')
        self.assertEqual(self.a.review_budget([event], 121)['status'], 'within_budget')
        with self.assertRaises(ValueError):
            self.a.review_budget([event, event], 0)
        with self.assertRaises(ValueError):
            self.a.review_budget([event], float('nan'))

    def test_freeze_requires_complete_unseen_human_input_and_preserves_originals(self):
        plan, first, repeats = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / 'frozen'
            for bad_first in [first[:-1], first + [first[0]]]:
                with self.assertRaises(ValueError):
                    self.a.freeze_audit(bad_first, repeats, [], plan, dest)
                self.assertFalse(dest.exists())
            bad_plan = {**plan, 'human_attestation': {**plan['human_attestation'], 'model_outputs_unseen': False}}
            with self.assertRaises(ValueError):
                self.a.freeze_audit(first, repeats, [], bad_plan, dest)
            report = self.a.freeze_audit(first, repeats, [], plan, dest)
            self.assertEqual(report['first_count'], 100)
            self.assertEqual(report['repeat_count'], 10)
            self.assertIn('too_few_sufficient', report['quality']['warnings'])
            saved = json.loads((dest / 'first-original.json').read_text())
            self.assertEqual(saved[0]['evidence_label'], 'insufficient')
            with self.assertRaises(FileExistsError):
                self.a.freeze_audit(first, repeats, [], plan, dest)

    def test_disagreement_requires_explicit_human_resolution_no_automatic_u(self):
        plan, first, repeats = self.fixture()
        repeats[0] = replace(repeats[0], evidence_label='uncertain')
        fid = plan['repeat_mapping'][repeats[0].annotation_id]
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / 'frozen'
            with self.assertRaises(ValueError):
                self.a.freeze_audit(first, repeats, [], plan, dest)
            resolved = annotation(fid, 'uncertain', '2026-10-07T14:00:00+09:00')
            resolutions = [{'annotation_id': fid, 'reason': '사람이 두 판정을 검토하여 유보 유지',
                            'confirmed_by': 'human', 'final_annotation': asdict(resolved)}]
            report = self.a.freeze_audit(first, repeats, resolutions, plan, dest)
            self.assertEqual(report['repeat_agreement']['agreement_count'], 9)
            frozen = json.loads((dest / 'final-labels.json').read_text())
            self.assertEqual(next(x for x in frozen if x['annotation_id'] == fid)['evidence_label'], 'uncertain')
            self.assertEqual(next(x for x in first if x.annotation_id == fid).evidence_label, 'insufficient')

    def test_cli_all_commands_refuse_non_school_host_before_read_or_write(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/final_audit.py'
        self.assertTrue(script.is_file(), '검수 CLI 구현 부재')
        with tempfile.TemporaryDirectory() as directory:
            for command in ['plan', 'export', 'import', 'freeze', 'budget']:
                result = subprocess.run([sys.executable, str(script), command, '--root', directory,
                                         '--request', str(Path(directory) / 'absent.json')],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('학교 GPU Job', result.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_cli_dispatch_plan_export_import_budget_and_freeze_with_synthetic_files(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/final_audit.py'
        self.assertTrue(script.is_file(), '검수 CLI 구현 부재')
        spec = importlib.util.spec_from_file_location('final_audit_cli', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gates, approval = protocol_fixture.ProtocolTests().fixture(root, 'G4b')
            record = json.loads(approval.read_text())
            record['authorized_stages'].append('final_sampling')
            approval.write_text(json.dumps(record))
            q, labels, eligible = self.inputs
            corpus = [dict(doc_id=f'd{i}', text=f'가상 지문 서울 {i}') for i in range(3)]
            write_bundle(root / 'prepared', {'queries': q, 'labels': labels, 'corpus': corpus}, {})
            write_bundle(root / 'retrieved', {'eligible_ids': eligible, 'retrievals': [dict(query_id=x['query_id'], document_ids=['d0', 'd1', 'd2'], scores=[.9, .8, .7]) for x in q]}, {})
            bind_G2_bundles(root, gates, approval)
            common = {'approval': str(approval.relative_to(root))}
            request = {**common, 'prepared': 'prepared', 'retrieved': 'retrieved', 'output': 'plan.json'}
            module.run_request(root, 'plan', request)
            plan = json.loads((root / 'plan.json').read_text())
            self.assertEqual(len(plan['query_ids']), 1200)
            module.run_request(root, 'export', {**common, 'plan': 'plan.json', 'prepared': 'prepared', 'retrieved': 'retrieved', 'phase': 'first', 'output': 'package'})
            items = [json.loads(x) for x in (root / 'package/review/items.jsonl').read_text().splitlines()]
            human = [dict(annotation=asdict(annotation(x['annotation_id'], stamp='2000-01-01T00:00:00+00:00')), active_minutes=3.8) for x in items]
            (root / 'human.json').write_text(json.dumps(human))
            module.run_request(root, 'import', {**common, 'package': 'package', 'input': 'human.json', 'output': 'received'})
            received = json.loads((root / 'received/annotations.json').read_text())
            self.assertEqual(len(received), 100)
            self.assertTrue(all(x['annotation_id'].startswith('F-') for x in received))
            self.assertEqual((root / 'received/raw-input.json').read_bytes(), (root / 'human.json').read_bytes())
            module.run_request(root, 'budget', {**common, 'events': ['received/events.json'], 'projected_minutes': 100, 'output': 'budget.json'})
            budget = json.loads((root / 'budget.json').read_text())
            self.assertAlmostEqual(budget['active_minutes'], 380)
            self.assertEqual(budget['status'], 'within_budget')
            # 합성 판정/시각으로 freeze 진입점만 검사; 실제 사람 결과가 아니다.
            plan, first, repeats = self.fixture()
            for name, value in [('freeze-plan.json', plan), ('first.json', [asdict(x) for x in first]), ('repeat.json', [asdict(x) for x in repeats]), ('resolutions.json', [])]:
                (root / name).write_text(json.dumps(value))
            module.run_request(root, 'freeze', {**common, 'plan': 'freeze-plan.json', 'first': 'first.json', 'repeat': 'repeat.json', 'resolutions': 'resolutions.json', 'output': 'frozen'})
            self.assertEqual(json.loads((root / 'frozen/manifest.json').read_text())['first_count'], 100)

    def test_cli_rejects_unapproved_G2_inputs_before_plan_or_export(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/final_audit.py'
        spec = importlib.util.spec_from_file_location('audit_binding_test', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gates, approval = protocol_fixture.ProtocolTests().fixture(root, 'G4b')
            record = json.loads(approval.read_text())
            record['authorized_stages'].append('final_sampling')
            approval.write_text(json.dumps(record))
            q, labels, eligible = self.inputs
            for prefix in ('', 'old-'):
                corpus = [dict(doc_id=f'd{i}', text=prefix + '지문 서울') for i in range(3)]
                write_bundle(root / (prefix + 'prepared'), {'queries': q, 'labels': labels, 'corpus': corpus}, {})
                write_bundle(root / (prefix + 'retrieved'), {'eligible_ids': eligible, 'retrievals': [
                    dict(query_id=x['query_id'], document_ids=['d0', 'd1', 'd2'], scores=[.9, .8, .7]) for x in q]}, {'version': prefix})
            bind_G2_bundles(root, gates, approval)
            plan = self.s.plan_final(q, labels, eligible)
            plan['input_sha256'] = {name: file_sha256(root / ('old-' + name) / 'manifest.json') for name in ('prepared', 'retrieved')}
            (root / 'old-plan.json').write_text(json.dumps(plan))
            for command in ('plan', 'export'):
                with self.subTest(command=command):
                    request = {'approval': str(approval.relative_to(root)), 'prepared': 'old-prepared',
                               'retrieved': 'old-retrieved', 'plan': 'old-plan.json', 'phase': 'first',
                               'output': 'rejected-' + command}
                    with self.assertRaisesRegex(ValueError, 'not_in_approved_G2'):
                        module.run_request(root, command, request)
                    self.assertFalse((root / request['output']).exists())

    def test_reimport_reason_revision_preserves_time_once_and_extra_work_separately(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/final_audit.py'
        spec = importlib.util.spec_from_file_location('audit_reimport_test', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        plan = self.s.plan_final(*self.inputs)
        queries = {x['query_id']: Query(**x) for x in self.inputs[0]}
        retrievals = {q: Retrieval(q, tuple(ScoredDocument(Document(str(i), '지문 서울'), .9-i/10) for i in range(3)), 0.) for q in plan['audit_query_ids']}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, approval = protocol_fixture.ProtocolTests().fixture(root, 'G4b')
            record = json.loads(approval.read_text())
            record['authorized_stages'].append('final_sampling')
            approval.write_text(json.dumps(record))
            common = {'approval': str(approval.relative_to(root))}
            self.a.export_audit(plan, queries, retrievals, root / 'package', 'first')
            items = [json.loads(x) for x in (root / 'package/review/items.jsonl').read_text().splitlines()][:2]
            raw = [{'annotation': asdict(annotation(x['annotation_id'])), 'active_minutes': 3.8} for x in items]
            (root / 'human-v1.json').write_text(json.dumps(raw))
            module.run_request(root, 'import', {**common, 'package': 'package', 'input': 'human-v1.json', 'output': 'v1'})
            raw[0]['annotation']['reason'] = '최초 검수의 사유 문구 정정'
            (root / 'human-v2.json').write_text(json.dumps(raw))
            module.run_request(root, 'import', {**common, 'package': 'package', 'input': 'human-v2.json', 'output': 'v2'})
            budget = module.run_request(root, 'budget', {**common, 'events': ['v1/events.json', 'v2/events.json'],
                                                        'projected_minutes': 0, 'output': 'budget.json'})
            self.assertAlmostEqual(budget['active_minutes'], 7.6)
            before = json.loads((root / 'v1/events.json').read_text())
            after = json.loads((root / 'v2/events.json').read_text())
            self.assertEqual(before, after)
            self.assertNotEqual((root / 'v1/raw-input.json').read_bytes(), (root / 'v2/raw-input.json').read_bytes())
            for item in raw:
                item['time_event'] = {'active_minutes': item.pop('active_minutes'),
                                      'recorded_at': item['annotation']['annotated_at']}
            raw[0]['annotation']['annotated_at'] = '2026-10-05T14:00:00+09:00'
            (root / 'human-v3.json').write_text(json.dumps(raw))
            module.run_request(root, 'import', {**common, 'package': 'package', 'input': 'human-v3.json', 'output': 'v3'})
            self.assertEqual(json.loads((root / 'v3/events.json').read_text()), before)
            extra = ReviewEvent('correction-session-1', before[0]['annotation_id'], 'resolution', 1., '2026-10-05T14:00:00+09:00')
            (root / 'extra-time.json').write_text(json.dumps([asdict(extra)]))
            updated = module.run_request(root, 'budget', {**common, 'events': ['v1/events.json', 'v2/events.json', 'extra-time.json'],
                                                          'projected_minutes': 0, 'output': 'updated-budget.json'})
            self.assertAlmostEqual(updated['active_minutes'], 8.6)
            after[0]['active_minutes'] = 4.8
            (root / 'conflicting-time.json').write_text(json.dumps(after))
            with self.assertRaisesRegex(ValueError, 'conflicting_review_event'):
                module.run_request(root, 'budget', {**common, 'events': ['v1/events.json', 'conflicting-time.json'],
                                                    'projected_minutes': 0, 'output': 'bad-budget.json'})
            self.assertFalse((root / 'bad-budget.json').exists())

    def test_unseen_attestation_must_follow_final_resolution(self):
        plan, first, repeats = self.fixture()
        repeats[0] = replace(repeats[0], evidence_label='uncertain')
        fid = plan['repeat_mapping'][repeats[0].annotation_id]
        correction = annotation(fid, stamp='2026-10-08T14:00:00+09:00')
        resolutions = [{'annotation_id': fid, 'reason': '사람이 다시 확인한 최종 판정',
                        'confirmed_by': 'human', 'final_annotation': asdict(correction)}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'frozen'
            with self.assertRaisesRegex(ValueError, 'attestation_before_final_resolution'):
                self.a.freeze_audit(first, repeats, resolutions, plan, path)
            self.assertFalse(path.exists())
            plan['human_attestation']['recorded_at'] = '2026-10-08T14:00:00+09:00'
            result = self.a.freeze_audit(first, repeats, resolutions, plan, path)
            self.assertEqual(result['first_count'], 100)
