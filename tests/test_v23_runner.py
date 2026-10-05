import copy
import fcntl
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from rag_thesis.contracts import Document, GenerationResult, Query, Retrieval, ScoredDocument
from rag_thesis.journal import load_completed
from rag_thesis.pilot import execution_order


class ExperimentRunnerTests(unittest.TestCase):
    def setUp(self):
        self.subject = importlib.import_module('rag_thesis.experiment_runner')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name) / 'run'
        self.ids = ['a', 'b', 'c', 'd']
        self.warmups = ['w1', 'w2', 'w3', 'w4', 'w5']
        self.queries = {q: Query(q, '질문 ' + q, 'source-' + q) for q in self.ids}
        docs = tuple(ScoredDocument(Document(str(i), '지문 ' + str(i)), .9 - i * .1) for i in range(3))
        self.retrievals = {q: Retrieval(q, docs, 5.) for q in self.ids}
        self.config = {'phase': 'final', 'g3_warmup_query_ids': self.warmups,
                       'threshold_evidence_sha256': 'a' * 64, 'audit_manifest_sha256': 'b' * 64}
        self.calls = []

    def generate(self, messages, max_new_tokens, timeout_s):
        self.calls.append((messages, max_new_tokens, timeout_s))
        return GenerationResult('{"sufficient":true}' if max_new_tokens == 32 else '답', 'eos', 20, 5, 10.)

    def run_plan(self, phase='final', generator=None, plan=None):
        plan = plan or self.subject.build_experiment_plan(phase, self.ids, self.warmups, .5 if phase == 'final' else None)
        return self.subject.execute_experiment(plan, self.queries, self.retrievals,
                                              generator or self.generate, self.directory, self.config)

    def test_calibration_runs_only_fixed_train200_boundary_separate_from_pure_runner(self):
        self.config['phase'] = 'calibration'
        plan = self.subject.build_experiment_plan('calibration', self.ids, self.warmups, None)
        self.assertEqual(plan['tau'], -1.000001)
        self.assertIs(plan['tau_is_calibrated'], False)
        result = self.run_plan('calibration', plan=plan)
        self.assertEqual({p.strategy for p in result['predictions']}, {'A'})
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(result['expected_count'], 4)
        self.assertIs(result['complete'], True)

    def test_final_rotates_and_never_reuses_answers(self):
        result = self.run_plan()
        self.assertEqual([(p.query_id, p.strategy) for p in result['predictions']], execution_order(self.ids))
        self.assertEqual(len(self.calls), 20)  # A/B/C 각각 1회, D 판정+답변 2회.
        frozen = json.loads((self.directory / 'manifest.json').read_text())
        self.assertEqual(len(frozen['expected_keys']), 16)
        self.assertEqual(frozen['config']['threshold_evidence_sha256'], 'a' * 64)
        self.assertEqual(frozen['config']['audit_manifest_sha256'], 'b' * 64)

    def test_terminal_error_not_retried_and_unfinished_only_resumes(self):
        count = 0
        def interrupted(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError('중단')
            return GenerationResult('', 'eos', 20, 1, 10.)
        with self.assertRaisesRegex(RuntimeError, '중단'):
            self.run_plan(generator=interrupted)
        result = self.run_plan()
        self.assertEqual(result['predictions'][0].status, 'error')
        self.assertEqual(len(self.calls), 19)
        before = (self.directory / 'predictions.jsonl').read_bytes()
        self.run_plan(generator=lambda *a, **k: self.fail('완료 항목 재호출'))
        self.assertEqual((self.directory / 'predictions.jsonl').read_bytes(), before)
        self.assertEqual(len(list((self.directory / 'attempts').glob('*-started.json'))), 17)

    def test_changed_config_or_model_input_refused_before_calls(self):
        self.run_plan()
        self.calls.clear()
        self.config['extra'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'frozen_run_changed'):
            self.run_plan()
        del self.config['extra']
        self.queries['a'] = Query('a', '다른 질문', 'source-a')
        with self.assertRaisesRegex(ValueError, 'frozen_run_changed'):
            self.run_plan()
        self.assertEqual(self.calls, [])

    def test_concurrent_lock_refuses_before_manifest_or_model(self):
        self.directory.mkdir()
        with (self.directory / 'run.lock').open('a') as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.run_plan()
        self.assertFalse((self.directory / 'manifest.json').exists())
        self.assertEqual(self.calls, [])

    def test_incomplete_tail_and_unexpected_key_preserved(self):
        self.run_plan()
        path = self.directory / 'predictions.jsonl'
        original = path.read_bytes()
        path.write_bytes(original + b'{"incomplete":')
        with self.assertRaisesRegex(ValueError, 'incomplete_tail'):
            self.run_plan()
        self.assertEqual(path.read_bytes(), original + b'{"incomplete":')
        extra = json.loads(original.splitlines()[0])
        extra['query_id'] = 'not-in-plan'
        path.write_bytes(original + json.dumps(extra).encode() + b'\n')
        with self.assertRaisesRegex(ValueError, 'unexpected_completed'):
            self.run_plan()

    def test_second_timeout_stops_immediately_and_cannot_resume_same_run(self):
        def timeout(*a, **k):
            return GenerationResult('', 'timeout', None, None, 300000., 'timeout')
        with self.assertRaisesRegex(RuntimeError, 'repeated_timeouts'):
            self.run_plan(generator=timeout)
        manifest = json.loads((self.directory / 'manifest.json').read_text())
        done = load_completed(self.directory / 'predictions.jsonl', manifest['run_config_id'])
        self.assertEqual(len(done), 2)
        self.assertTrue(all(p.error_type == 'timeout' for p in done.values()))
        with self.assertRaisesRegex(RuntimeError, 'repeated_timeouts'):
            self.run_plan(generator=lambda *a, **k: self.fail('두 timeout 후 재시작'))

    def test_changed_warmup_or_task_order_or_missing_freeze_refused(self):
        plan = self.subject.build_experiment_plan('final', self.ids, self.warmups, .5)
        changed = copy.deepcopy(plan)
        changed['tasks'].reverse()
        with self.assertRaisesRegex(ValueError, 'execution_plan'):
            self.run_plan(plan=changed)
        changed = copy.deepcopy(plan)
        changed['warmup_query_ids'][0] = 'final-first-five'
        with self.assertRaisesRegex(ValueError, 'warmup'):
            self.run_plan(plan=changed)
        del self.config['audit_manifest_sha256']
        with self.assertRaisesRegex(ValueError, 'final_freeze_required'):
            self.run_plan()
        self.assertFalse(self.directory.exists())

    def test_invalid_phase_ids_or_threshold_rejected(self):
        for phase, ids, warmups, tau in [
            ('pilot', self.ids, self.warmups, None),
            ('final', ['a', 'a'], self.warmups, .5),
            ('final', self.ids, self.warmups[:4], .5),
            ('final', self.ids, self.warmups, float('nan')),
            ('calibration', self.ids, self.warmups, .5),
        ]:
            with self.assertRaises(ValueError):
                self.subject.build_experiment_plan(phase, ids, warmups, tau)


if __name__ == '__main__':
    unittest.main()
