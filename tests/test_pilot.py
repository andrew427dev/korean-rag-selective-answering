import importlib
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

from rag_thesis.contracts import Document, GenerationResult, Prediction, Query, Retrieval, ScoredDocument
from rag_thesis.journal import load_completed
from rag_thesis.artifacts import file_sha256, write_bundle


class PilotTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.pilot')
        except ModuleNotFoundError:
            self.fail('pilot 구현이 아직 없습니다')

    def test_train_only_balanced_eligible_pilot_has_fixed_warmups(self):
        queries = [{'query_id': f'{i:03}', 'question': f'질문 {i}', 'source_doc_id': f'doc{i}'}
                   for i in range(100)]
        labels = [{'query_id': f'{i:03}', 'split': 'train' if i < 80 else 'validation',
                   'is_impossible': bool(i % 2)} for i in range(100)]
        eligible = [{'query_id': f'{i:03}'} for i in range(10, 100)]
        plan = self.subject.plan_pilot(queries, labels, eligible)
        self.assertEqual(len(plan['query_ids']), 40)
        self.assertEqual(sum(int(q) % 2 for q in plan['query_ids']), 20)
        self.assertTrue(all(10 <= int(q) < 80 for q in plan['query_ids']))
        self.assertEqual(plan['warmup_query_ids'], sorted(plan['query_ids'])[:5])
        self.assertEqual(plan['tau'], -1.000001)
        self.assertEqual(plan, self.subject.plan_pilot(queries[::-1], labels[::-1], eligible[::-1]))

    def test_missing_stratum_or_duplicate_identity_fails_without_resampling(self):
        queries = [{'query_id': 'a', 'question': '질문', 'source_doc_id': 'doc'}]
        labels = [{'query_id': 'a', 'split': 'train', 'is_impossible': False}]
        with self.assertRaisesRegex(ValueError, 'insufficient_candidates'):
            self.subject.plan_pilot(queries, labels, [{'query_id': 'a'}])
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.subject.plan_pilot(queries * 2, labels, [{'query_id': 'a'}])

    def test_order_is_permuted_then_four_strategies_rotate_per_question(self):
        tasks = self.subject.execution_order(['a', 'd', 'b', 'c'])
        self.assertEqual(tasks, [('d', 'A'), ('d', 'B'), ('d', 'C'), ('d', 'D'),
                                 ('c', 'B'), ('c', 'C'), ('c', 'D'), ('c', 'A'),
                                 ('a', 'C'), ('a', 'D'), ('a', 'A'), ('a', 'B'),
                                 ('b', 'D'), ('b', 'A'), ('b', 'B'), ('b', 'C')])
        with self.assertRaises(ValueError):
            self.subject.execution_order(['a', 'a'])

    def predictions(self):
        result = []
        for strategy, answer_ms, judge_ms in [('A', 1000, 0), ('B', 2000, 0),
                                             ('C', 1000, 0), ('D', 0, 500)]:
            result.append(Prediction('q', strategy, 'config',
                          'abstain' if strategy == 'D' else 'answer',
                          '' if strategy == 'D' else '답', '', '', False if strategy == 'D' else None,
                          {'retrieval': 100, 'judge': judge_ms, 'gate': 0, 'answer': answer_ms},
                          {'judge': 1 if judge_ms else 0, 'answer': 1 if answer_ms else 0},
                          {'judge': 1 if judge_ms else 0, 'answer': 1 if answer_ms else 0},
                          {'judge': 'eos' if judge_ms else 'not_called',
                           'answer': 'eos' if answer_ms else 'not_called'}, None))
        return result

    def test_d_skipped_answer_uses_same_question_a_and_retrieval_counted_once(self):
        report = self.subject.pilot_cost_report(self.predictions())
        self.assertEqual(report['observed_compute_ms'], 4600)
        self.assertEqual(report['all_d_generate_estimate_ms'], 5600)
        self.assertEqual(report['projection_seconds']['1200'], 6720)
        self.assertEqual(report['projection_seconds']['600'], 3360)
        self.assertEqual(report['error_rate'], 0)
        self.assertFalse(report['cost_is_guaranteed_upper_bound'])

    def test_incomplete_or_different_config_costs_cannot_pass_pilot_gate(self):
        with self.assertRaises(ValueError):
            self.subject.pilot_cost_report(self.predictions()[:-1])
        with self.assertRaises(ValueError):
            self.subject.pilot_cost_report(self.predictions() * 2)

    def test_pilot_cli_refuses_local_inference_and_creates_no_run(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/run_pilot.py'
        if not script.exists():
            self.fail('run_pilot.py 구현이 아직 없습니다')
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, str(script), '--root', tmp,
                                  '--run-dir', str(Path(tmp) / 'run')], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn('학교 GPU Job', run.stderr)
            self.assertFalse((Path(tmp) / 'run').exists())


class PilotExecutionTests(unittest.TestCase):
    def setUp(self):
        self.subject = importlib.import_module('rag_thesis.pilot')
        if not hasattr(self.subject, 'execute_pilot'):
            self.fail('execute_pilot 구현이 아직 없습니다')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name) / 'run'
        self.queries = {'q': Query('q', '질문', 'source')}
        docs = tuple(ScoredDocument(Document(str(i), '지문 '+str(i)), 1-i*.1) for i in range(3))
        self.retrievals = {'q': Retrieval('q', docs, 100)}
        self.plan = {'query_ids': ['q'], 'tau': -1.000001,
                     'tasks': [{'query_id': 'q', 'strategy': s} for s in 'ABCD']}
        self.config = {'phase': 'pilot', 'prompt_sha256': {'system': 'frozen'}}

    def generator(self, messages, max_new_tokens, timeout_s):
        return GenerationResult('{"sufficient":true}' if max_new_tokens == 32 else '답',
                                'eos', 20, 5, 1000)

    def run_pilot(self, generator=None):
        return self.subject.execute_pilot(self.plan, self.queries, self.retrievals,
                                          generator or self.generator, self.directory, self.config)

    def test_complete_plan_records_real_strategy_calls_and_resume_skips_all(self):
        calls = []
        def generate(messages, max_new_tokens, timeout_s):
            calls.append(max_new_tokens)
            return self.generator(messages, max_new_tokens, timeout_s)
        result = self.run_pilot(generate)
        self.assertEqual(calls, [64, 64, 64, 32, 64])
        self.assertEqual(len(result['predictions']), 4)
        self.assertEqual(len(list((self.directory / 'attempts').glob('*-started.json'))), 4)
        before = (self.directory / 'predictions.jsonl').read_bytes()
        def forbidden(*a, **k):
            self.fail('종결 기록은 다시 호출하면 안 됩니다')
        self.run_pilot(forbidden)
        self.assertEqual((self.directory / 'predictions.jsonl').read_bytes(), before)

    def test_error_terminal_record_is_not_replaced_on_resume(self):
        result = self.run_pilot(lambda *a, **k: GenerationResult('', 'eos', 20, 1, 1000))
        self.assertTrue(all(p.status == 'error' for p in result['predictions']))
        before = (self.directory / 'predictions.jsonl').read_bytes()
        self.run_pilot()
        self.assertEqual((self.directory / 'predictions.jsonl').read_bytes(), before)

    def test_changed_frozen_config_is_rejected_before_any_model_call(self):
        self.run_pilot()
        self.config['prompt_sha256']['system'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'frozen_run_changed'):
            self.run_pilot()

    def test_interrupted_attempt_is_preserved_and_only_missing_tasks_resume(self):
        calls = 0
        def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError('중단')
            return self.generator(*args, **kwargs)
        with self.assertRaisesRegex(RuntimeError, '중단'):
            self.run_pilot(interrupted)
        frozen = json.loads((self.directory / 'manifest.json').read_text())
        self.assertEqual(len(load_completed(self.directory / 'predictions.jsonl', frozen['run_config_id'])), 1)
        self.run_pilot()
        self.assertEqual(len(list((self.directory / 'attempts').glob('*-started.json'))), 5)
        self.assertEqual(len(list((self.directory / 'attempts').glob('*-completed.json'))), 4)

    def test_plan_with_missing_or_duplicate_strategy_is_rejected(self):
        self.plan['tasks'][-1]['strategy'] = 'A'
        with self.assertRaisesRegex(ValueError, 'execution_plan'):
            self.run_pilot()

    def test_two_timeouts_stop_the_pilot_and_preserve_both_errors(self):
        def timeout(*a, **k):
            return GenerationResult('', 'timeout', None, None, 300000, 'timeout')
        with self.assertRaisesRegex(RuntimeError, 'repeated_timeouts'):
            self.run_pilot(timeout)
        frozen = json.loads((self.directory / 'manifest.json').read_text())
        completed = load_completed(self.directory / 'predictions.jsonl', frozen['run_config_id'])
        self.assertEqual(len(completed), 2)
        self.assertTrue(all(p.error_type == 'timeout' for p in completed.values()))


class PilotRetrievalGateTests(unittest.TestCase):
    def setUp(self):
        self.subject = importlib.import_module('rag_thesis.pilot')
        if not hasattr(self.subject, 'load_gated_retrieval'):
            self.fail('versioned retrieval gate loader is missing')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.retrieval = self.root / 'retrieval-v2'
        (self.root / 'prompts').mkdir()
        (self.root / 'prompts/answer.txt').write_text('짧은 정답')
        self.rows = {'eligible_ids': [{'query_id': 'q'}]}
        self.meta = {'prompt_sha256': {'answer.txt': file_sha256(self.root / 'prompts/answer.txt')},
                     'code_sha256': {}}
        write_bundle(self.retrieval, self.rows, self.meta)
        self.gate = self.root / 'G2-v2.json'
        self.gate_data = {'gate_id': 'G2', 'status': 'passed',
                          'evidence_sha256': {'retrieval-v2/manifest.json':
                                              file_sha256(self.retrieval / 'manifest.json')}}
        self.gate.write_text(json.dumps(self.gate_data))

    def load(self):
        return self.subject.load_gated_retrieval(self.root, self.retrieval, self.gate)

    def test_versioned_gate_loads_only_its_verified_bundle(self):
        self.assertEqual(self.load(), (self.rows, self.meta))

    def test_passed_gate_for_another_bundle_cannot_authorize_new_prompts(self):
        self.gate_data['evidence_sha256'] = {}
        self.gate.write_text(json.dumps(self.gate_data))
        with self.assertRaisesRegex(ValueError, 'retrieval_not_in_gate'):
            self.load()

    def test_changed_prompt_refuses_pilot_until_all_candidate_lengths_rechecked(self):
        (self.root / 'prompts/answer.txt').write_text('변경된 문안')
        with self.assertRaisesRegex(ValueError, 'length_recheck'):
            self.load()

    def test_failed_gate_or_changed_evidence_cannot_be_loaded(self):
        self.gate_data['status'] = 'failed'
        self.gate.write_text(json.dumps(self.gate_data))
        with self.assertRaisesRegex(ValueError, 'prerequisite'):
            self.load()
        self.gate_data['status'] = 'passed'
        self.gate_data['evidence_sha256']['retrieval-v2/manifest.json'] = '0' * 64
        self.gate.write_text(json.dumps(self.gate_data))
        with self.assertRaisesRegex(ValueError, 'evidence_changed'):
            self.load()


if __name__ == '__main__':
    unittest.main()
