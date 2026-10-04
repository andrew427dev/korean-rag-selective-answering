"""실제 전략 분기에 시험용 생성기를 주입하여 호출·기록·누출을 검사합니다."""

import unittest

from rag_thesis.contracts import Document, GenerationResult, Query, Retrieval, ScoredDocument
from rag_thesis import strategies


class ScriptedGenerator:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def __call__(self, messages, max_new_tokens, timeout_s):
        self.calls.append((messages, max_new_tokens, timeout_s))
        if not self.results:
            raise AssertionError('예정되지 않은 추가 모델 호출')
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def generated(raw, finish='eos', ms=12, error=None):
    return GenerationResult(raw, finish, 20, 3, ms, error)


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(hasattr(strategies, 'run_strategy'), '전략 호출 구현이 아직 없습니다')
        self.query = Query('secret-qid', '개관 연도는?', 'secret-source')
        self.retrieval = Retrieval('secret-qid', tuple(
            ScoredDocument(Document(f'secret-doc-{i}', f'지문 {i}'), 0.9 - 0.1 * i)
            for i in range(3)), 5)

    def run_case(self, strategy, outputs, tau=0.8):
        generator = ScriptedGenerator(outputs)
        prediction = strategies.run_strategy(self.query, self.retrieval, strategy, tau,
                                             generator, run_config_id='frozen-config')
        return prediction, generator.calls

    def test_a_generates_once_and_keeps_raw_output_timing_and_identity(self):
        prediction, calls = self.run_case('A', [generated(' 2019년\n')])
        self.assertEqual((prediction.status, prediction.answer_text, prediction.raw_output),
                         ('answer', '2019년', ' 2019년\n'))
        self.assertEqual((prediction.query_id, prediction.strategy, prediction.run_config_id),
                         ('secret-qid', 'A', 'frozen-config'))
        self.assertEqual((len(calls), calls[0][1:]), (1, (64, 300)))
        self.assertEqual(prediction.timing_ms['retrieval'], 5)
        self.assertEqual(prediction.timing_ms['answer'], 12)
        self.assertEqual(prediction.input_tokens['answer'], 20)
        self.assertEqual(prediction.output_tokens['answer'], 3)
        self.assertIsNone(prediction.error_type)

    def test_b_has_distinct_abstain_instruction_and_classifies_one_call(self):
        prediction, calls = self.run_case('B', [generated('ABSTAIN')])
        self.assertEqual((prediction.status, prediction.answer_text), ('abstain', ''))
        self.assertEqual(len(calls), 1)
        self.assertIn('정확히 ABSTAIN만 출력하세요.', calls[0][0][1]['content'])

    def test_c_below_threshold_makes_no_call(self):
        prediction, calls = self.run_case('C', [], tau=0.91)
        self.assertEqual((prediction.status, prediction.answer_text, calls), ('abstain', '', []))
        self.assertEqual(prediction.timing_ms['answer'], 0)
        self.assertEqual(prediction.input_tokens['answer'], 0)

    def test_c_at_threshold_calls_same_fresh_prompt_as_a(self):
        _, a_calls = self.run_case('A', [generated('정답')])
        prediction, c_calls = self.run_case('C', [generated('정답')], tau=0.9)
        self.assertEqual(prediction.status, 'answer')
        self.assertEqual(c_calls, a_calls)
        self.assertIsNot(c_calls[0][0], a_calls[0][0])

    def test_d_false_skips_answer_and_keeps_gate_result(self):
        prediction, calls = self.run_case('D', [generated('{"sufficient": false}', ms=7)])
        self.assertEqual((prediction.status, prediction.gate_result), ('abstain', False))
        self.assertEqual((len(calls), calls[0][1]), (1, 32))
        self.assertEqual(prediction.raw_gate_output, '{"sufficient": false}')
        self.assertEqual(prediction.timing_ms['judge'], 7)
        self.assertEqual(prediction.timing_ms['answer'], 0)

    def test_d_true_makes_separate_answer_call_without_gate_history(self):
        _, a_calls = self.run_case('A', [generated('정답')])
        prediction, calls = self.run_case('D', [generated('{"sufficient": true}'), generated('정답')])
        self.assertEqual((prediction.status, prediction.gate_result, len(calls)), ('answer', True, 2))
        self.assertEqual(calls[1], a_calls[0])
        self.assertNotIn('sufficient', str(calls[1][0]))

    def test_d_invalid_json_is_error_and_never_falls_through_to_answer(self):
        for raw in ['{"sufficient": 1}', '```json\n{"sufficient":true}\n```', 'ABSTAIN']:
            with self.subTest(raw=raw):
                prediction, calls = self.run_case('D', [generated(raw)])
                self.assertEqual((prediction.status, prediction.error_type, len(calls)),
                                 ('error', 'invalid_gate_json', 1))
                self.assertIsNone(prediction.gate_result)

    def test_d_failed_finish_does_not_parse_apparently_valid_json(self):
        prediction, calls = self.run_case('D', [generated('{"sufficient": true}', 'max_tokens')])
        self.assertEqual((prediction.status, prediction.error_type, len(calls)),
                         ('error', 'max_tokens', 1))

    def test_empty_output_timeout_and_runtime_failure_remain_errors(self):
        for strategy in ['A', 'D']:
            for result, reason in [(generated(' \n '), 'empty_output'),
                                   (generated('', 'timeout', error='timeout'), 'timeout'),
                                   (generated('', 'runtime_error', error='runtime_error'), 'runtime_error')]:
                with self.subTest(strategy=strategy, reason=reason):
                    prediction, calls = self.run_case(strategy, [result])
                    self.assertEqual((prediction.status, prediction.error_type, len(calls)),
                                     ('error', reason, 1))

    def test_model_messages_have_only_two_roles_no_internal_ids_or_scores(self):
        _, calls = self.run_case('A', [generated('정답')])
        messages = calls[0][0]
        self.assertEqual([m['role'] for m in messages], ['system', 'user'])
        self.assertIn('[질문]\n개관 연도는?', messages[1]['content'])
        self.assertIn('[문서 1]\n지문 0\n\n[문서 2]\n지문 1\n\n[문서 3]\n지문 2', messages[1]['content'])
        self.assertNotIn('secret', str(messages))
        self.assertNotIn('0.9', str(messages))

    def test_unknown_strategy_or_invalid_scores_fail_before_model_call(self):
        generator = ScriptedGenerator([])
        for strategy, tau in [('E', 0.8), ('C', float('nan'))]:
            with self.subTest(strategy=strategy), self.assertRaises(ValueError):
                strategies.run_strategy(self.query, self.retrieval, strategy, tau,
                                        generator, run_config_id='frozen-config')
        self.assertEqual(generator.calls, [])


if __name__ == '__main__':
    unittest.main()
