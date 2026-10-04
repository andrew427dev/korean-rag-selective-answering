"""검증 대상: 엄격한 판정 JSON과 임계값의 등호/비유한 수 분기."""

import importlib
import math
import unittest


class StrategyPrimitiveTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.strategies')
        except ModuleNotFoundError:
            self.fail('rag_thesis.strategies 구현이 아직 없습니다')

    def test_true_and_false_are_real_boolean(self):
        self.assertIs(self.subject.parse_sufficiency(' {"sufficient": true} \n'), True)
        self.assertIs(self.subject.parse_sufficiency('{"sufficient": false}'), False)

    def test_rejects_non_boolean_sufficiency(self):
        for value in ['1', '0', '"true"', 'null', '[]', '{}', 'NaN']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.subject.parse_sufficiency('{"sufficient":' + value + '}')

    def test_rejects_duplicate_or_additional_keys(self):
        for raw in ['{"sufficient": true, "sufficient": false}',
                    '{"sufficient": true, "reason": "yes"}', '{}']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.subject.parse_sufficiency(raw)

    def test_rejects_non_object_or_extra_text(self):
        for raw in ['true', '[{"sufficient":true}]',
                    '```json\n{"sufficient": true}\n```',
                    '{"sufficient": true} 설명', '', '{"sufficient": true}{"sufficient": false}']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.subject.parse_sufficiency(raw)

    def test_threshold_equality_allows_generation(self):
        for score, want in [(0.49, True), (0.5, False), (0.51, False)]:
            with self.subTest(score=score):
                self.assertIs(self.subject.should_abstain(score, 0.5), want)

    def test_pilot_threshold_allows_minimum_cosine(self):
        self.assertIs(self.subject.should_abstain(-1.0, -1.000001), False)

    def test_nonfinite_scores_or_thresholds_are_rejected(self):
        for invalid in [math.nan, math.inf, -math.inf]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    self.subject.should_abstain(invalid, 0.5)
                with self.assertRaises(ValueError):
                    self.subject.should_abstain(0.5, invalid)


if __name__ == '__main__':
    unittest.main()
