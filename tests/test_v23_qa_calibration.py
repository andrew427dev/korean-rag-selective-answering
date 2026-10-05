"""합성 원래 정답과 A 출력만으로 τ 선택을 검증한다."""
from dataclasses import replace
import importlib
import math
import unittest
import numpy as np

from rag_thesis.evaluation_contracts import CalibrationRow, OriginalLabel
from test_v23_protocol import prediction


def row(query_id, score, impossible, status='answer', answer='서울'):
    return CalibrationRow(query_id, 'doc-' + query_id,
                          OriginalLabel('train', impossible, () if impossible else ('서울',)),
                          score, prediction(query_id, status=status, answer=answer))


class QACalibrationTests(unittest.TestCase):
    def setUp(self):
        try:
            self.s = importlib.import_module('rag_thesis.qa_calibration')
        except ModuleNotFoundError as error:
            self.fail(f'자동 보정 구현 부재: {error.name}')
        self.rows = [row('i', .1, True), row('p', .9, False)]

    def test_known_separation(self):
        result = self.s.select_qa_threshold(self.rows)
        self.assertEqual(result['tau'], .5)
        self.assertEqual(result['mean_char_f1'], 1.)
        self.assertEqual(result['mean_em'], 1.)
        self.assertEqual(result['coverage'], .5)
        self.assertEqual(result['sample_count'], 2)
        self.assertEqual(result['selection_rule'], 'max_original_char_f1_then_em_then_min_tau')
        self.assertEqual([x['mean_char_f1'] for x in result['candidates']], [.5, 1., .5])
        self.assertEqual(result['all_abstain_baseline']['mean_char_f1'], .5)

    def test_equal_scores_tie_chooses_all_pass_boundary(self):
        result = self.s.select_qa_threshold([replace(x, score=.5) for x in self.rows])
        self.assertEqual(result['tau'], math.nextafter(.5, -math.inf))
        self.assertEqual(result['gate_pass_rate'], 1.)
        self.assertEqual(result['mean_char_f1'], .5)

    def test_tie_tolerance_uses_global_max_not_pairwise_chaining(self):
        candidates = [dict(tau=.1, mean_char_f1=.8, mean_em=.5),
                      dict(tau=.2, mean_char_f1=.8-5e-13, mean_em=.6),
                      dict(tau=.3, mean_char_f1=.8-2e-12, mean_em=1.)]
        self.assertEqual(self.s.choose_candidate(candidates)['tau'], .2)
        self.assertEqual(self.s.choose_candidate(list(reversed(candidates)))['tau'], .2)
        same = [dict(tau=.8, mean_char_f1=.5, mean_em=.5),
                dict(tau=.2, mean_char_f1=.5, mean_em=.5)]
        self.assertEqual(self.s.choose_candidate(same)['tau'], .2)

    def test_equal_score_generates_and_errors_are_not_normal_abstention(self):
        rows = [row('i', .1, True, 'error', ''), row('p', .9, False)]
        equal = self.s.score_threshold(rows, .1)
        self.assertEqual(equal['mean_char_f1'], .5)
        self.assertEqual(equal['gate_pass_rate'], 1.)
        self.assertEqual(equal['error_rate'], .5)
        below = self.s.score_threshold(rows, math.nextafter(.1, math.inf))
        self.assertEqual(below['mean_char_f1'], 1.)
        self.assertEqual(below['error_rate'], 0.)

    def test_spontaneous_abstention_and_punctuation_answer_preserve_status(self):
        rows = [row('i', .1, True, answer='!!!'), row('p', .9, False, 'abstain', '')]
        passed = self.s.score_threshold(rows, -1)
        self.assertEqual(passed['mean_em'], 0.)
        self.assertEqual(passed['coverage'], .5)
        all_abstain = self.s.score_threshold(rows, 2)
        self.assertEqual(all_abstain['mean_em'], .5)
        self.assertEqual(all_abstain['coverage'], 0.)

    def test_candidates_promote_stored_float32_and_exclude_zero_weight(self):
        low, high = np.float32(.1), np.float32(.9)
        candidates = self.s.threshold_candidates([high, low, low])
        self.assertEqual(candidates, [math.nextafter(float(low), -math.inf),
                                     (float(low) + float(high)) / 2,
                                     math.nextafter(float(high), math.inf)])
        result = self.s.select_qa_threshold(self.rows + [row('out', .7, False)], [1, 1, 0])
        self.assertEqual(len(result['candidates']), 3)
        self.assertEqual(result['tau'], .5)
        self.assertEqual(result['sample_count'], 2)

    def test_weighted_score_and_all_abstain_baseline(self):
        result = self.s.score_threshold(self.rows, 2, [3, 1])
        self.assertEqual(result['mean_char_f1'], .75)
        self.assertEqual(result['weight_sum'], 4)
        self.assertEqual(result['gate_pass_rate'], 0.)

    def test_rejects_nonfinite_invalid_weights_and_missing_original_type(self):
        for scores in [[], [.1, float('nan')], [float('inf')], [1.000002], [-1.000002], [True]]:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                self.s.threshold_candidates(scores)
        for weights in [[-1, 1], [float('nan'), 1], [0, 1], [1], [True, 1]]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                self.s.select_qa_threshold(self.rows, weights)
        with self.assertRaises(ValueError):
            self.s.select_qa_threshold(self.rows + [self.rows[0]])
        with self.assertRaises(ValueError):
            self.s.score_threshold(self.rows, float('nan'))

    def test_rejects_validation_labels_and_mixed_configs(self):
        with self.assertRaises(ValueError):
            replace(self.rows[0], original=OriginalLabel('validation', True, ()))
        mixed = [self.rows[0], replace(self.rows[1], prediction=replace(self.rows[1].prediction, run_config_id='different'))]
        with self.assertRaises(ValueError):
            self.s.select_qa_threshold(mixed)
