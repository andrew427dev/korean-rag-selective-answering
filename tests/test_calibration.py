import importlib
import math
import unittest


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        try:
            self.select = importlib.import_module('rag_thesis.calibration').select_threshold
        except ModuleNotFoundError:
            self.fail('calibration 구현이 아직 없습니다')

    def test_f1_wins_not_accuracy_or_recall_alone(self):
        result = self.select([.2, .4, .6, .8],
                             ['insufficient', 'sufficient', 'insufficient', 'sufficient'])
        self.assertAlmostEqual(result['tau'], .7)
        self.assertAlmostEqual(result['f1'], .8)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (2, 1, 0))
        self.assertEqual(len(result['candidates']), 5)
        self.assertLess(result['candidates'][0]['tau'], .2)
        self.assertGreater(result['candidates'][-1]['tau'], .8)

    def test_equal_f1_prefers_fewer_sufficient_abstentions(self):
        result = self.select([.1, .2, .3, .4, .5],
                             ['insufficient', 'sufficient', 'sufficient', 'insufficient', 'sufficient'])
        self.assertAlmostEqual(result['tau'], .15)
        self.assertAlmostEqual(result['f1'], 2/3)
        self.assertEqual(result['sufficient_abstention_rate'], 0)

    def test_equal_objectives_prefer_lower_threshold(self):
        result = self.select([.1, .2, .9], ['insufficient', 'sufficient', 'sufficient'], [1, 0, 1])
        self.assertAlmostEqual(result['tau'], .15)
        self.assertEqual(result['f1'], 1)

    def test_uncertain_is_excluded_without_moving_candidates(self):
        result = self.select([.1, .15, .9], ['insufficient', 'uncertain', 'sufficient'])
        self.assertEqual(result['tau'], .5)
        self.assertEqual(result['excluded_uncertain'], 1)
        self.assertEqual(result['confirmed_count'], 2)
        self.assertEqual(len(result['candidates']), 3)

    def test_identical_scores_have_two_extreme_candidates_and_no_fake_split(self):
        result = self.select([.5, .5], ['insufficient', 'sufficient'])
        self.assertEqual(len(result['candidates']), 2)
        self.assertGreater(result['tau'], .5)
        self.assertAlmostEqual(result['f1'], 2/3)

    def test_weighted_f1_uses_given_weights(self):
        result = self.select([.2, .4, .6, .8],
                             ['insufficient', 'sufficient', 'insufficient', 'sufficient'], [1, 10, 1, 1])
        self.assertAlmostEqual(result['tau'], .3)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 0, 1))

    def test_malformed_or_single_class_inputs_cannot_select_threshold(self):
        cases = [([], [] ,None), ([.5], ['insufficient'], None),
                 ([math.nan, .2], ['insufficient', 'sufficient'], None),
                 ([.1, .2], ['wrong', 'sufficient'], None),
                 ([.1, .2], ['insufficient', 'sufficient'], [1, -1]),
                 ([.1, .2], ['insufficient', 'sufficient'], [0, 1])]
        for scores, labels, weights in cases:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                self.select(scores, labels, weights)


if __name__ == '__main__':
    unittest.main()
