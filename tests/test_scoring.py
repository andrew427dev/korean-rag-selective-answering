"""검증 대상: status보다 문자열만 보고 빈 정답을 맞혔다고 세는 오류."""

import importlib
import unittest


class OriginalScoringTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.scoring')
        except ModuleNotFoundError:
            self.fail('rag_thesis.scoring 구현이 아직 없습니다')

    def test_impossible_rewards_only_normal_abstention(self):
        for status, text, want in [('abstain', '', 1.0), ('answer', '...', 0.0),
                                   ('answer', '', 0.0), ('answer', '서울', 0.0),
                                   ('error', '', 0.0)]:
            with self.subTest(status=status, text=text):
                self.assertEqual(self.subject.score_original(status, text, [], True),
                                 {'em': want, 'char_f1': want})

    def test_possible_abstention_and_error_score_zero(self):
        for status in ['abstain', 'error']:
            self.assertEqual(self.subject.score_original(status, '', ['서울'], False),
                             {'em': 0.0, 'char_f1': 0.0})

    def test_possible_punctuation_answer_scores_zero(self):
        self.assertEqual(self.subject.score_original('answer', '...', ['서울'], False),
                         {'em': 0.0, 'char_f1': 0.0})

    def test_exact_normalized_answer(self):
        self.assertEqual(self.subject.score_original('answer', '서 울!', ['서울'], False),
                         {'em': 1.0, 'char_f1': 1.0})

    def test_partial_character_overlap(self):
        self.assertEqual(self.subject.score_original('answer', '가나', ['나다'], False),
                         {'em': 0.0, 'char_f1': 0.5})

    def test_multiset_counts_repeated_characters(self):
        result = self.subject.score_original('answer', '가가나', ['가나다'], False)
        self.assertEqual(result['em'], 0.0)
        self.assertAlmostEqual(result['char_f1'], 2.0 / 3.0)

    def test_multiple_references_take_best_match(self):
        self.assertEqual(self.subject.score_original('answer', '대한민국', ['한국', '대한민국'], False),
                         {'em': 1.0, 'char_f1': 1.0})

    def test_empty_possible_references_are_data_error(self):
        for references in [[], ['...'], ['']]:
            with self.subTest(references=references), self.assertRaises(ValueError):
                self.subject.score_original('answer', '서울', references, False)

    def test_unknown_status_is_not_scored(self):
        with self.assertRaises(ValueError):
            self.subject.score_original('skipped', '', [], True)


if __name__ == '__main__':
    unittest.main()
