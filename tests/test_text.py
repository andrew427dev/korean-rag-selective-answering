"""검증 대상: 보류 표식의 정확한 경계와 정답 정규화의 손실 범위."""

import importlib
import unittest


class TextTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.text')
        except ModuleNotFoundError:
            self.fail('rag_thesis.text 구현이 아직 없습니다')

    def test_normalize_nfc_case_punctuation_and_whitespace(self):
        self.assertEqual(self.subject.normalize_answer(' 가, A!\n나。 '), '가a나')

    def test_normalize_preserves_symbols_and_does_not_apply_nfkc(self):
        self.assertEqual(self.subject.normalize_answer('Ａ + 가'), 'ａ+가')

    def test_exact_abstention_markers(self):
        for raw in ['ABSTAIN', ' abStAiN! ', '모르겠습니다.', '알 수 없습니다',
                    '답변할 수 없습니다。', '문서에서 확인할 수 없습니다!']:
            with self.subTest(raw=raw):
                self.assertEqual(self.subject.classify_answer(raw, 'eos'), ('abstain', ''))

    def test_explanatory_abstain_text_remains_an_answer(self):
        self.assertEqual(self.subject.classify_answer('ABSTAIN: 이유가 있습니다', 'eos'),
                         ('answer', 'ABSTAIN: 이유가 있습니다'))

    def test_empty_raw_output_is_error(self):
        self.assertEqual(self.subject.classify_answer(' \n\t ', 'eos'), ('error', ''))

    def test_punctuation_only_is_not_abstention(self):
        self.assertEqual(self.subject.classify_answer('...', 'eos'), ('answer', '...'))

    def test_failed_finish_is_not_successful_abstention(self):
        for reason in ['max_tokens', 'timeout', 'runtime_error']:
            with self.subTest(reason=reason):
                self.assertEqual(self.subject.classify_answer('ABSTAIN', reason), ('error', ''))

    def test_unknown_finish_reason_is_rejected(self):
        with self.assertRaises(ValueError):
            self.subject.classify_answer('서울', 'maybe_finished')


if __name__ == '__main__':
    unittest.main()
