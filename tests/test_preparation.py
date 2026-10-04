"""실제 자료 준비의 필드 분리·제외 계약을 작은 독립 fixture로 검증합니다."""

import importlib
import unittest


def row(guid, context='서울은 수도입니다.', question='수도는?', impossible=False):
    return dict(guid=guid, context=context, question=question,
                is_impossible=impossible, answers={'text': ['서울'], 'answer_start': [0]},
                title='모델에 주지 않는 제목', question_type=3)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.preparation')
        except ModuleNotFoundError:
            self.fail('preparation 구현이 아직 없습니다')

    def test_model_files_are_allowlisted_and_impossible_plausible_answers_not_gold(self):
        data = {'train': [row('t', impossible=True)], 'validation': [row('v', '다른 지문', '다른 질문')]}
        result = self.subject.prepare_records(data, lambda text: 5)
        self.assertEqual(set(result['queries'][0]), {'query_id', 'question', 'source_doc_id'})
        self.assertEqual(set(result['corpus'][0]), {'doc_id', 'text'})
        label = next(x for x in result['labels'] if x['query_id'] == 't')
        self.assertEqual(label['references'], [])
        self.assertEqual(label['raw_answers'], {'text': ['서울'], 'answer_start': [0]})
        self.assertTrue(label['is_impossible'])
        self.assertNotIn('title', str(result['queries']))
        self.assertNotIn('answers', str(result['corpus']))

    def test_overlap_excludes_training_query_but_not_its_unique_corpus_document(self):
        data = {'train': [row('t', '유일한 문서', ' 가\n나? ')],
                'validation': [row('v', '검증 문서', '가 나?')]}
        result = self.subject.prepare_records(data, lambda text: 5)
        self.assertEqual([q['query_id'] for q in result['queries']], ['v'])
        self.assertEqual(len(result['corpus']), 2)
        self.assertEqual(result['query_exclusions'], [
            {'query_id': 't', 'split': 'train', 'reasons': ['validation_question_overlap']}])

    def test_shared_document_is_deduplicated_with_original_variants_kept(self):
        data = {'train': [row('t', ' 가\n나 ')], 'validation': [row('v', '가 나', '별도 질문')]}
        result = self.subject.prepare_records(data, lambda text: 5)
        self.assertEqual(len(result['corpus']), 1)
        self.assertEqual(result['corpus'][0]['text'], ' 가\n나 ')
        sources = result['provenance'][0]['sources']
        self.assertEqual([s['original_text'] for s in sources], [' 가\n나 ', '가 나'])
        self.assertEqual(result['query_exclusions'][0]['reasons'], ['validation_source_overlap'])

    def test_document_and_question_limits_are_inclusive_and_never_truncate(self):
        data = {'train': [row('t1', '긴 문서', '긴 질문'), row('t2', '경계 문서', '경계 질문')],
                'validation': [row('v', '보통 문서', '보통 질문')]}
        calls = []
        def tokens(text):
            calls.append(text)
            return 8193 if text.startswith('긴') else 8192
        result = self.subject.prepare_records(data, tokens)
        self.assertEqual([q['query_id'] for q in result['queries']], ['t2', 'v'])
        self.assertEqual(result['query_exclusions'][0]['reasons'],
                         ['bge_query_too_long', 'source_document_excluded'])
        self.assertEqual(len(result['document_exclusions']), 1)
        self.assertIn('긴 문서', calls)
        self.assertIn('긴 질문', calls)

    def test_wrong_split_nonboolean_duplicate_missing_and_empty_are_rejected(self):
        cases = [{'train': [row('t')], 'test': []},
                 {'train': [row('x')], 'validation': [row('x')]},
                 {'train': [row('t', impossible=1)], 'validation': []},
                 {'train': [row('t', question='  ')], 'validation': []},
                 {'train': [{k: v for k, v in row('t').items() if k != 'answers'}], 'validation': []}]
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.subject.prepare_records(data, lambda text: 5)

    def test_answer_shape_and_possible_empty_gold_are_rejected(self):
        for answers in [{'text': [], 'answer_start': []},
                        {'text': ['서울'], 'answer_start': []},
                        {'text': [1], 'answer_start': [0]}]:
            bad = row('t'); bad['answers'] = answers
            with self.subTest(answers=answers), self.assertRaises(ValueError):
                self.subject.prepare_records({'train': [bad], 'validation': []}, lambda text: 5)

    def test_list_answer_layout_is_canonicalized_only_in_label_file(self):
        entry = row('t'); entry['answers'] = [{'text': '서울', 'answer_start': 0}]
        result = self.subject.prepare_records({'train': [entry], 'validation': []}, lambda text: 5)
        self.assertEqual(result['labels'][0]['references'], ['서울'])
        self.assertEqual(result['labels'][0]['raw_answers'], {'text': ['서울'], 'answer_start': [0]})

    def test_output_is_deterministic_and_summary_counts_before_sampling(self):
        data = {'train': [row('z', '문서 z', '질문 z'), row('a', '문서 a', '질문 a', True)],
                'validation': [row('v', '문서 v', '질문 v')]}
        a = self.subject.prepare_records(data, lambda text: 5)
        b = self.subject.prepare_records({'train': list(reversed(data['train'])), 'validation': data['validation']}, lambda text: 5)
        self.assertEqual(a, b)
        self.assertEqual(a['summary']['input_rows'], {'train': 2, 'validation': 1})
        self.assertEqual(a['summary']['eligible_queries'], {'train': {'answerable': 1, 'impossible': 1},
                                                           'validation': {'answerable': 1, 'impossible': 0}})


if __name__ == '__main__':
    unittest.main()
