"""소규모 합성 입력만 사용: 중복·누출·토큰 경계·표집 계약."""

import importlib
import unittest

from rag_thesis.contracts import Candidate, Document, Query, Retrieval, ScoredDocument


def candidate(guid, source, impossible=False, question=None):
    return Candidate(Query(guid, question or f'질문 {guid}', source), impossible)


class DataTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.data')
        except ModuleNotFoundError:
            self.fail('rag_thesis.data 구현이 아직 없습니다')

    def test_document_normalization_merges_nfc_and_all_whitespace(self):
        self.assertEqual(self.subject.normalize_document(' 가\r\n\t나  '), '가 나')
        self.assertEqual(self.subject.document_id(' 가\r\n\t나  '),
                         self.subject.document_id('가 나'))

    def test_document_id_is_utf8_sha256_not_answer_normalization(self):
        self.assertEqual(self.subject.document_id('abc'),
                         'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
        self.assertNotEqual(self.subject.document_id('A!'), self.subject.document_id('a'))

    def test_empty_document_is_rejected(self):
        with self.assertRaises(ValueError):
            self.subject.document_id(' \n ')

    def test_corpus_deduplicates_but_keeps_originals_and_sources(self):
        passage = self.subject.SourcePassage
        entries = self.subject.build_corpus([
            passage('validation', 'v01', '가 나'),
            passage('train', 't01', ' 가\n나  '),
            passage('train', 't02', '다 라'),
        ])
        self.assertEqual(len(entries), 2)
        merged = next(row for row in entries if row.normalized_text == '가 나')
        self.assertEqual(merged.document.text, ' 가\n나  ')
        self.assertEqual([(r.split, r.query_id, r.original_text) for r in merged.sources],
                         [('train', 't01', ' 가\n나  '), ('validation', 'v01', '가 나')])
        self.assertEqual([e.document.doc_id for e in entries],
                         sorted(e.document.doc_id for e in entries))

    def test_corpus_duplicate_guid_and_unknown_split_are_rejected(self):
        passage = self.subject.SourcePassage
        for rows in [[passage('test', 'x', '본문')],
                     [passage('train', 'x', '본문'), passage('train', 'x', '다른 본문')]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.subject.build_corpus(rows)

    def test_train_excludes_validation_source_or_normalized_question(self):
        train = [candidate('t1', 'shared'),
                 candidate('t2', 'unique2', question=' 가\n나? '),
                 candidate('t3', 'unique3')]
        validation = [candidate('v1', 'shared', question='가 나?')]
        kept, exclusions = self.subject.exclude_validation_overlap(train, validation)
        self.assertEqual([c.query.query_id for c in kept], ['t3'])
        self.assertEqual(exclusions, {'t1': ('validation_source_overlap',),
                                      't2': ('validation_question_overlap',)})

    def test_sample_is_seeded_balanced_and_independent_of_input_order(self):
        rows = [candidate(f'f{i}', f'sf{i}') for i in range(5)]
        rows += [candidate(f't{i}', f'st{i}', True) for i in range(5)]
        chosen = self.subject.sample_ids(rows, {False: 2, True: 2}, 42, set())
        self.assertEqual(chosen, ['f0', 'f3', 't1', 't2'])
        self.assertEqual(self.subject.sample_ids(list(reversed(rows)),
                                               {False: 2, True: 2}, 42, set()), chosen)

    def test_sampling_excludes_every_query_of_pilot_source(self):
        rows = [candidate('a', 'pilot'), candidate('b', 'pilot', True),
                candidate('c', 'other'), candidate('d', 'third', True)]
        self.assertEqual(self.subject.sample_ids(rows, {False: 1, True: 1}, 42, {'pilot'}),
                         ['c', 'd'])

    def test_sampling_fails_when_candidates_are_short_instead_of_repeating(self):
        with self.assertRaises(ValueError):
            self.subject.sample_ids([candidate('a', 's')], {False: 2, True: 1}, 42, set())

    def test_sampling_rejects_duplicate_ids_nonboolean_labels_and_bad_counts(self):
        invalid = [([candidate('a', 's'), candidate('a', 's2')], {False: 1, True: 0}),
                   ([candidate('a', 's', 1)], {False: 0, True: 1}),
                   ([candidate('a', 's')], {False: -1, True: 0}),
                   ([candidate('a', 's')], {False: 1})]
        for rows, counts in invalid:
            with self.subTest(rows=rows, counts=counts), self.assertRaises(ValueError):
                self.subject.sample_ids(rows, counts, 42, set())

    def test_embedding_token_boundary_is_inclusive_without_truncation(self):
        self.assertTrue(self.subject.embedding_length_is_eligible(8192))
        self.assertFalse(self.subject.embedding_length_is_eligible(8193))
        for invalid in [-1, 0, True, 1.5]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.subject.embedding_length_is_eligible(invalid)

    def test_any_strategy_over_budget_excludes_query_for_all(self):
        lengths = dict.fromkeys(['A', 'B', 'C', 'D_gate', 'D_answer'], 16384)
        self.assertEqual(self.subject.query_exclusion_reasons(8192, True, lengths, 16448), ())
        for key in lengths:
            too_long = {**lengths, key: 16385}
            with self.subTest(key=key):
                self.assertEqual(self.subject.query_exclusion_reasons(8192, True, too_long, 20000),
                                 (f'generation_input_too_long:{key}',))

    def test_query_exclusion_records_source_embedding_and_context_reserve(self):
        lengths = dict.fromkeys(['A', 'B', 'C', 'D_gate', 'D_answer'], 16384)
        reasons = self.subject.query_exclusion_reasons(8193, False, lengths, 16447)
        self.assertEqual(reasons, ('bge_query_too_long', 'source_document_excluded',
                                  'insufficient_context_reserve'))

    def test_incomplete_length_check_is_rejected_not_silently_eligible(self):
        with self.assertRaises(ValueError):
            self.subject.query_exclusion_reasons(8, True, {'A': 10}, 100000)

    def test_model_payload_contains_only_question_and_ranked_document_texts(self):
        query = Query('original-id', '답은 무엇인가요?', 'secret-source')
        retrieved = Retrieval('original-id', tuple(
            ScoredDocument(Document(f'private-{i}', f'지문 {i}'), 0.9 - i / 10)
            for i in range(3)), 2.0)
        self.assertEqual(self.subject.model_payload(query, retrieved),
                         {'question': '답은 무엇인가요?',
                          'documents': ['지문 0', '지문 1', '지문 2']})

    def test_model_payload_rejects_wrong_query_or_missing_or_duplicate_documents(self):
        query = Query('q', '질문', 's')
        doc = ScoredDocument(Document('d', '본문'), 0.9)
        for retrieved in [Retrieval('wrong', (doc,), 1), Retrieval('q', (), 1),
                          Retrieval('q', (doc, doc, doc), 1)]:
            with self.subTest(retrieved=retrieved), self.assertRaises(ValueError):
                self.subject.model_payload(query, retrieved)


if __name__ == '__main__':
    unittest.main()
