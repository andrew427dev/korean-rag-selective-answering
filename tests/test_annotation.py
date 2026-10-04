"""사람 판정의 형식 검증과 눈가림만 검사합니다. 의미적 판정은 대신하지 않습니다."""

from dataclasses import replace
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from rag_thesis.contracts import Annotation, Document, EvidenceSpan, Query, Retrieval, ScoredDocument


def annotation(label='sufficient'):
    sufficient = label == 'sufficient'
    return Annotation('B-0001', label, ('document_1',) if sufficient else (),
                      (EvidenceSpan('document_1', '2019년에 개관했다.'),) if sufficient else (),
                      ('2019년',) if sufficient else (),
                      '' if sufficient else '필요한 정보가 없다.',
                      '2026-10-05T12:00:00+09:00', 'v1')


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.annotation')
        except ModuleNotFoundError:
            self.fail('annotation 구현이 아직 없습니다')
        self.documents = {'B-0001': {'document_1': '도서관은 2019년에 개관했다.',
                                     'document_2': '자료실을 운영한다.', 'document_3': '다른 지문.'}}

    def validate(self, rows):
        return self.subject.validate_annotations(rows, ['B-0001'], self.documents)

    def test_complete_sufficient_annotation_is_valid_but_not_semantically_certified(self):
        report = self.validate([annotation()])
        self.assertTrue(report.valid)
        self.assertEqual(report.errors, ())
        self.assertFalse(report.semantic_verification_performed)

    def test_sufficient_needs_copied_span_and_nonempty_normalized_answer(self):
        for row in [replace(annotation(), evidence_spans=()),
                    replace(annotation(), accepted_answers=()),
                    replace(annotation(), accepted_answers=('...',)),
                    replace(annotation(), evidence_doc_ids=())]:
            with self.subTest(row=row):
                self.assertFalse(self.validate([row]).valid)

    def test_fabricated_quote_or_other_document_is_rejected(self):
        for span in [EvidenceSpan('document_1', '2020년에 개관했다.'),
                     EvidenceSpan('document_4', '2019년에 개관했다.')]:
            with self.subTest(span=span):
                row = replace(annotation(), evidence_spans=(span,))
                self.assertFalse(self.validate([row]).valid)

    def test_insufficient_and_uncertain_need_reason_and_no_reference_answer(self):
        for label in ('insufficient', 'uncertain'):
            with self.subTest(label=label):
                self.assertTrue(self.validate([annotation(label)]).valid)
                self.assertFalse(self.validate([replace(annotation(label), reason=' ')]).valid)
                self.assertFalse(self.validate([replace(annotation(label), accepted_answers=('정답',))]).valid)

    def test_missing_duplicate_and_unexpected_annotation_ids_are_rejected(self):
        for rows in [[], [annotation(), annotation()], [replace(annotation(), annotation_id='other')]]:
            with self.subTest(rows=rows):
                self.assertFalse(self.validate(rows).valid)

    def test_missing_version_invalid_label_or_timezone_free_timestamp_is_rejected(self):
        for row in [replace(annotation(), annotation_version=''),
                    replace(annotation(), evidence_label='answerable'),
                    replace(annotation(), annotated_at='2026-10-05T12:00:00')]:
            with self.subTest(row=row):
                self.assertFalse(self.validate([row]).valid)

    def test_quality_gate_uncertain_20_percent_boundary_and_minimum_each_type(self):
        for counts, want in [({'sufficient': 80, 'insufficient': 80, 'uncertain': 40}, True),
                             ({'sufficient': 80, 'insufficient': 79, 'uncertain': 41}, False),
                             ({'sufficient': 19, 'insufficient': 181, 'uncertain': 0}, False),
                             ({'sufficient': 181, 'insufficient': 19, 'uncertain': 0}, False)]:
            with self.subTest(counts=counts):
                self.assertEqual(self.subject.annotation_quality(counts).passed, want)

    def test_blinded_export_hides_original_ids_scores_labels_and_preserves_rank(self):
        query = Query('secret-question-id', '개관 연도는?', 'secret-source-id')
        retrieval = Retrieval(query.query_id, tuple(
            ScoredDocument(Document(f'secret-document-{i}', f'지문 {i}'), 0.9 - i / 10)
            for i in range(3)), 7.0)
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'batch'
            manifest = self.subject.export_blinded([query], {query.query_id: retrieval}, destination)
            raw = (manifest.review_dir / 'items.jsonl').read_text()
            item = json.loads(raw)
            self.assertEqual(item, {'annotation_id': 'B-0001', 'question': '개관 연도는?',
                                    'documents': [{'document_id': f'document_{i + 1}', 'text': f'지문 {i}'}
                                                  for i in range(3)]})
            public_markdown = (manifest.review_dir / '검수표.md').read_text()
            self.assertNotIn('secret', raw + public_markdown)
            self.assertNotIn('0.9', raw + public_markdown)
            self.assertNotIn('is_impossible', raw + public_markdown)
            self.assertNotIn('accepted_answers', raw)
            mapping = json.loads(manifest.private_mapping_path.read_text())
            self.assertEqual(mapping['B-0001']['query_id'], query.query_id)
            self.assertNotIn(manifest.review_dir, manifest.private_mapping_path.parents)
            self.assertEqual(manifest.query_count, 1)

    def test_export_does_not_overwrite_previous_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileExistsError):
                self.subject.export_blinded([], {}, Path(temporary))


if __name__ == '__main__':
    unittest.main()
