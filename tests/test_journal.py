"""임시 디렉터리 안에서 결과 보존·중복 방지·불완전 쓰기 복구를 검증합니다."""

from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from rag_thesis.contracts import Prediction


def prediction(qid='q1', strategy='A', status='answer', config='cfg'):
    return Prediction(qid, strategy, config, status, '정답' if status == 'answer' else '',
                      '정답' if status == 'answer' else '', '', None,
                      {'retrieval': 1.0, 'judge': 0.0, 'gate': 0.0, 'answer': 2.0},
                      {'judge': 0, 'answer': 5}, {'judge': 0, 'answer': 2},
                      {'judge': 'not_called', 'answer': 'eos' if status != 'error' else 'timeout'},
                      'timeout' if status == 'error' else None)


class JournalTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.journal')
        except ModuleNotFoundError:
            self.fail('journal 구현이 아직 없습니다')
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'completed.jsonl'

    def test_missing_file_has_no_completed_tasks(self):
        self.assertEqual(self.subject.load_completed(self.path, 'cfg'), {})

    def test_normal_and_error_results_survive_round_trip(self):
        first, failed = prediction(), prediction('q2', 'D', 'error')
        self.subject.append_completed(self.path, first)
        self.subject.append_completed(self.path, failed)
        self.assertEqual(self.subject.load_completed(self.path, 'cfg'),
                         {('q1', 'A'): first, ('q2', 'D'): failed})

    def test_duplicate_error_cannot_be_replaced_with_success(self):
        self.subject.append_completed(self.path, prediction(status='error'))
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.subject.append_completed(self.path, prediction())
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.subject.load_completed(self.path, 'cfg')[('q1', 'A')].status, 'error')

    def test_other_config_is_rejected_on_read_and_append(self):
        self.subject.append_completed(self.path, prediction())
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.subject.load_completed(self.path, 'other')
        with self.assertRaises(ValueError):
            self.subject.append_completed(self.path, prediction('q2', config='other'))
        self.assertEqual(self.path.read_bytes(), before)

    def test_incomplete_tail_requires_explicit_recovery_and_is_preserved(self):
        self.subject.append_completed(self.path, prediction())
        complete = self.path.read_bytes()
        original = complete + b'{"query_id":"q2"'
        self.path.write_bytes(original)
        with self.assertRaises(ValueError):
            self.subject.load_completed(self.path, 'cfg')
        with self.assertRaises(ValueError):
            self.subject.append_completed(self.path, prediction('q3'))
        self.assertEqual(self.path.read_bytes(), original)
        backup = self.subject.recover_incomplete_tail(self.path, 'cfg')
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(self.path.read_bytes(), complete)
        self.assertEqual(list(self.subject.load_completed(self.path, 'cfg')), [('q1', 'A')])
        self.assertIsNone(self.subject.recover_incomplete_tail(self.path, 'cfg'))

    def test_invalid_complete_line_is_not_silently_repaired(self):
        bad = b'{broken}\n{"query_id":'
        self.path.write_bytes(bad)
        with self.assertRaises(ValueError):
            self.subject.recover_incomplete_tail(self.path, 'cfg')
        self.assertEqual(self.path.read_bytes(), bad)

    def test_duplicate_existing_lines_are_rejected(self):
        line = json.dumps(asdict(prediction()), ensure_ascii=False).encode() + b'\n'
        self.path.write_bytes(line + line)
        with self.assertRaises(ValueError):
            self.subject.load_completed(self.path, 'cfg')

    def test_only_unfinished_keys_are_resumed_even_after_error(self):
        done = {('q1', 'A'): prediction(), ('q1', 'B'): prediction(strategy='B', status='error')}
        expected = [('q1', 'C'), ('q1', 'D'), ('q2', 'A'), ('q2', 'B'), ('q2', 'C'), ('q2', 'D')]
        self.assertEqual(self.subject.pending_tasks(['q1', 'q2'], ['A', 'B', 'C', 'D'], done), expected)

    def test_nonfinite_timing_and_inconsistent_status_are_not_written(self):
        for record in [replace(prediction(), timing_ms={'answer': float('nan')}),
                       replace(prediction(), status='unknown'),
                       replace(prediction(), status='error', error_type=None),
                       replace(prediction(), input_tokens={'answer': -1})]:
            with self.subTest(record=record), self.assertRaises(ValueError):
                self.subject.append_completed(self.path, record)
        self.assertFalse(self.path.exists())


if __name__ == '__main__':
    unittest.main()
