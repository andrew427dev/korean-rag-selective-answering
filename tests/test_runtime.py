"""토큰 종료와 격리 worker의 시간 초과 정리를 실제 자식 프로세스로 검사합니다."""

import importlib
from dataclasses import dataclass
from multiprocessing.util import Finalize
import os
from pathlib import Path
import tempfile
import time
import unittest

from rag_thesis.contracts import GenerationResult


class TinyGenerator:
    def __call__(self, messages, max_new_tokens):
        if messages[0]['content'] == 'slow':
            time.sleep(2)
        if messages[0]['content'] == 'crash':
            raise RuntimeError('synthetic generation failure')
        return GenerationResult(str(os.getpid()), 'eos', 4, 2, 0.1)


def make_tiny_generator():
    return TinyGenerator()


def write_cleanup_marker(path):
    Path(path).write_text('released', encoding='utf-8')


@dataclass
class CleanupFactory:
    marker: str

    def __call__(self):
        Finalize(None, write_cleanup_marker, args=(self.marker,), exitpriority=1)
        return TinyGenerator()


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.runtime')
        except ModuleNotFoundError:
            self.fail('runtime 구현이 아직 없습니다')

    def test_eos_in_last_allowed_position_is_normal(self):
        self.assertEqual(self.subject.detect_finish_reason([1, 2, 99], {99}, 3), 'eos')
        self.assertEqual(self.subject.detect_finish_reason([1, 98], {98, 99}, 3), 'eos')

    def test_limit_without_eos_and_unexplained_short_output_are_not_normal(self):
        self.assertEqual(self.subject.detect_finish_reason([1, 2, 3], {99}, 3), 'max_tokens')
        self.assertEqual(self.subject.detect_finish_reason([1], {99}, 3), 'runtime_error')
        self.assertEqual(self.subject.detect_finish_reason([], {99}, 3), 'runtime_error')

    def test_invalid_generation_limits_or_extra_tokens_are_rejected(self):
        for tokens, eos, limit in [([1, 2, 3, 99], {99}, 3), ([1], set(), 3), ([1], {99}, 0)]:
            with self.subTest(tokens=tokens, limit=limit), self.assertRaises(ValueError):
                self.subject.detect_finish_reason(tokens, eos, limit)

    def test_worker_is_reused_between_successful_calls_and_closed(self):
        worker = self.subject.IsolatedGenerator(make_tiny_generator)
        try:
            first = worker([{'role': 'user', 'content': 'ok'}], 64, 2)
            second = worker([{'role': 'user', 'content': 'ok'}], 64, 2)
            self.assertEqual(first.raw_output, second.raw_output)
            self.assertNotEqual(first.raw_output, str(os.getpid()))
            self.assertEqual((first.finish_reason, first.input_tokens), ('eos', 4))
            process = worker.process
        finally:
            worker.close()
        self.assertFalse(process.is_alive())

    def test_normal_close_runs_child_resource_finalizers(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / 'released.txt'
            worker = self.subject.IsolatedGenerator(CleanupFactory(str(marker)))
            try:
                result = worker([{'role': 'user', 'content': 'ok'}], 64, 2)
                self.assertEqual(result.finish_reason, 'eos')
                process = worker.process
            finally:
                worker.close()
            self.assertTrue(marker.exists(), 'normal close killed the worker before cleanup')
            self.assertEqual(marker.read_text(), 'released')
            self.assertEqual(process.exitcode, 0)

    def test_timeout_reaps_old_worker_before_next_call_restarts(self):
        worker = self.subject.IsolatedGenerator(make_tiny_generator)
        try:
            worker.start()
            old = worker.process
            result = worker([{'role': 'user', 'content': 'slow'}], 64, 0.03)
            self.assertEqual((result.finish_reason, result.error_type), ('timeout', 'timeout'))
            self.assertIsNone(result.input_tokens)
            self.assertIsNone(result.output_tokens)
            self.assertFalse(old.is_alive())
            self.assertGreater(result.elapsed_ms, 0)
            next_result = worker([{'role': 'user', 'content': 'ok'}], 64, 2)
            self.assertEqual(next_result.finish_reason, 'eos')
            self.assertNotEqual(int(next_result.raw_output), old.pid)
        finally:
            worker.close()

    def test_worker_exception_is_error_and_process_is_reaped(self):
        worker = self.subject.IsolatedGenerator(make_tiny_generator)
        try:
            worker.start()
            old = worker.process
            result = worker([{'role': 'user', 'content': 'crash'}], 64, 2)
            self.assertEqual(result.finish_reason, 'runtime_error')
            self.assertEqual(result.error_type, 'runtime_error')
            self.assertFalse(old.is_alive())
            self.assertIn('synthetic generation failure', worker.events[-1]['detail'])
        finally:
            worker.close()


if __name__ == '__main__':
    unittest.main()
