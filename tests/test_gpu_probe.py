"""CUDA API 경계의 합성 검사입니다. 실제 GPU 검증은 학교 Job에서 수행합니다."""

import importlib
from types import SimpleNamespace
import unittest


class Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class Tensor:
    def __init__(self, module, dtype, value=1):
        self.module, self.dtype, self.value = module, dtype, value

    def __matmul__(self, other):
        self.module.executed.append(self.dtype)
        value = 8 if self.dtype != self.module.wrong_dtype else 7
        return Tensor(self.module, self.dtype, value)

    def __eq__(self, value):
        return Scalar(self.value == value)


class FakeTorch:
    __version__ = 'test-only'
    float32, bfloat16 = 'fp32', 'bf16'
    version = SimpleNamespace(cuda='12.6')

    def __init__(self, available=True, bf16=True, wrong_dtype=None):
        self.executed = []
        self.wrong_dtype = wrong_dtype
        self.sync_count = 0
        self.cuda = SimpleNamespace(is_available=lambda: available, device_count=lambda: 1,
            is_bf16_supported=lambda: bf16, synchronize=self.synchronize,
            get_device_properties=lambda index: SimpleNamespace(name='NVIDIA RTX 4000 Ada Generation',
                total_memory=20 * 1024**3, major=8, minor=9),
            reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 1024)

    def synchronize(self):
        self.sync_count += 1

    def ones(self, shape, *, device, dtype):
        if shape != (8, 8) or device != 'cuda' or dtype not in {self.float32, self.bfloat16}:
            raise AssertionError('GPU 수치 검사 계약이 바뀌었습니다')
        return Tensor(self, dtype)

    def all(self, comparison):
        return comparison


class GPUProbeTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.gpu_probe')
        except ModuleNotFoundError:
            self.fail('GPU 연산 진단 구현이 아직 없습니다')

    def test_success_requires_two_real_backend_matmuls_and_syncs(self):
        backend = FakeTorch()
        report = self.subject.probe_cuda(backend)
        self.assertTrue(report['passed'])
        self.assertEqual(report['operations'], {'float32_matmul': True, 'bfloat16_matmul': True})
        self.assertEqual(backend.executed, ['fp32', 'bf16'])
        self.assertEqual(backend.sync_count, 4)
        self.assertEqual(report['gpu']['name'], 'NVIDIA RTX 4000 Ada Generation')
        self.assertEqual(report['cuda_runtime'], '12.6')

    def test_cuda_unavailable_does_not_report_gpu_success(self):
        backend = FakeTorch(available=False)
        report = self.subject.probe_cuda(backend)
        self.assertFalse(report['passed'])
        self.assertIn('cuda_unavailable', report['failures'])
        self.assertEqual(backend.executed, [])

    def test_bf16_support_flag_alone_is_not_success(self):
        report = self.subject.probe_cuda(FakeTorch(wrong_dtype='bf16'))
        self.assertFalse(report['passed'])
        self.assertFalse(report['operations']['bfloat16_matmul'])
        self.assertIn('bfloat16_matmul_wrong_result', report['failures'])

    def test_no_automatic_fp16_fallback_when_bf16_is_unsupported(self):
        backend = FakeTorch(bf16=False)
        report = self.subject.probe_cuda(backend)
        self.assertFalse(report['passed'])
        self.assertIn('bf16_unsupported', report['failures'])
        self.assertEqual(backend.executed, ['fp32'])

    def test_operation_exception_is_preserved_as_failed_probe(self):
        backend = FakeTorch()
        def broken_ones(*args, **kwargs):
            raise RuntimeError('synthetic CUDA error')
        backend.ones = broken_ones
        report = self.subject.probe_cuda(backend)
        self.assertFalse(report['passed'])
        self.assertIn('synthetic CUDA error', str(report['failures']))


if __name__ == '__main__':
    unittest.main()
