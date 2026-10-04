"""실제 CUDA backend로 실행한 수치 결과를 검사하며 자동 정밀도 전환은 하지 않습니다."""


def probe_cuda(torch_module) -> dict:
    report = {'passed': False, 'torch_version': torch_module.__version__,
              'cuda_runtime': torch_module.version.cuda, 'gpu': None,
              'operations': {'float32_matmul': False, 'bfloat16_matmul': False},
              'failures': []}
    cuda = torch_module.cuda
    if not cuda.is_available():
        report['failures'].append('cuda_unavailable')
        return report
    if cuda.device_count() != 1:
        report['failures'].append('expected_exactly_one_visible_gpu')
    device = cuda.get_device_properties(0)
    report['gpu'] = {'name': device.name, 'total_memory_bytes': device.total_memory,
                     'compute_capability': [device.major, device.minor]}
    if 'RTX 4000 Ada' not in device.name:
        report['failures'].append('unexpected_gpu_model')
    bf16_supported = cuda.is_bf16_supported()
    report['bf16_supported'] = bf16_supported
    if not bf16_supported:
        report['failures'].append('bf16_unsupported')
    cuda.reset_peak_memory_stats()
    for name, dtype in [('float32_matmul', torch_module.float32),
                        ('bfloat16_matmul', torch_module.bfloat16)]:
        if name == 'bfloat16_matmul' and not bf16_supported:
            continue
        try:
            tensor = torch_module.ones((8, 8), device='cuda', dtype=dtype)
            cuda.synchronize()
            output = tensor @ tensor
            cuda.synchronize()
            correct = bool(torch_module.all(output == 8).item())
            report['operations'][name] = correct
            if not correct:
                report['failures'].append(name + '_wrong_result')
        except Exception as exc:
            report['failures'].append(f'{name}:{type(exc).__name__}:{exc}')
    report['peak_allocated_bytes'] = cuda.max_memory_allocated()
    report['passed'] = not report['failures'] and all(report['operations'].values())
    return report
