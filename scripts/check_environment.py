"""표준 라이브러리만 사용하는 사전 진단입니다. CUDA 연산 성공을 뜻하지 않습니다."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('기존 진단 결과는 덮어쓰지 않습니다. 새 출력 경로를 지정하세요.')
    smi = shutil.which('nvidia-smi')
    nvidia = None
    if smi:
        process = subprocess.run([smi], capture_output=True, text=True, timeout=20)
        nvidia = {'returncode': process.returncode, 'stdout': process.stdout,
                  'stderr': process.stderr}
    report = {
        'diagnostic_kind': 'baseline_only',
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'hostname': platform.node(), 'architecture': platform.machine(),
        'cwd': str(Path.cwd()),
        'python': {'executable': sys.executable, 'version': platform.python_version(),
                   'prefix': sys.prefix, 'base_prefix': sys.base_prefix},
        'conda_executable': shutil.which('conda'),
        'packages': {name: importlib.util.find_spec(name) is not None for name in
                     ('pip', 'ensurepip', 'venv', 'numpy', 'torch', 'transformers')},
        'job_environment': {name: os.environ.get(name) for name in
                            ('SLURM_JOB_ID', 'CUDA_VISIBLE_DEVICES')},
        'nvidia_smi': nvidia,
        'torch_cuda_verified': None,
    }
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    print(f'기본 환경 진단 저장: {args.output}; PyTorch CUDA 검증은 아직 수행하지 않았습니다.')


if __name__ == '__main__':
    main()
