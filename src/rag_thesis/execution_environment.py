"""수치 라이브러리 import 전에 적용하는 표준 라이브러리 전용 환경 설정."""
import os
from pathlib import Path


def configure_environment(root):
    for name, relative in {'TMPDIR': 'tmp', 'XDG_CACHE_HOME': 'cache', 'HF_HOME': 'cache/huggingface',
                           'TORCH_HOME': 'cache/torch', 'CUDA_CACHE_PATH': 'cache/cuda',
                           'TRITON_CACHE_DIR': 'cache/triton'}.items():
        os.environ[name] = str(Path(root) / relative)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '3'
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
                      HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
