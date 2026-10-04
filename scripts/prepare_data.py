"""학교 Job에서 원본·행 수·토큰 길이를 확인하고 분리된 데이터 파일을 만듭니다."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
import traceback
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if (platform.system() != 'Linux' or not re.fullmatch(r'gpu\d+-pod-\d+', platform.node())
            or root.parent.name != 'workspace' or root not in output.parents):
        parser.error('학교 GPU Job과 workspace 안의 출력 경로가 필요합니다')
    if output.exists():
        parser.error('기존 준비 결과를 덮어쓰지 않습니다')
    for name, relative in {'TMPDIR': 'tmp', 'XDG_CACHE_HOME': 'cache', 'HF_HOME': 'cache/huggingface',
                           'TORCH_HOME': 'cache/torch', 'CUDA_CACHE_PATH': 'cache/cuda',
                           'TRITON_CACHE_DIR': 'cache/triton'}.items():
        path = root / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '3'
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(root / 'src'))
    from rag_thesis.artifacts import file_sha256, write_json_new
    begin = time.perf_counter()
    attempt = {'started_at': datetime.now(timezone.utc).isoformat(), 'hostname': platform.node(),
               'output': str(output), 'purpose': 'data_preparation_not_research_evaluation'}
    try:
        gate_path = root / 'diagnostics/G1-gate-20261004.json'
        gate = json.loads(gate_path.read_text())
        if gate['gate_id'] != 'G1' or gate['status'] != 'passed':
            raise ValueError('G1_not_passed')
        for path, expected in gate['evidence_sha256'].items():
            if file_sha256(root / path) != expected:
                raise ValueError('G1_evidence_changed:' + path)
        from rag_thesis.assets import verify_assets
        print('고정 파일·G1 증거 검증', flush=True)
        asset_manifest = json.loads((root / 'configs/assets.json').read_text())
        verified = verify_assets(root, asset_manifest)
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer
        from rag_thesis.preparation import prepare_to_directory
        rows = {split: pq.read_table(root / f'data/source/klue/mrc/{split}-00000-of-00001.parquet').to_pylist()
                for split in ('train', 'validation')}
        print('원본 행 수: ' + json.dumps({s: len(r) for s, r in rows.items()}), flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(root / 'models/bge-m3'),
                                                  local_files_only=True, trust_remote_code=False)
        calls = 0
        def count_tokens(text):
            nonlocal calls
            calls += 1
            if calls % 1000 == 0:
                print(f'토큰 길이 점검 {calls}개', flush=True)
            return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))
        metadata = {'kind': 'preparation_before_retrieval', 'started_at': attempt['started_at'],
                    'g1_gate_sha256': file_sha256(gate_path),
                    'assets_manifest_sha256': file_sha256(root / 'configs/assets.json'),
                    'assets_verified': verified, 'bge_token_limit': 8192, 'truncation': False,
                    'code_sha256': {p: file_sha256(root / p) for p in (
                        'src/rag_thesis/data.py', 'src/rag_thesis/preparation.py',
                        'src/rag_thesis/artifacts.py', 'scripts/prepare_data.py')}}
        manifest = prepare_to_directory(rows, count_tokens, output, metadata)
        attempt.update(passed=True, summary=manifest['metadata']['summary'],
                       manifest_sha256=file_sha256(output / 'manifest.json'))
    except Exception:
        attempt.update(passed=False, error=traceback.format_exc())
        traceback.print_exc()
    attempt['elapsed_seconds'] = time.perf_counter() - begin
    path = root / 'diagnostics' / f'prepare-{uuid4().hex}.json'
    write_json_new(path, attempt)
    print(json.dumps(attempt, ensure_ascii=False), flush=True)
    return 0 if attempt['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
