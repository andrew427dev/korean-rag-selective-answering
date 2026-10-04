"""고정 코퍼스 임베딩→정확 검색→전체 프롬프트 길이 검사. 연구 지연 측정 아님."""

import argparse
from datetime import datetime, timezone
import gc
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
    for name in ('root', 'prepared', 'embeddings', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    root, prepared, embeddings, output = (getattr(args, n).resolve()
                                          for n in ('root', 'prepared', 'embeddings', 'output'))
    if (platform.system() != 'Linux' or not re.fullmatch(r'gpu\d+-pod-\d+', platform.node())
            or root.parent.name != 'workspace' or any(root not in p.parents for p in (prepared, embeddings, output))):
        parser.error('학교 GPU Job과 workspace 안의 경로가 필요합니다')
    if output.exists():
        parser.error('기존 검색 결과를 덮어쓰지 않습니다')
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
    from rag_thesis.artifacts import file_sha256, read_bundle, write_bundle, write_json_new
    begin = time.perf_counter()
    attempt = {'started_at': datetime.now(timezone.utc).isoformat(), 'hostname': platform.node(),
               'output': str(output), 'purpose': 'retrieval_preparation_not_research_latency'}
    try:
        from rag_thesis.assets import verify_assets
        from rag_thesis.embeddings import embed_shards
        from rag_thesis.retrieval import normalize_vectors
        from rag_thesis.search_pipeline import prepare_retrievals
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoTokenizer
        gate = json.loads((root / 'diagnostics/G1-gate-20261004.json').read_text())
        if gate['gate_id'] != 'G1' or gate['status'] != 'passed':
            raise ValueError('G1_not_passed')
        for relative, expected in gate['evidence_sha256'].items():
            if file_sha256(root / relative) != expected:
                raise ValueError('G1_evidence_changed:' + relative)
        print('자산·준비 파일 무결성 재검증', flush=True)
        asset_path = root / 'configs/assets.json'
        verify_assets(root, json.loads(asset_path.read_text()))
        data, preparation_metadata = read_bundle(prepared)
        if preparation_metadata['kind'] != 'preparation_before_retrieval':
            raise ValueError('wrong_preparation_kind')
        corpus, queries = data['corpus'], data['queries']
        # 정답 파일은 모델/프롬프트 API에 넘기지 않습니다.
        del data
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(42)
        if not torch.cuda.is_available() or 'RTX 4000 Ada' not in torch.cuda.get_device_name(0):
            raise ValueError('unexpected_gpu')
        torch.cuda.reset_peak_memory_stats()
        config = {'assets_manifest_sha256': file_sha256(asset_path),
                  'prepared_manifest_sha256': file_sha256(prepared / 'manifest.json'),
                  'script_sha256': file_sha256(Path(__file__)),
                  'torch': torch.__version__, 'numpy': np.__version__,
                  'dtype': 'float32', 'normalize': 'FP32_L2', 'batch_size': 1,
                  'pooling': 'CLS', 'dimension': 1024, 'max_input_tokens': 8192,
                  'tf32': False, 'attention': 'sdpa', 'query_instruction': None}
        print(f'BGE 적재: 지문 {len(corpus)}, 질문 {len(queries)}', flush=True)
        model = SentenceTransformer(str(root / 'models/bge-m3'), device='cuda', local_files_only=True,
            trust_remote_code=False, model_kwargs={'dtype': torch.float32, 'weights_only': True,
                                                   'use_safetensors': False, 'attn_implementation': 'sdpa'})
        model.eval()
        if next(model.parameters()).dtype != torch.float32 or model.max_seq_length != 8192:
            raise ValueError('unexpected_bge_dtype_or_length')
        def encode(texts):
            if any(len(model.tokenizer.encode(t, add_special_tokens=True, truncation=False)) > 8192 for t in texts):
                raise ValueError('unexpected_bge_overlength_input')
            vectors = model.encode(texts, batch_size=1, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False, prompt='')
            return normalize_vectors(vectors)
        doc_vectors = embed_shards([(d['doc_id'], d['text']) for d in corpus], encode,
                                    embeddings / 'documents', config)
        query_vectors = embed_shards([(q['query_id'], q['question']) for q in queries], encode,
                                      embeddings / 'queries', config)
        torch.cuda.synchronize()
        attempt['bge_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        attempt['bge_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        del model
        gc.collect()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        attempt['after_bge_allocated_bytes'] = torch.cuda.memory_allocated()
        if attempt['after_bge_allocated_bytes'] >= 1024 ** 2:
            raise ValueError('bge_release_failed')
        tokenizer = AutoTokenizer.from_pretrained(str(root / 'models/qwen3-4b-instruct-2507'),
                                                  local_files_only=True, trust_remote_code=False)
        max_context = json.loads((root / 'models/qwen3-4b-instruct-2507/config.json').read_text())['max_position_embeddings']
        def count_messages(messages):
            return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                      truncation=False, padding=False))
        result = prepare_retrievals(queries, corpus, query_vectors, doc_vectors, count_messages, max_context)
        metadata = {'kind': 'fixed_retrieval_before_pilot', 'embedding_config': config,
                    'started_at': attempt['started_at'], 'research_latency_measured': False,
                    'query_count': len(queries), 'eligible_count': len(result['eligible_ids']),
                    'excluded_count': len(result['exclusions']), 'document_count': len(corpus),
                    'prompt_sha256': {p.name: file_sha256(p) for p in sorted((root / 'prompts').glob('*.txt'))},
                    'code_sha256': {p: file_sha256(root / p) for p in (
                        'src/rag_thesis/data.py', 'src/rag_thesis/retrieval.py', 'src/rag_thesis/embeddings.py',
                        'src/rag_thesis/search_pipeline.py', 'src/rag_thesis/strategies.py')},
                    'shards_sha256': {str(p.relative_to(embeddings)): file_sha256(p)
                                      for p in sorted(embeddings.rglob('*.npz'))}}
        write_bundle(output, result, metadata)
        readback, saved_meta = read_bundle(output)
        if readback != result or saved_meta != metadata:
            raise ValueError('retrieval_roundtrip_mismatch')
        attempt.update(passed=True, query_count=len(queries), eligible_count=len(result['eligible_ids']),
                       excluded_count=len(result['exclusions']), document_count=len(corpus),
                       manifest_sha256=file_sha256(output / 'manifest.json'))
    except Exception:
        attempt.update(passed=False, error=traceback.format_exc())
        traceback.print_exc()
    attempt['elapsed_seconds'] = time.perf_counter() - begin
    write_json_new(root / 'diagnostics' / f'retrieve-{uuid4().hex}.json', attempt)
    print(json.dumps(attempt, ensure_ascii=False), flush=True)
    return 0 if attempt['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
