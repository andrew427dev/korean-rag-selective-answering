"""학교 Job에서 G2 산출물을 재검증합니다. 모델 추론이나 표본 선택은 하지 않습니다."""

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
    for name in ('root', 'prepared', 'retrieval', 'embeddings'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    root, prepared, retrieval, embeddings = (getattr(args, n).resolve()
                                            for n in ('root', 'prepared', 'retrieval', 'embeddings'))
    if (platform.system() != 'Linux' or not re.fullmatch(r'gpu\d+-pod-\d+', platform.node())
            or root.parent.name != 'workspace'
            or any(root not in p.parents for p in (prepared, retrieval, embeddings))):
        parser.error('학교 GPU Job과 workspace 안의 경로가 필요합니다')
    for key, relative in {'TMPDIR': 'tmp', 'HF_HOME': 'cache/huggingface', 'XDG_CACHE_HOME': 'cache'}.items():
        os.environ[key] = str(root / relative)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '3'
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
                      HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(root / 'src'))
    from rag_thesis.artifacts import file_sha256, read_bundle, write_json_new
    start = time.perf_counter()
    report = {'started_at': datetime.now(timezone.utc).isoformat(), 'hostname': platform.node(),
              'kind': 'G2_independent_artifact_audit', 'reviewer': 'AI_automated_checks'}
    try:
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer
        from rag_thesis.embeddings import embed_shards
        from rag_thesis.assets import verify_assets
        from rag_thesis.retrieval_audit import audit_retrieval
        verify_assets(root, json.loads((root / 'configs/assets.json').read_text()))
        data, prep_meta = read_bundle(prepared)
        results, meta = read_bundle(retrieval)
        if prep_meta['summary']['input_rows'] != {'train': 17554, 'validation': 5841}:
            raise ValueError('source_counts_changed')
        if meta['kind'] != 'fixed_retrieval_before_pilot' or meta['research_latency_measured'] is not False:
            raise ValueError('wrong_retrieval_kind')
        config = meta['embedding_config']
        if (config['prepared_manifest_sha256'] != file_sha256(prepared / 'manifest.json')
                or config['assets_manifest_sha256'] != file_sha256(root / 'configs/assets.json')
                or config['script_sha256'] != file_sha256(root / 'scripts/retrieve.py')):
            raise ValueError('retrieval_configuration_changed')
        for name, expected in meta['prompt_sha256'].items():
            if file_sha256(root / 'prompts' / name) != expected:
                raise ValueError('prompt_changed')
        for name, expected in meta['code_sha256'].items():
            if file_sha256(root / name) != expected:
                raise ValueError('retrieval_code_changed')
        for name, expected in meta['shards_sha256'].items():
            if file_sha256(embeddings / name) != expected:
                raise ValueError('embedding_file_changed')
        def no_compute(texts):
            raise ValueError('missing_completed_embedding_shard')
        dv = embed_shards([(d['doc_id'], d['text']) for d in data['corpus']], no_compute,
                          embeddings / 'documents', config)
        qv = embed_shards([(q['query_id'], q['question']) for q in data['queries']], no_compute,
                          embeddings / 'queries', config)
        source_questions = {}
        # 원본 질문만 가져오며 원래 정답은 생성기에 전달하지 않습니다.
        for path in sorted((root / 'data/source/klue').rglob('*.parquet')):
            for row in pq.read_table(path, columns=['guid', 'question']).to_pylist():
                if row['guid'] in source_questions:
                    raise ValueError('duplicate_source_guid')
                source_questions[row['guid']] = row['question']
        tokenizer = AutoTokenizer.from_pretrained(str(root / 'models/qwen3-4b-instruct-2507'),
                                                  local_files_only=True, trust_remote_code=False)
        def count_tokens(messages):
            return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                      truncation=False, padding=False))
        context = json.loads((root / 'models/qwen3-4b-instruct-2507/config.json').read_text())['max_position_embeddings']
        summary = audit_retrieval(data, results, dv, qv, source_questions, count_tokens,
                                   max_context_tokens=context)
        for name in ('query_count', 'eligible_count', 'excluded_count', 'document_count'):
            if summary[name] != meta[name]:
                raise ValueError('manifest_summary_mismatch')
        report.update(passed=True, summary=summary,
                      prepared_manifest_sha256=file_sha256(prepared / 'manifest.json'),
                      retrieval_manifest_sha256=file_sha256(retrieval / 'manifest.json'),
                      audit_code_sha256={name: file_sha256(root / name) for name in
                                       ('scripts/audit_retrieval.py', 'src/rag_thesis/retrieval_audit.py')})
    except Exception:
        report.update(passed=False, error=traceback.format_exc())
        traceback.print_exc()
    report['elapsed_seconds'] = time.perf_counter() - start
    destination = root / 'diagnostics' / f'retrieval-audit-{uuid4().hex}.json'
    write_json_new(destination, report)
    print(json.dumps({'report': str(destination), **report}, ensure_ascii=False), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
