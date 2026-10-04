"""G2 통과 뒤 train 예비 40건만 실행합니다. 최종 평가 진입점이 아닙니다."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
import traceback
from uuid import uuid4


def configure_torch(torch):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    if not torch.cuda.is_available() or 'RTX 4000 Ada' not in torch.cuda.get_device_name(0):
        raise ValueError('unexpected_gpu')


@dataclass
class QwenFactory:
    root: str
    warmups: list
    event_dir: str

    def __call__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from rag_thesis.artifacts import write_json_new
        from rag_thesis.models import QwenGenerator
        configure_torch(torch)
        path = str(Path(self.root) / 'models/qwen3-4b-instruct-2507')
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                dtype=torch.bfloat16, use_safetensors=True, attn_implementation='sdpa').to('cuda').eval()
        if next(model.parameters()).dtype != torch.bfloat16:
            raise ValueError('unexpected_qwen_dtype')
        generator = QwenGenerator(model, tokenizer, torch)
        warm = []
        for item in self.warmups:
            result = generator(item['messages'], item['max_new_tokens'])
            warm.append({'query_id': item['query_id'], 'stage': item['stage'], **asdict(result)})
        write_json_new(Path(self.event_dir) / f'warmup-{uuid4().hex}.json', {
            'pid': os.getpid(), 'recorded_at': datetime.now(timezone.utc).isoformat(),
            'dtype': str(next(model.parameters()).dtype), 'device': torch.cuda.get_device_name(0),
            'calls_excluded_from_research_latency': warm,
            'peak_allocated_bytes_including_load_and_warmup': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes_including_load_and_warmup': torch.cuda.max_memory_reserved()})
        return MeasuredQwen(generator, self.event_dir)


class MeasuredQwen:
    def __init__(self, generator, event_dir):
        self.generator, self.event_dir = generator, Path(event_dir)

    def __call__(self, messages, max_new_tokens):
        from rag_thesis.artifacts import write_json_new
        result = self.generator(messages, max_new_tokens)
        write_json_new(self.event_dir / f'model-call-{uuid4().hex}.json', {
            'pid': os.getpid(), 'recorded_at': datetime.now(timezone.utc).isoformat(),
            'max_new_tokens': max_new_tokens, 'finish_reason': result.finish_reason,
            'input_tokens': result.input_tokens, 'output_tokens': result.output_tokens,
            'elapsed_ms': result.elapsed_ms,
            'process_peak_allocated_bytes': self.generator.torch.cuda.max_memory_allocated(),
            'process_peak_reserved_bytes': self.generator.torch.cuda.max_memory_reserved()})
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--retrieval', type=Path)
    parser.add_argument('--g2-gate', type=Path)
    args = parser.parse_args()
    root, run_dir = args.root.resolve(), args.run_dir.resolve()
    retrieval_dir = (args.retrieval or root / 'data/retrieval/v1').resolve()
    gate_path = (args.g2_gate or root / 'diagnostics/G2-gate-20261005.json').resolve()
    if (platform.system() != 'Linux' or not re.fullmatch(r'gpu\d+-pod-\d+', platform.node())
            or root.parent.name != 'workspace'
            or any(root not in p.parents for p in (run_dir, retrieval_dir, gate_path))):
        parser.error('학교 GPU Job과 workspace 안의 경로가 필요합니다')
    for name, relative in {'TMPDIR': 'tmp', 'XDG_CACHE_HOME': 'cache', 'HF_HOME': 'cache/huggingface',
                           'TORCH_HOME': 'cache/torch', 'CUDA_CACHE_PATH': 'cache/cuda',
                           'TRITON_CACHE_DIR': 'cache/triton'}.items():
        os.environ[name] = str(root / relative)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '3'
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
                      HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(root / 'src'))
    from rag_thesis.artifacts import file_sha256, read_bundle, write_json_new
    from rag_thesis.assets import verify_assets
    from rag_thesis.contracts import Document, Query, Retrieval, ScoredDocument
    from rag_thesis.embeddings import embed_shards
    from rag_thesis.pilot import execute_pilot, load_gated_retrieval, plan_pilot, pilot_cost_report
    from rag_thesis.retrieval import exact_top_k, normalize_vectors
    from rag_thesis.runtime import IsolatedGenerator
    from rag_thesis.strategies import build_messages
    attempt = {'started_at': datetime.now(timezone.utc).isoformat(), 'hostname': platform.node(),
               'phase': 'pilot', 'run_dir': str(run_dir)}
    begin = time.perf_counter()
    isolated = None
    try:
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer
        for name in ('G1-gate-20261004.json',):
            gate = json.loads((root / 'diagnostics' / name).read_text())
            if gate['status'] != 'passed':
                raise ValueError('prerequisite_not_passed')
            for relative, expected in gate['evidence_sha256'].items():
                if file_sha256(root / relative) != expected:
                    raise ValueError('gate_evidence_changed:' + relative)
        verify_assets(root, json.loads((root / 'configs/assets.json').read_text()))
        for line in (root / 'requirements.lock.txt').read_text().splitlines():
            if not line or line.startswith('#'):
                continue
            name, expected = line.split('==')
            if importlib.metadata.version(name) != expected:
                raise ValueError('environment_version_changed:'+name)
        prepared, _ = read_bundle(root / 'data/prepared/v1')
        retrieved, retrieval_meta = load_gated_retrieval(root, retrieval_dir, gate_path)
        plan = plan_pilot(prepared['queries'], prepared['labels'], retrieved['eligible_ids'])
        # 원래 정답·유형을 모델 호출 경계로 넘기지 않습니다.
        docs = {d['doc_id']: Document(**d) for d in prepared['corpus']}
        queries = {q['query_id']: Query(**q) for q in prepared['queries'] if q['query_id'] in plan['query_ids']}
        hits = {r['query_id']: r for r in retrieved['retrievals'] if r['query_id'] in queries}
        del prepared, retrieved
        run_dir.mkdir(parents=True, exist_ok=True)
        event_dir = run_dir / 'events'
        event_dir.mkdir(exist_ok=True)
        code_files = sorted((root / 'src/rag_thesis').glob('*.py')) + [Path(__file__)]
        frozen = {'phase': 'pilot', 'code_commit': None,
                  'code_sha256': {str(p.relative_to(root)): file_sha256(p) for p in code_files},
                  'prompt_sha256': retrieval_meta['prompt_sha256'],
                  'environment_sha256': file_sha256(root / 'requirements.lock.txt'),
                  'assets_sha256': file_sha256(root / 'configs/assets.json'),
                  'G2_gate_sha256': file_sha256(gate_path),
                  'G2_gate_path': str(gate_path.relative_to(root)),
                  'prepared_manifest_sha256': file_sha256(root / 'data/prepared/v1/manifest.json'),
                  'retrieval_manifest_sha256': file_sha256(retrieval_dir / 'manifest.json'),
                  'retrieval_path': str(retrieval_dir.relative_to(root)),
                  'gpu': 'RTX 4000 Ada', 'bge_dtype': 'float32', 'qwen_dtype': 'bfloat16',
                  'batch_size': 1, 'do_sample': False, 'answer_max_new_tokens': 64,
                  'judge_max_new_tokens': 32, 'model_call_timeout_s': 300,
                  'warmup_stages_each_of_five_questions': ['answer', 'abstain', 'sufficiency']}
        planning = {'plan': plan, 'config': frozen}
        planning_path = run_dir / 'planning.json'
        if planning_path.exists():
            if json.loads(planning_path.read_text()) != planning:
                raise ValueError('frozen_pilot_planning_changed')
        else:
            write_json_new(planning_path, planning)
        measured_dir = run_dir / 'retrieval_measured'
        measured_dir.mkdir(exist_ok=True)
        pending = [q for q in plan['query_ids'] if not (measured_dir / (q+'.json')).exists()]
        if pending:
            configure_torch(torch)
            def no_recompute(texts):
                raise ValueError('missing_frozen_document_embedding')
            dv = embed_shards([(d.doc_id, d.text) for d in docs.values()], no_recompute,
                              root / 'data/embeddings/v1/documents', retrieval_meta['embedding_config'])
            doc_ids = list(docs)
            bge = SentenceTransformer(str(root / 'models/bge-m3'), device='cuda', local_files_only=True,
                trust_remote_code=False, model_kwargs={'dtype': torch.float32, 'weights_only': True,
                                                       'use_safetensors': False, 'attn_implementation': 'sdpa'})
            bge.eval()
            if next(bge.parameters()).dtype != torch.float32 or bge.max_seq_length != 8192:
                raise ValueError('unexpected_bge_dtype_or_length')
            def search(q):
                vector = normalize_vectors(bge.encode([q.question], batch_size=1, normalize_embeddings=True,
                    convert_to_numpy=True, show_progress_bar=False, prompt=''))[0]
                return exact_top_k(vector, dv, doc_ids)
            for qid in plan['warmup_query_ids']:
                search(queries[qid])
            write_json_new(event_dir / f'bge-warmup-{uuid4().hex}.json', {
                'query_ids': plan['warmup_query_ids'], 'calls': 5, 'excluded_from_research_latency': True})
            for qid in pending:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                measured = search(queries[qid])
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns()-start)/1_000_000
                expected = hits[qid]
                if ([d for d, _ in measured] != expected['document_ids']
                        or not np.allclose([s for _, s in measured], expected['scores'], rtol=0, atol=2e-6)):
                    raise ValueError('remeasured_retrieval_changed')
                write_json_new(measured_dir / (qid+'.json'), {
                    'query_id': qid, 'retrieval_ms': elapsed, 'document_ids': expected['document_ids'],
                    'scores': expected['scores'], 'remeasured_scores': [s for _, s in measured]})
            attempt['bge_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            del bge, dv
            gc.collect()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            attempt['after_bge_allocated_bytes'] = torch.cuda.memory_allocated()
            if attempt['after_bge_allocated_bytes'] >= 1024**2:
                raise ValueError('bge_release_failed')
        retrievals = {}
        for qid in plan['query_ids']:
            row = json.loads((measured_dir / (qid+'.json')).read_text())
            if row['query_id'] != qid or row['document_ids'] != hits[qid]['document_ids'] or row['scores'] != hits[qid]['scores']:
                raise ValueError('measured_retrieval_identity_changed')
            retrievals[qid] = Retrieval(qid, tuple(ScoredDocument(docs[d], s)
                                       for d, s in zip(row['document_ids'], row['scores'])), row['retrieval_ms'])
        frozen['retrieval_timing_sha256'] = {q: file_sha256(measured_dir / (q+'.json')) for q in plan['query_ids']}
        warmups = [{'query_id': q, 'stage': stage, 'messages': build_messages(queries[q], retrievals[q], stage),
                    'max_new_tokens': 32 if stage == 'sufficiency' else 64}
                   for q in plan['warmup_query_ids'] for stage in ('answer', 'abstain', 'sufficiency')]
        isolated = IsolatedGenerator(QwenFactory(str(root), warmups, str(event_dir)), startup_timeout_s=600)
        isolated.start()
        event_count = 0
        def persist_events():
            nonlocal event_count
            for event in isolated.events[event_count:]:
                write_json_new(event_dir / f'worker-{uuid4().hex}.json', event)
            event_count = len(isolated.events)
        persist_events()
        def generate(messages, max_new_tokens, timeout_s):
            try:
                return isolated(messages, max_new_tokens, timeout_s)
            finally:
                persist_events()
        result = execute_pilot(plan, queries, retrievals, generate, run_dir, frozen)
        costs = pilot_cost_report(result['predictions'])
        attempt.update(passed=costs['runtime_diagnostics_passed'], completed_predictions=len(result['predictions']),
                       run_config_id=result['run_config_id'], costs=costs,
                       final_evaluation_size_decided=False, prompts_frozen_for_main=False)
    except Exception:
        attempt.update(passed=False, error=traceback.format_exc())
        traceback.print_exc()
    finally:
        if isolated is not None:
            isolated.close()
    attempt['elapsed_seconds_including_preparation'] = time.perf_counter()-begin
    destination = root / 'diagnostics' / f'pilot-{uuid4().hex}.json'
    write_json_new(destination, attempt)
    print(json.dumps({'report': str(destination), **attempt}, ensure_ascii=False), flush=True)
    return 0 if attempt['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
