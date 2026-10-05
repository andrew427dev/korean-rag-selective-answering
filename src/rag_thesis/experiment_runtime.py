"""학교 GPU에서만 사용하는 v2.3 모델 준비·검색 시간 측정 경계."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import platform
import re
from time import perf_counter_ns
from uuid import uuid4

import numpy as np

from .artifacts import file_sha256, read_bundle, write_json_new
from .contracts import Document, Query, Retrieval, ScoredDocument
from .embeddings import embed_shards
from .models import QwenGenerator
from .pilot import load_gated_retrieval
from .protocol_v23 import contained_path, _hash_matches, _object
from .retrieval import exact_top_k, normalize_vectors
from .runtime import IsolatedGenerator
from .strategies import build_messages

G2_PATH = 'diagnostics/G2-gate-v2-20261005.json'
G3_PATH = 'diagnostics/G3-gate-20261005.json'


def require_school_job(root):
    if (platform.system() != 'Linux' or not re.fullmatch(r'gpu\d+-pod-\d+', platform.node())
            or Path(root).resolve().parent.name != 'workspace'):
        raise ValueError('school_gpu_job_required: 학교 GPU Job과 workspace 경로가 필요합니다')


def configure_environment(root):
    for name, relative in {'TMPDIR': 'tmp', 'XDG_CACHE_HOME': 'cache', 'HF_HOME': 'cache/huggingface',
                           'TORCH_HOME': 'cache/torch', 'CUDA_CACHE_PATH': 'cache/cuda',
                           'TRITON_CACHE_DIR': 'cache/triton'}.items():
        os.environ[name] = str(Path(root) / relative)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '3'
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
                      HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')


def configure_torch(torch):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    if not torch.cuda.is_available() or 'RTX 4000 Ada' not in torch.cuda.get_device_name(0):
        raise ValueError('unexpected_gpu')


def load_runtime_inputs(root):
    root = Path(root)
    gate = _object(contained_path(root, Path(G3_PATH)))
    if gate.get('gate_id') != 'G3' or gate.get('status') != 'passed':
        raise ValueError('G3_required')
    hashes = gate.get('evidence_sha256', {})
    if (not hashes or len(gate.get('evidence_paths', [])) != len(hashes)
            or set(gate['evidence_paths']) != set(hashes)):
        raise ValueError('invalid_G3_evidence')
    for relative, digest in hashes.items():
        _hash_matches(contained_path(root, Path(relative)), digest)
    pilot_path = 'runs/pilot-v2/manifest.json'
    if pilot_path not in hashes:
        raise ValueError('G3_fixed_pilot_required')
    pilot = _object(contained_path(root, Path(pilot_path)))['plan']
    warmups = pilot['warmup_query_ids']
    if (len(warmups) != 5 or len(set(warmups)) != 5
            or warmups != sorted(pilot['query_ids'])[:5]):
        raise ValueError('invalid_G3_warmup')
    prepared, _ = read_bundle(contained_path(root, Path('data/prepared/v1')))
    retrieved, meta = load_gated_retrieval(root, contained_path(root, Path('data/retrieval/v2')),
                                         contained_path(root, Path(G2_PATH)))
    queries = {q['query_id']: Query(**q) for q in prepared['queries']}
    docs = {d['doc_id']: Document(**d) for d in prepared['corpus']}
    hits = {x['query_id']: x for x in retrieved['retrievals']}
    if (len(queries) != len(prepared['queries']) or len(docs) != len(prepared['corpus'])
            or len(hits) != len(retrieved['retrievals']) or not set(warmups).issubset(set(queries) & set(hits))):
        raise ValueError('runtime_input_identity_mismatch')
    paths = [G2_PATH, G3_PATH, pilot_path, 'data/prepared/v1/manifest.json', 'data/retrieval/v2/manifest.json']
    return {'queries': queries, 'documents': docs, 'hits': hits, 'warmup_ids': warmups,
            'retrieval_metadata': meta,
            'input_sha256': {p: file_sha256(contained_path(root, Path(p))) for p in paths}}


def _frozen_vectors(root, inputs):
    path = contained_path(root, Path('data/embeddings/v1/documents'))
    if not (path / 'identity.json').is_file():
        raise ValueError('missing_frozen_document_embedding')
    def forbidden(texts):
        raise ValueError('missing_frozen_document_embedding')
    return embed_shards([(d.doc_id, d.text) for d in inputs['documents'].values()], forbidden,
                        path, inputs['retrieval_metadata']['embedding_config'])


def _load_bge(root):
    import torch
    from sentence_transformers import SentenceTransformer
    configure_torch(torch)
    bge = SentenceTransformer(str(contained_path(root, Path('models/bge-m3'))), device='cuda',
                             local_files_only=True, trust_remote_code=False,
                             model_kwargs={'dtype': torch.float32, 'weights_only': True,
                                           'use_safetensors': False, 'attn_implementation': 'sdpa'})
    bge.eval()
    if next(bge.parameters()).dtype != torch.float32 or bge.max_seq_length != 8192:
        raise ValueError('unexpected_bge_dtype_or_length')
    return torch, bge


def checked_measurement(qid, measured, expected, elapsed_ms):
    if (expected['query_id'] != qid or len(expected['document_ids']) != 3
            or len(expected['scores']) != 3 or len(measured) != 3
            or [d for d, _ in measured] != expected['document_ids']
            or not np.allclose([s for _, s in measured], expected['scores'], rtol=0, atol=2e-6)):
        raise ValueError('remeasured_retrieval_changed')
    if isinstance(elapsed_ms, bool) or not math.isfinite(elapsed_ms) or elapsed_ms < 0:
        raise ValueError('invalid_retrieval_time')
    return {'query_id': qid, 'retrieval_ms': elapsed_ms, 'document_ids': expected['document_ids'],
            'scores': expected['scores'], 'remeasured_scores': [float(s) for _, s in measured]}


def cached_retrieval(inputs, qid, elapsed_ms=0.):
    hit = inputs['hits'][qid]
    return Retrieval(qid, tuple(ScoredDocument(inputs['documents'][d], s)
                               for d, s in zip(hit['document_ids'], hit['scores'])), elapsed_ms)


def measure_retrieval(root, query_ids, warmup_ids, destination):
    require_school_job(root)
    root = Path(root)
    destination = contained_path(root, Path(destination))
    inputs = load_runtime_inputs(root)
    if warmup_ids != inputs['warmup_ids']:
        raise ValueError('fixed_G3_warmup_changed')
    if (not query_ids or len(query_ids) != len(set(query_ids))
            or not set(query_ids).issubset(set(inputs['queries']) & set(inputs['hits']))):
        raise ValueError('invalid_measurement_ids')
    configure_environment(root)
    identity = {'query_ids': sorted(query_ids), 'warmup_ids': warmup_ids,
                'input_sha256': inputs['input_sha256'], 'scores_for_branching': 'frozen_not_remeasured',
                'dtype': 'float32', 'warmup_calls': 5, 'rtol': 0., 'atol': 2e-6}
    manifest_path = destination / 'manifest.json'
    if destination.exists():
        if not manifest_path.is_file() or _object(manifest_path) != identity:
            raise ValueError('retrieval_measurement_config_changed')
    else:
        destination.mkdir(parents=True)
        write_json_new(manifest_path, identity)
    paths = {q: contained_path(destination, Path(q + '.json')) for q in query_ids}
    pending = [q for q in query_ids if not paths[q].exists()]
    if pending:
        dv = _frozen_vectors(root, inputs)
        torch, bge = _load_bge(root)
        event = {'query_ids': warmup_ids, 'calls': 5, 'excluded_from_research_latency': True}
        try:
            def search(qid):
                vector = normalize_vectors(bge.encode([inputs['queries'][qid].question], batch_size=1,
                                           normalize_embeddings=True, convert_to_numpy=True,
                                           show_progress_bar=False, prompt=''))[0]
                return exact_top_k(vector, dv, list(inputs['documents']))
            for qid in warmup_ids:
                search(qid)
            for qid in pending:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                measured = search(qid)
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns() - start) / 1_000_000
                row = checked_measurement(qid, measured, inputs['hits'][qid], elapsed)
                write_json_new(paths[qid], row)
            event['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            event['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        finally:
            del bge, dv
            gc.collect()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            event['after_bge_allocated_bytes'] = torch.cuda.memory_allocated()
            write_json_new(destination / f'bge-warmup-{uuid4().hex}.json', event)
        if event['after_bge_allocated_bytes'] >= 1024**2:
            raise ValueError('bge_release_failed')
    result = {}
    for qid in query_ids:
        row, hit = _object(paths[qid]), inputs['hits'][qid]
        if row.get('query_id') != qid or row.get('document_ids') != hit['document_ids'] or row.get('scores') != hit['scores']:
            raise ValueError('measured_retrieval_identity_changed')
        checked_measurement(qid, list(zip(row['document_ids'], row['remeasured_scores'])), hit, row['retrieval_ms'])
        result[qid] = cached_retrieval(inputs, qid, row['retrieval_ms'])
    return result


class MeasuredQwen:
    def __init__(self, generator, event_dir, torch):
        self.generator, self.event_dir, self.torch = generator, Path(event_dir), torch

    def __call__(self, messages, max_new_tokens):
        result = self.generator(messages, max_new_tokens)
        write_json_new(self.event_dir / f'model-call-{uuid4().hex}.json', {
            'pid': os.getpid(), 'recorded_at': datetime.now(timezone.utc).isoformat(),
            'max_new_tokens': max_new_tokens, 'finish_reason': result.finish_reason,
            'input_tokens': result.input_tokens, 'output_tokens': result.output_tokens,
            'elapsed_ms': result.elapsed_ms,
            'process_peak_allocated_bytes': self.torch.cuda.max_memory_allocated(),
            'process_peak_reserved_bytes': self.torch.cuda.max_memory_reserved()})
        return result


@dataclass
class QwenFactory:
    root: str
    warmups: list
    event_dir: str

    def __call__(self):
        require_school_job(self.root)
        configure_environment(Path(self.root))
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        configure_torch(torch)
        path = str(contained_path(Path(self.root), Path('models/qwen3-4b-instruct-2507')))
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
        return MeasuredQwen(generator, self.event_dir, torch)


def make_generator(root, warmup_queries, warmup_retrievals, event_dir):
    require_school_job(root)
    root, event_dir = Path(root), contained_path(Path(root), Path(event_dir))
    inputs = load_runtime_inputs(root)
    ids = inputs['warmup_ids']
    if set(warmup_queries) != set(ids) or set(warmup_retrievals) != set(ids):
        raise ValueError('fixed_G3_warmup_changed')
    for qid in ids:
        if (warmup_queries[qid] != inputs['queries'][qid]
                or warmup_retrievals[qid].query_id != qid
                or warmup_retrievals[qid].documents != cached_retrieval(inputs, qid).documents):
            raise ValueError('fixed_G3_warmup_input_changed')
    warmups = [{'query_id': q, 'stage': stage, 'messages': build_messages(warmup_queries[q], warmup_retrievals[q], stage),
                'max_new_tokens': 32 if stage == 'sufficiency' else 64}
               for q in ids for stage in ('answer', 'abstain', 'sufficiency')]
    event_dir.mkdir(parents=True, exist_ok=True)
    return IsolatedGenerator(QwenFactory(str(root), warmups, str(event_dir)), startup_timeout_s=600)
