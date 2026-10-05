import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import subprocess
import sys

import numpy as np

from rag_thesis.contracts import Document, GenerationResult, Query, Retrieval, ScoredDocument


class ExperimentRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.subject = importlib.import_module('rag_thesis.experiment_runtime')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.warmups = ['w1', 'w2', 'w3', 'w4', 'w5']
        self.queries = {q: Query(q, '질문 ' + q, 'source-' + q) for q in self.warmups + ['q']}
        self.docs = {str(i): Document(str(i), '지문 ' + str(i)) for i in range(3)}
        self.hits = {q: {'query_id': q, 'document_ids': list(self.docs), 'scores': [.9, .8, .7]} for q in self.queries}
        self.inputs = {'queries': self.queries, 'documents': self.docs, 'hits': self.hits,
                       'warmup_ids': self.warmups, 'retrieval_metadata': {'embedding_config': {}},
                       'input_sha256': {'frozen': 'a' * 64}}

    def fake_torch(self):
        cuda = SimpleNamespace(synchronize=Mock(), max_memory_allocated=lambda: 100,
                               max_memory_reserved=lambda: 200, memory_allocated=lambda: 0,
                               empty_cache=Mock(), is_available=lambda: True,
                               get_device_name=lambda _: 'NVIDIA RTX 4000 Ada Generation')
        return SimpleNamespace(cuda=cuda, float32='float32', bfloat16='bfloat16',
                               set_num_threads=Mock(), set_float32_matmul_precision=Mock(),
                               manual_seed=Mock(), _C=SimpleNamespace(_cuda_clearCublasWorkspaces=Mock()),
                               backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
                                                        cudnn=SimpleNamespace(allow_tf32=True)))

    def test_mac_and_login_host_refused_before_files_or_model_import(self):
        for system, host in [('Darwin', 'Mac'), ('Linux', 'cscloud-master')]:
            with patch.object(self.subject.platform, 'system', return_value=system), patch.object(self.subject.platform, 'node', return_value=host):
                with self.assertRaisesRegex(ValueError, 'school_gpu_job_required'):
                    self.subject.measure_retrieval(self.root, ['q'], self.warmups, self.root / 'measure')
                with self.assertRaisesRegex(ValueError, 'school_gpu_job_required'):
                    self.subject.make_generator(self.root, {}, {}, self.root / 'events')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cpu_and_offline_caches_and_fp32_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.subject.configure_environment(self.root)
            self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
            self.assertEqual(os.environ['TRANSFORMERS_OFFLINE'], '1')
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '3')
            self.assertEqual(os.environ['HF_HOME'], str(self.root / 'cache/huggingface'))
            self.assertTrue(all(str(self.root) in os.environ[x] for x in ('TMPDIR', 'TORCH_HOME', 'TRITON_CACHE_DIR')))
        torch = self.fake_torch()
        self.subject.configure_torch(torch)
        torch.set_num_threads.assert_called_once_with(3)
        torch.set_float32_matmul_precision.assert_called_once_with('highest')
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)

    def test_cli_sets_cpu_environment_before_first_numpy_import(self):
        source = Path(__file__).resolve().parents[1]
        bootstrap = """
import builtins, json, os, platform, runpy, sys
names = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
for name in names:
    os.environ.pop(name, None)
platform.system = lambda: 'Linux'
platform.node = lambda: 'gpu1-pod-1'
original = builtins.__import__
class ImportObserved(Exception):
    pass
def inspect_import(name, *args, **kwargs):
    if name == 'numpy':
        print(json.dumps({key: os.environ.get(key) for key in names}))
        raise ImportObserved()
    return original(name, *args, **kwargs)
builtins.__import__ = inspect_import
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
except ImportObserved:
    pass
"""
        root = self.root / 'workspace/rag'
        root.mkdir(parents=True)
        commands = [
            [str(source / 'scripts/run_experiment.py'), '--phase', 'calibration',
             '--g2-gate', 'none', '--g3-gate', 'none'],
            [str(source / 'scripts/analyze_experiment.py'), 'calibrate'],
        ]
        for command in commands:
            run = subprocess.run([sys.executable, '-c', bootstrap, *command, '--root', str(root),
                                  '--run-dir', str(root / 'run'), '--approval', 'none'],
                                 capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': str(source / 'src')})
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout), {key: '3' for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')})
        self.assertEqual(list(root.iterdir()), [])

    def test_top3_comparison_tolerates_only_roundoff_and_keeps_frozen_scores(self):
        measured = [('0', .9000001), ('1', .8000001), ('2', .7000001)]
        row = self.subject.checked_measurement('q', measured, self.hits['q'], 1.2)
        self.assertEqual(row['scores'], [.9, .8, .7])
        self.assertNotEqual(row['scores'], row['remeasured_scores'])
        for bad in [measured[::-1], [('0', .90001), *measured[1:]]]:
            with self.assertRaisesRegex(ValueError, 'remeasured_retrieval_changed'):
                self.subject.checked_measurement('q', bad, self.hits['q'], 1.2)
        with self.assertRaises(ValueError):
            self.subject.checked_measurement('q', measured, self.hits['q'], float('nan'))

    def test_measurement_warmups_synchronization_cache_and_model_boundary_cleanup(self):
        torch = self.fake_torch()
        model = Mock()
        model.encode.return_value = np.asarray([[1., 0.]], dtype=np.float32)
        with patch.object(self.subject, 'require_school_job'), patch.object(self.subject, 'load_runtime_inputs', return_value=self.inputs), patch.object(self.subject, '_load_bge', return_value=(torch, model)), patch.object(self.subject, '_frozen_vectors', return_value=np.asarray([[1., 0.]], dtype=np.float32)), patch.object(self.subject, 'exact_top_k', return_value=[('0', .9000001), ('1', .8), ('2', .7)]):
            result = self.subject.measure_retrieval(self.root, ['q'], self.warmups, self.root / 'measure')
            self.assertEqual(model.encode.call_count, 6)
            self.assertEqual(torch.cuda.synchronize.call_count, 2)
            torch.cuda.empty_cache.assert_called_once()
            torch._C._cuda_clearCublasWorkspaces.assert_called_once()
            self.assertEqual([d.score for d in result['q'].documents], [.9, .8, .7])
            before = (self.root / 'measure/q.json').read_bytes()
            self.subject.measure_retrieval(self.root, ['q'], self.warmups, self.root / 'measure')
            self.assertEqual(model.encode.call_count, 6)
            self.assertEqual((self.root / 'measure/q.json').read_bytes(), before)
            with self.assertRaisesRegex(ValueError, 'warmup'):
                self.subject.measure_retrieval(self.root, ['q'], ['q', *self.warmups[1:]], self.root / 'other')
            self.assertFalse((self.root / 'other').exists())
            changed = json.loads(before)
            changed['scores'][0] = .91
            (self.root / 'measure/q.json').write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'measured_retrieval_identity_changed'):
                self.subject.measure_retrieval(self.root, ['q'], self.warmups, self.root / 'measure')

    def test_generator_uses_same_g3_five_and_fifteen_calls_on_every_reload(self):
        queries = {q: self.queries[q] for q in self.warmups}
        retrievals = {q: Retrieval(q, tuple(ScoredDocument(self.docs[d], s) for d, s in zip(self.hits[q]['document_ids'], self.hits[q]['scores'])), 0.) for q in self.warmups}
        with patch.object(self.subject, 'require_school_job'), patch.object(self.subject, 'load_runtime_inputs', return_value=self.inputs):
            generator = self.subject.make_generator(self.root, queries, retrievals, self.root / 'events')
            factory = generator.factory
            self.assertEqual(len(factory.warmups), 15)
            self.assertEqual([x['query_id'] for x in factory.warmups], [q for q in self.warmups for _ in range(3)])
            self.assertEqual([x['max_new_tokens'] for x in factory.warmups], [64, 64, 32] * 5)
            for item in factory.warmups:
                self.assertNotIn('source-', json.dumps(item['messages']))
            with self.assertRaisesRegex(ValueError, 'warmup'):
                self.subject.make_generator(self.root, {'q': self.queries['q']}, {}, self.root / 'bad')
            self.assertFalse((self.root / 'bad').exists())
        torch = self.fake_torch()
        model = Mock()
        model.to.return_value = model
        model.eval.return_value = model
        model.parameters.side_effect = lambda: iter([SimpleNamespace(dtype='bfloat16')])
        auto_model, auto_tokenizer = Mock(), Mock()
        auto_model.from_pretrained.return_value = model
        generated = Mock(return_value=GenerationResult('답', 'eos', 10, 1, 20.))
        with patch.object(self.subject, 'require_school_job'), patch.dict('sys.modules', {'torch': torch, 'transformers': SimpleNamespace(AutoModelForCausalLM=auto_model, AutoTokenizer=auto_tokenizer)}), patch.object(self.subject, 'QwenGenerator', return_value=generated):
            for _ in range(2):
                loaded = factory()
                self.assertEqual(len(list((self.root / 'events').glob('warmup-*.json'))), generated.call_count // 15)
            self.assertEqual(generated.call_count, 30)
            kwargs = auto_model.from_pretrained.call_args.kwargs
            self.assertEqual(kwargs['dtype'], 'bfloat16')
            self.assertEqual(kwargs['attn_implementation'], 'sdpa')
            self.assertIs(kwargs['local_files_only'], True)
            self.assertIs(kwargs['trust_remote_code'], False)
            loaded([], 64)
            self.assertEqual(len(list((self.root / 'events').glob('model-call-*.json'))), 1)
            torch.cuda.empty_cache.assert_not_called()


if __name__ == '__main__':
    unittest.main()
