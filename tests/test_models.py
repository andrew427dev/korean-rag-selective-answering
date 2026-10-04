"""실제 추론 호출 경계의 길이·종료·정밀도 계약을 합성 입력으로 검사합니다."""

from contextlib import nullcontext
import importlib
from types import SimpleNamespace
import unittest
import numpy as np


class Batch(dict):
    def to(self, device):
        if device != 'cuda':
            raise AssertionError('GPU 밖으로 입력이 이동했습니다')
        return self


class Tokenizer:
    pad_token_id = 0

    def __init__(self, length=4):
        self.length = length
        self.decoded = None

    def apply_chat_template(self, messages, **kwargs):
        if kwargs != {'tokenize': True, 'add_generation_prompt': True,
                      'return_dict': True, 'return_tensors': 'pt',
                      'padding': False, 'truncation': False}:
            raise AssertionError('입력 직렬화 또는 잘림 계약 위반')
        return Batch(input_ids=np.ones((1, self.length), dtype=np.int64),
                     attention_mask=np.ones((1, self.length), dtype=np.int64))

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if not skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError('출력 디코딩 계약 위반')
        self.decoded = ids
        return '서울'


class Model:
    config = SimpleNamespace(max_position_embeddings=262144)
    generation_config = SimpleNamespace(eos_token_id=[7, 9], pad_token_id=0)

    def __init__(self, generated=(5, 9)):
        self.generated, self.calls = generated, []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return np.concatenate((kwargs['input_ids'], np.array([self.generated])), axis=1)


class ModelBoundaryTests(unittest.TestCase):
    def setUp(self):
        try:
            self.subject = importlib.import_module('rag_thesis.models')
        except ModuleNotFoundError:
            self.fail('실제 모델 호출 어댑터 구현이 아직 없습니다')
        self.syncs = []
        self.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: self.syncs.append('sync')),
                                     inference_mode=nullcontext)

    def generator(self, model=None, tokenizer=None):
        return self.subject.QwenGenerator(model or Model(), tokenizer or Tokenizer(), self.torch)

    def test_generated_suffix_only_greedy_arguments_and_two_syncs(self):
        model, tokenizer = Model(), Tokenizer()
        result = self.generator(model, tokenizer)([{'role': 'user', 'content': '질문'}], 64)
        self.assertEqual((result.raw_output, result.input_tokens, result.output_tokens, result.finish_reason),
                         ('서울', 4, 2, 'eos'))
        self.assertEqual(tokenizer.decoded, [5, 9])
        self.assertEqual(self.syncs, ['sync', 'sync'])
        settings = model.calls[0]
        for key, value in {'do_sample': False, 'num_beams': 1, 'max_new_tokens': 64,
                           'use_cache': True, 'temperature': None, 'top_p': None,
                           'top_k': None, 'repetition_penalty': 1.0}.items():
            self.assertEqual(settings[key], value)
        self.assertNotIn('past_key_values', settings)
        self.assertGreaterEqual(result.elapsed_ms, 0)

    def test_eos_at_last_allowed_position_is_normal(self):
        result = self.generator()( [], 2)
        self.assertEqual(result.finish_reason, 'eos')

    def test_no_eos_at_limit_is_error_not_answer(self):
        result = self.generator(Model((5, 6)))([], 2)
        self.assertEqual((result.finish_reason, result.error_type), ('max_tokens', 'max_tokens'))

    def test_overlength_is_rejected_without_model_call(self):
        model = Model()
        with self.assertRaisesRegex(ValueError, 'input_budget'):
            self.generator(model, Tokenizer(16385))([], 64)
        self.assertEqual(model.calls, [])

    def test_exact_input_limit_is_not_truncated(self):
        model = Model()
        result = self.generator(model, Tokenizer(16384))([], 64)
        self.assertEqual(result.input_tokens, 16384)
        self.assertEqual(model.calls[0]['input_ids'].shape, (1, 16384))

    def test_context_window_reserves_output_space(self):
        model = Model()
        model.config = SimpleNamespace(max_position_embeddings=35)
        with self.assertRaisesRegex(ValueError, 'context_window'):
            self.generator(model)([], 32)
        self.assertEqual(model.calls, [])

    def test_backend_exception_is_not_hidden_as_abstention(self):
        model = Model()
        def broken(**kwargs):
            raise RuntimeError('synthetic OOM')
        model.generate = broken
        with self.assertRaisesRegex(RuntimeError, 'synthetic OOM'):
            self.generator(model)([], 64)


if __name__ == '__main__':
    unittest.main()
