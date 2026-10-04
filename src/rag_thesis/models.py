"""모델 자체와 분리하여 검증할 수 있는 Qwen 생성 호출 경계입니다."""

from time import perf_counter_ns

from .contracts import GenerationResult
from .runtime import detect_finish_reason


class QwenGenerator:
    def __init__(self, model, tokenizer, torch_module):
        self.model, self.tokenizer, self.torch = model, tokenizer, torch_module
        configured = model.generation_config.eos_token_id
        self.eos_ids = {configured} if type(configured) is int else set(configured)
        if not self.eos_ids or any(type(value) is not int for value in self.eos_ids):
            raise ValueError('missing_eos_configuration')
        self.pad_id = model.generation_config.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            raise ValueError('missing_pad_configuration')

    def __call__(self, messages, max_new_tokens):
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 64:
            raise ValueError('invalid_output_budget')
        self.torch.cuda.synchronize()
        begin = perf_counter_ns()
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors='pt', padding=False, truncation=False)
        input_tokens = inputs['input_ids'].shape[1]
        if not 1 <= input_tokens <= 16384:
            raise ValueError('input_budget_exceeded')
        if input_tokens + max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError('context_window_exceeded')
        inputs = inputs.to('cuda')
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                eos_token_id=sorted(self.eos_ids), pad_token_id=self.pad_id,
                use_cache=True, return_dict_in_generate=False)
        generated = outputs[0, input_tokens:].tolist()
        raw = self.tokenizer.decode(generated, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
        self.torch.cuda.synchronize()
        elapsed_ms = (perf_counter_ns() - begin) / 1_000_000
        reason = detect_finish_reason(generated, self.eos_ids, max_new_tokens)
        return GenerationResult(raw, reason, input_tokens, len(generated), elapsed_ms,
                                None if reason == 'eos' else reason)
