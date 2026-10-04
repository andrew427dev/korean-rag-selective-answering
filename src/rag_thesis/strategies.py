"""전략 C와 D의 실패를 정상 보류로 숨기지 않는 순수 분기 로직."""

import json
import math
from pathlib import Path
from time import perf_counter_ns

from .contracts import GenerationResult, Prediction, Query, Retrieval
from .data import model_payload
from .text import classify_answer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'중복 JSON 키: {key}')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f'JSON 표준 밖 숫자: {value}')


def parse_sufficiency(raw: str) -> bool:
    """sufficient 키 하나와 실제 JSON boolean만 수용합니다."""
    parsed = json.loads(raw.strip(), object_pairs_hook=_unique_object,
                        parse_constant=_reject_constant)
    if not isinstance(parsed, dict) or set(parsed) != {'sufficient'}:
        raise ValueError('충분성 판정에는 sufficient 키 하나만 허용됩니다')
    if type(parsed['sufficient']) is not bool:
        raise ValueError('sufficient는 JSON boolean이어야 합니다')
    return parsed['sufficient']


def should_abstain(score: float, tau: float) -> bool:
    """검색 점수가 임계값 미만인 경우에만 보류합니다."""
    if not math.isfinite(score) or not math.isfinite(tau):
        raise ValueError('검색 점수와 임계값은 유한한 수여야 합니다')
    return score < tau


def build_messages(query: Query, retrieval: Retrieval, stage: str) -> list[dict[str, str]]:
    if stage not in {'answer', 'abstain', 'sufficiency'}:
        raise ValueError('unknown_prompt_stage')
    payload = model_payload(query, retrieval)
    root = Path(__file__).resolve().parents[2] / 'prompts'
    system = (root / 'system.txt').read_text(encoding='utf-8').strip()
    instruction = (root / f'{stage}.txt').read_text(encoding='utf-8').strip()
    parts = [f"[질문]\n{payload['question']}"]
    parts.extend(f'[문서 {i}]\n{text}' for i, text in enumerate(payload['documents'], 1))
    parts.append(f'[작업]\n{instruction}')
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': '\n\n'.join(parts)}]


def _failure_reason(result: GenerationResult) -> str | None:
    if result.finish_reason in {'max_tokens', 'timeout', 'runtime_error'}:
        return result.finish_reason
    if result.finish_reason != 'eos':
        raise ValueError('unknown_finish_reason')
    if result.error_type is not None:
        raise ValueError('inconsistent_generation_error')
    return None if result.raw_output.strip() else 'empty_output'


def run_strategy(query: Query, retrieval: Retrieval, strategy: str, tau: float,
                 generator, *, run_config_id: str, timeout_s: int = 300) -> Prediction:
    """실제 호출은 generator가 담당합니다. 오류를 재시도·정상 보류로 바꾸지 않습니다."""
    if strategy not in {'A', 'B', 'C', 'D'} or not run_config_id:
        raise ValueError('invalid_strategy_or_config_id')
    model_payload(query, retrieval)
    if not all(math.isfinite(d.score) for d in retrieval.documents):
        raise ValueError('nonfinite_retrieval_score')
    if strategy == 'C' and not math.isfinite(tau):
        raise ValueError('nonfinite_threshold')
    timing = {'retrieval': retrieval.retrieval_ms, 'judge': 0.0, 'gate': 0.0, 'answer': 0.0}
    input_tokens = {'judge': 0, 'answer': 0}
    output_tokens = {'judge': 0, 'answer': 0}
    finishes = {'judge': 'not_called', 'answer': 'not_called'}
    raw_gate, gate_result = '', None

    def record(stage, result):
        timing[stage] = result.elapsed_ms
        input_tokens[stage] = result.input_tokens
        output_tokens[stage] = result.output_tokens
        finishes[stage] = result.finish_reason

    def prediction(status, answer='', raw='', error=None):
        return Prediction(query.query_id, strategy, run_config_id, status, answer, raw,
                          raw_gate, gate_result, timing, input_tokens, output_tokens,
                          finishes, error)

    if strategy == 'C':
        begin = perf_counter_ns()
        rejected = should_abstain(retrieval.documents[0].score, tau)
        timing['gate'] = (perf_counter_ns() - begin) / 1_000_000
        if rejected:
            return prediction('abstain', raw='ABSTAIN')
    elif strategy == 'D':
        result = generator(build_messages(query, retrieval, 'sufficiency'),
                           max_new_tokens=32, timeout_s=timeout_s)
        record('judge', result)
        raw_gate = result.raw_output
        error = _failure_reason(result)
        if error:
            return prediction('error', error=error)
        begin = perf_counter_ns()
        try:
            gate_result = parse_sufficiency(raw_gate)
        except ValueError:
            timing['gate'] = (perf_counter_ns() - begin) / 1_000_000
            return prediction('error', error='invalid_gate_json')
        timing['gate'] = (perf_counter_ns() - begin) / 1_000_000
        if not gate_result:
            return prediction('abstain', raw='ABSTAIN')

    stage = 'abstain' if strategy == 'B' else 'answer'
    result = generator(build_messages(query, retrieval, stage),
                       max_new_tokens=64, timeout_s=timeout_s)
    record('answer', result)
    error = _failure_reason(result)
    if error:
        return prediction('error', raw=result.raw_output, error=error)
    status, answer = classify_answer(result.raw_output, result.finish_reason)
    return prediction(status, answer, result.raw_output)
