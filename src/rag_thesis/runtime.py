"""모델과 분리한 프로세스 수명 관리. timeout 후 살아 있는 연산을 남기지 않습니다."""

import math
import multiprocessing as mp
from time import perf_counter_ns

from .contracts import GenerationResult


def detect_finish_reason(token_ids: list[int], eos_ids: set[int], max_new_tokens: int) -> str:
    if (type(max_new_tokens) is not int or max_new_tokens <= 0 or not eos_ids
            or len(token_ids) > max_new_tokens):
        raise ValueError('invalid_generation_boundaries')
    if token_ids and token_ids[-1] in eos_ids:
        return 'eos'
    if len(token_ids) == max_new_tokens:
        return 'max_tokens'
    return 'runtime_error'


def _worker_main(connection, factory):
    try:
        begin = perf_counter_ns()
        generator = factory()
        connection.send(('ready', (perf_counter_ns() - begin) / 1_000_000))
        while True:
            request = connection.recv()
            if request is None:
                return
            messages, max_new_tokens = request
            try:
                result = generator(messages, max_new_tokens)
                if not isinstance(result, GenerationResult):
                    raise TypeError('generator must return GenerationResult')
                connection.send(('result', result))
            except Exception as exc:
                connection.send(('error', f'{type(exc).__name__}: {exc}'))
                return
    except EOFError:
        return
    except Exception as exc:
        connection.send(('error', f'{type(exc).__name__}: {exc}'))
    finally:
        connection.close()


class IsolatedGenerator:
    """factory는 모델 적재와 고정 준비 실행을 마친 호출 가능 객체를 반환해야 합니다.

    모델 호출 내부의 장치 동기화·실측 시간은 실제 생성기 책임입니다.
    timeout/worker 오류에는 부모의 관측 경과 시간과 미확인 토큰 수 null을 남깁니다.
    events는 실행 스크립트가 영구 저장해야 하는 적재·재시작·오류 진단입니다.
    """

    def __init__(self, factory, startup_timeout_s: float = 600):
        self.factory = factory
        self.startup_timeout_s = startup_timeout_s
        self.context = mp.get_context('spawn')
        self.process = None
        self.connection = None
        self.events = []

    def start(self):
        if self.process is not None and self.process.is_alive():
            return
        self.close()
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_worker_main, args=(child, self.factory))
        self.connection, self.process = parent, process
        process.start()
        child.close()
        try:
            if not parent.poll(self.startup_timeout_s):
                raise RuntimeError('worker_startup_timeout')
            kind, value = parent.recv()
            if kind != 'ready':
                raise RuntimeError(f'worker_startup_failed: {value}')
        except Exception:
            self.close(graceful=False)
            raise
        self.events.append({'event': 'worker_ready', 'pid': process.pid, 'startup_ms': value})

    def __call__(self, messages, max_new_tokens, timeout_s=300) -> GenerationResult:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('invalid_timeout')
        self.start()
        begin = perf_counter_ns()
        try:
            self.connection.send((messages, max_new_tokens))
            if not self.connection.poll(timeout_s):
                return self._failed('timeout', 'model_call_timeout', begin)
            kind, value = self.connection.recv()
            if kind == 'result':
                return value
            return self._failed('runtime_error', str(value), begin)
        except (EOFError, BrokenPipeError, OSError) as exc:
            return self._failed('runtime_error', f'{type(exc).__name__}: {exc}', begin)

    def _failed(self, reason, detail, begin):
        elapsed_ms = (perf_counter_ns() - begin) / 1_000_000
        self.close(graceful=False)
        self.events.append({'event': reason, 'detail': detail, 'elapsed_ms': elapsed_ms})
        return GenerationResult('', reason, None, None, elapsed_ms, reason)

    def close(self, graceful=True):
        process = self.process
        if process is not None:
            if graceful and process.is_alive() and self.connection is not None:
                try:
                    self.connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
                # 정상 유휴 worker는 라이브러리의 종료 정리를 수행하게 합니다.
                # timeout/실패 경로는 기다리지 않고 바로 강제 종료합니다.
                process.join(timeout=5)
            if process.is_alive():
                process.terminate()
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
            if process.is_alive():
                raise RuntimeError('worker_cleanup_failed')
        if self.connection is not None:
            self.connection.close()
        self.process = None
        self.connection = None
