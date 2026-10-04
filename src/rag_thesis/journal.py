"""동일 실행 디렉터리의 종결 기록을 보존합니다. 오류 역시 재시도 대상이 아닙니다."""

from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

from .contracts import Prediction


def _validate(record: Prediction) -> None:
    if (not record.query_id or not record.run_config_id
            or record.strategy not in {'A', 'B', 'C', 'D'}
            or record.status not in {'answer', 'abstain', 'error'}):
        raise ValueError('invalid_prediction_identity_or_status')
    if (record.status == 'error') != (record.error_type is not None):
        raise ValueError('inconsistent_error_status')
    if record.status != 'answer' and record.answer_text:
        raise ValueError('nonanswer_has_answer_text')
    if set(record.timing_ms) != {'retrieval', 'judge', 'gate', 'answer'}:
        raise ValueError('invalid_timing_stages')
    if any(not isinstance(v, (int, float)) or isinstance(v, bool)
           or not math.isfinite(v) or v < 0 for v in record.timing_ms.values()):
        raise ValueError('invalid_timing')
    for counts in (record.input_tokens, record.output_tokens):
        if set(counts) != {'judge', 'answer'}:
            raise ValueError('invalid_token_stages')
        if any((v is None and record.status != 'error')
               or (v is not None and (type(v) is not int or v < 0)) for v in counts.values()):
            raise ValueError('invalid_token_counts')
    if (set(record.finish_reason) != {'judge', 'answer'}
            or any(v not in {'eos', 'not_called', 'max_tokens', 'timeout', 'runtime_error'}
                   for v in record.finish_reason.values())):
        raise ValueError('invalid_finish_reason')
    if record.gate_result is not None and type(record.gate_result) is not bool:
        raise ValueError('invalid_gate_result')


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('duplicate_json_key')
        value[key] = item
    return value


def _decode_complete(raw: bytes, run_config_id: str) -> dict[tuple[str, str], Prediction]:
    if raw and not raw.endswith(b'\n'):
        raise ValueError('incomplete_tail_requires_explicit_recovery')
    completed = {}
    for line in raw.splitlines():
        try:
            record = Prediction(**json.loads(line, object_pairs_hook=_unique_object))
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError('invalid_complete_prediction_line') from exc
        _validate(record)
        if record.run_config_id != run_config_id:
            raise ValueError('run_config_mismatch')
        key = record.query_id, record.strategy
        if key in completed:
            raise ValueError('duplicate_completed_prediction')
        completed[key] = record
    return completed


def load_completed(path, run_config_id: str) -> dict[tuple[str, str], Prediction]:
    path = Path(path)
    if not path.exists():
        return {}
    return _decode_complete(path.read_bytes(), run_config_id)


@contextmanager
def _locked(path: Path):
    with path.with_name(path.name + '.lock').open('a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def append_completed(path, prediction: Prediction) -> None:
    _validate(prediction)
    path = Path(path)
    raw = (json.dumps(asdict(prediction), ensure_ascii=False, allow_nan=False,
                      sort_keys=True) + '\n').encode('utf-8')
    with _locked(path):
        completed = load_completed(path, prediction.run_config_id)
        if (prediction.query_id, prediction.strategy) in completed:
            raise ValueError('completed_prediction_is_immutable')
        with path.open('ab') as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        _sync_directory(path.parent)


def recover_incomplete_tail(path, run_config_id: str) -> Path | None:
    """복구 요청 시에만 전체 원본 백업을 남기고 불완전 마지막 줄을 분리합니다."""
    path = Path(path)
    with _locked(path):
        original = path.read_bytes()
        if not original or original.endswith(b'\n'):
            _decode_complete(original, run_config_id)
            return None
        boundary = original.rfind(b'\n') + 1
        complete = original[:boundary]
        _decode_complete(complete, run_config_id)
        backup = path.with_name(path.name + '.backup.' + sha256(original).hexdigest())
        if backup.exists():
            if backup.read_bytes() != original:
                raise ValueError('recovery_backup_conflict')
        else:
            with backup.open('xb') as handle:
                handle.write(original)
                handle.flush()
                os.fsync(handle.fileno())
        _sync_directory(path.parent)
        descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.repair.', dir=path.parent)
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(complete)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
        return backup


def pending_tasks(query_ids: list[str], strategies: list[str], completed: dict
                  ) -> list[tuple[str, str]]:
    return [(query_id, strategy) for query_id in query_ids for strategy in strategies
            if (query_id, strategy) not in completed]
