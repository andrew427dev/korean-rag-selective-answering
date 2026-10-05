"""v2.3 평가 전용 계약. 원래 정답은 모델 입력 자료형에 추가하지 않는다."""
from dataclasses import dataclass
from datetime import datetime
import math
from numbers import Real
from types import MappingProxyType
from typing import Mapping

from .contracts import Annotation, Prediction, Query
from .text import normalize_answer


def nonempty(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'invalid_{name}')


def finite_number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'invalid_{name}')
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f'invalid_{name}')


def aware_datetime(value):
    nonempty(value, 'timestamp')
    try:
        result = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError('invalid_timestamp') from error
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError('timezone_required')
    return result


def validate_prediction(prediction, query_id, strategy):
    if not isinstance(prediction, Prediction):
        raise ValueError('invalid_prediction')
    if prediction.query_id != query_id or prediction.strategy != strategy:
        raise ValueError('prediction_identity_mismatch')
    if strategy not in ('A', 'B', 'C', 'D') or prediction.status not in ('answer', 'abstain', 'error'):
        raise ValueError('invalid_prediction_state')
    nonempty(prediction.run_config_id, 'run_config_id')
    if not isinstance(prediction.answer_text, str):
        raise ValueError('invalid_answer')


@dataclass(frozen=True)
class OriginalLabel:
    split: str
    is_impossible: bool
    references: tuple[str, ...]

    def __post_init__(self):
        if self.split not in ('train', 'validation') or type(self.is_impossible) is not bool:
            raise ValueError('invalid_original_label')
        if not isinstance(self.references, tuple) or any(not isinstance(x, str) for x in self.references):
            raise ValueError('invalid_references')
        if not self.is_impossible and (not self.references or any(not normalize_answer(x) for x in self.references)):
            raise ValueError('answerable_reference_required')
        if self.is_impossible and any(normalize_answer(x) for x in self.references):
            raise ValueError('impossible_reference_must_be_empty')


@dataclass(frozen=True)
class CalibrationRow:
    query_id: str
    source_doc_id: str
    original: OriginalLabel
    score: float
    prediction: Prediction

    def __post_init__(self):
        nonempty(self.query_id, 'query_id')
        nonempty(self.source_doc_id, 'source_doc_id')
        if not isinstance(self.original, OriginalLabel) or self.original.split != 'train':
            raise ValueError('calibration_requires_train')
        finite_number(self.score, 'score', -1.000001, 1.000001)
        validate_prediction(self.prediction, self.query_id, 'A')


@dataclass(frozen=True)
class EvaluationRow:
    query: Query
    original: OriginalLabel
    predictions: Mapping[str, Prediction]
    annotation: Annotation | None

    def __post_init__(self):
        if not isinstance(self.query, Query) or not isinstance(self.original, OriginalLabel):
            raise ValueError('invalid_evaluation_row')
        nonempty(self.query.query_id, 'query_id')
        nonempty(self.query.source_doc_id, 'source_doc_id')
        if not isinstance(self.predictions, Mapping) or not self.predictions:
            raise ValueError('predictions_required')
        for strategy, prediction in self.predictions.items():
            validate_prediction(prediction, self.query.query_id, strategy)
        if len({p.run_config_id for p in self.predictions.values()}) != 1:
            raise ValueError('mixed_run_config')
        if self.annotation is not None and not isinstance(self.annotation, Annotation):
            raise ValueError('invalid_annotation')
        object.__setattr__(self, 'predictions', MappingProxyType(dict(self.predictions)))


@dataclass(frozen=True)
class ReviewEvent:
    event_id: str
    annotation_id: str
    kind: str
    active_minutes: float
    recorded_at: str

    def __post_init__(self):
        nonempty(self.event_id, 'event_id')
        nonempty(self.annotation_id, 'annotation_id')
        if self.kind not in ('first', 'repeat', 'resolution', 'results'):
            raise ValueError('invalid_review_kind')
        finite_number(self.active_minutes, 'active_minutes', 0)
        aware_datetime(self.recorded_at)
