"""계층 간 자료형. 실제 내용/누출/동결 검사는 각 입출력 경계에서 수행합니다."""

from dataclasses import dataclass
from typing import Literal


Status = Literal['answer', 'abstain', 'error']
EvidenceLabel = Literal['sufficient', 'insufficient', 'uncertain']
Strategy = Literal['A', 'B', 'C', 'D']


@dataclass(frozen=True)
class Query:
    query_id: str
    question: str
    source_doc_id: str


@dataclass(frozen=True)
class Candidate:
    """표집용 메타데이터이며 모델 입력으로 직접 직렬화하지 않습니다."""
    query: Query
    is_impossible: bool


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class ScoredDocument:
    document: Document
    score: float


@dataclass(frozen=True)
class Retrieval:
    query_id: str
    documents: tuple[ScoredDocument, ...]
    retrieval_ms: float


@dataclass(frozen=True)
class GenerationResult:
    raw_output: str
    finish_reason: str
    input_tokens: int | None
    output_tokens: int | None
    elapsed_ms: float
    error_type: str | None = None


@dataclass(frozen=True)
class Prediction:
    query_id: str
    strategy: Strategy
    run_config_id: str
    status: Status
    answer_text: str
    raw_output: str
    raw_gate_output: str
    gate_result: bool | None
    timing_ms: dict[str, float]
    input_tokens: dict[str, int | None]
    output_tokens: dict[str, int | None]
    finish_reason: dict[str, str]
    error_type: str | None


@dataclass(frozen=True)
class EvidenceSpan:
    doc_id: str
    quote: str


@dataclass(frozen=True)
class Annotation:
    annotation_id: str
    evidence_label: EvidenceLabel
    evidence_doc_ids: tuple[str, ...]
    evidence_spans: tuple[EvidenceSpan, ...]
    accepted_answers: tuple[str, ...]
    reason: str
    annotated_at: str
    annotation_version: str
