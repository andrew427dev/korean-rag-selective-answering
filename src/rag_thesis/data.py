"""고정 코퍼스·표집·입력 경계. 원래 정답 메타데이터는 모델과 분리합니다."""

from dataclasses import dataclass
from hashlib import sha256
import unicodedata

import numpy as np

from .contracts import Candidate, Document, Query, Retrieval


@dataclass(frozen=True)
class SourcePassage:
    split: str
    query_id: str
    original_text: str


@dataclass(frozen=True)
class CorpusDocument:
    document: Document
    normalized_text: str
    sources: tuple[SourcePassage, ...]


def normalize_document(text: str) -> str:
    """NFC 후 줄바꿈을 포함한 공백열을 ASCII 공백 하나로 통일합니다."""
    return ' '.join(unicodedata.normalize('NFC', text).split())


def document_id(text: str) -> str:
    normalized = normalize_document(text)
    if not normalized:
        raise ValueError('empty_document')
    return sha256(normalized.encode('utf-8')).hexdigest()


def build_corpus(passages: list[SourcePassage]) -> list[CorpusDocument]:
    groups: dict[str, list[SourcePassage]] = {}
    seen = set()
    for passage in passages:
        if passage.split not in {'train', 'validation'}:
            raise ValueError('unknown_split')
        if not passage.query_id or passage.query_id in seen:
            raise ValueError('empty_or_duplicate_query_id')
        seen.add(passage.query_id)
        groups.setdefault(document_id(passage.original_text), []).append(passage)
    result = []
    for doc_id, sources in sorted(groups.items()):
        ordered = tuple(sorted(sources, key=lambda s: (s.split, s.query_id)))
        normalized = normalize_document(ordered[0].original_text)
        if any(normalize_document(s.original_text) != normalized for s in ordered):
            raise ValueError('document_hash_collision')
        result.append(CorpusDocument(Document(doc_id, ordered[0].original_text),
                                     normalized, ordered))
    return result


def _validate_candidates(candidates: list[Candidate]) -> None:
    seen = set()
    for candidate in candidates:
        query = candidate.query
        if (not query.query_id or query.query_id in seen or not query.source_doc_id
                or not normalize_document(query.question)):
            raise ValueError('invalid_or_duplicate_query')
        if type(candidate.is_impossible) is not bool:
            raise ValueError('nonboolean_is_impossible')
        seen.add(query.query_id)


def exclude_validation_overlap(train: list[Candidate], validation: list[Candidate]
                               ) -> tuple[list[Candidate], dict[str, tuple[str, ...]]]:
    _validate_candidates(train + validation)
    sources = {c.query.source_doc_id for c in validation}
    questions = {normalize_document(c.query.question) for c in validation}
    kept, excluded = [], {}
    for candidate in sorted(train, key=lambda c: c.query.query_id):
        reasons = []
        if candidate.query.source_doc_id in sources:
            reasons.append('validation_source_overlap')
        if normalize_document(candidate.query.question) in questions:
            reasons.append('validation_question_overlap')
        if reasons:
            excluded[candidate.query.query_id] = tuple(reasons)
        else:
            kept.append(candidate)
    return kept, excluded


def sample_ids(candidates: list[Candidate], counts: dict[bool, int], seed: int,
               excluded_source_ids: set[str]) -> list[str]:
    _validate_candidates(candidates)
    if (set(counts) != {False, True} or any(type(k) is not bool for k in counts)
            or any(type(v) is not int or v < 0 for v in counts.values())):
        raise ValueError('invalid_stratum_counts')
    rng = np.random.Generator(np.random.PCG64(seed))
    chosen = []
    for label in (False, True):
        eligible = sorted(c.query.query_id for c in candidates
                          if c.is_impossible == label
                          and c.query.source_doc_id not in excluded_source_ids)
        count = counts[label]
        if len(eligible) < count:
            raise ValueError(f'insufficient_candidates:{label}:{len(eligible)}<{count}')
        indices = rng.choice(len(eligible), size=count, replace=False)
        chosen.extend(eligible[int(i)] for i in indices)
    return sorted(chosen)


def _positive_int(value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError('expected_positive_integer_token_count')


def embedding_length_is_eligible(token_count: int) -> bool:
    _positive_int(token_count)
    return token_count <= 8192


def query_exclusion_reasons(bge_query_tokens: int, source_doc_eligible: bool,
                            strategy_input_tokens: dict[str, int], max_context_tokens: int
                            ) -> tuple[str, ...]:
    if type(source_doc_eligible) is not bool:
        raise ValueError('invalid_source_eligibility')
    reasons = []
    if not embedding_length_is_eligible(bge_query_tokens):
        reasons.append('bge_query_too_long')
    if not source_doc_eligible:
        reasons.append('source_document_excluded')
    return tuple(reasons) + generation_exclusion_reasons(strategy_input_tokens, max_context_tokens)


def generation_exclusion_reasons(strategy_input_tokens: dict[str, int], max_context_tokens: int
                                 ) -> tuple[str, ...]:
    """BGE 길이 적격성 검사 후 검색한 문맥에 생성 입력 예산을 적용합니다."""
    keys = ('A', 'B', 'C', 'D_gate', 'D_answer')
    if set(strategy_input_tokens) != set(keys):
        raise ValueError('incomplete_strategy_length_check')
    _positive_int(max_context_tokens)
    for value in strategy_input_tokens.values():
        _positive_int(value)
    reasons = []
    reasons.extend(f'generation_input_too_long:{key}' for key in keys
                   if strategy_input_tokens[key] > 16384)
    if max(strategy_input_tokens.values()) + 64 > max_context_tokens:
        reasons.append('insufficient_context_reserve')
    return tuple(reasons)


def model_payload(query: Query, retrieval: Retrieval) -> dict[str, object]:
    documents = retrieval.documents
    if (retrieval.query_id != query.query_id or len(documents) != 3
            or len({d.document.doc_id for d in documents}) != 3):
        raise ValueError('invalid_retrieval_identity_or_top_k')
    return {'question': query.question,
            'documents': [d.document.text for d in documents]}
