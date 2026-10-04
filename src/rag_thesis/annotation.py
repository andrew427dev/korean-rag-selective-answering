"""검수용 눈가림 내보내기·형식 검사. AI의 충분성 판정을 생성하지 않습니다."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from .contracts import Annotation
from .data import model_payload
from .text import normalize_answer


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    errors: tuple[str, ...]
    semantic_verification_performed: bool = False


@dataclass(frozen=True)
class QualityReport:
    passed: bool
    counts: dict[str, int]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class AnnotationManifest:
    review_dir: Path
    private_mapping_path: Path
    query_count: int
    sha256: dict[str, str]


def validate_annotations(rows: list[Annotation], expected_ids: list[str],
                         document_texts: dict[str, dict[str, str]]) -> ValidationReport:
    errors = []
    counts = Counter(row.annotation_id for row in rows)
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError('duplicate_expected_annotation_ids')
    if set(counts) != set(expected_ids):
        errors.append('annotation_id_set_mismatch')
    if any(count != 1 for count in counts.values()):
        errors.append('duplicate_annotation_id')
    for row in rows:
        prefix = row.annotation_id + ':'
        if row.evidence_label not in {'sufficient', 'insufficient', 'uncertain'}:
            errors.append(prefix + 'invalid_label')
        if not row.annotation_version.strip():
            errors.append(prefix + 'missing_annotation_version')
        try:
            if datetime.fromisoformat(row.annotated_at).utcoffset() is None:
                raise ValueError('timezone_required')
        except ValueError:
            errors.append(prefix + 'invalid_annotation_timestamp')
        documents = document_texts.get(row.annotation_id, {})
        span_ids = {span.doc_id for span in row.evidence_spans}
        if (set(row.evidence_doc_ids) != span_ids
                or not set(row.evidence_doc_ids).issubset(documents)):
            errors.append(prefix + 'inconsistent_evidence_document_ids')
        for span in row.evidence_spans:
            if not span.quote.strip() or span.quote not in documents.get(span.doc_id, ''):
                errors.append(prefix + 'evidence_quote_not_in_document')
        if row.evidence_label == 'sufficient':
            if not row.evidence_spans or not row.evidence_doc_ids:
                errors.append(prefix + 'missing_evidence')
            if not row.accepted_answers or any(not normalize_answer(a) for a in row.accepted_answers):
                errors.append(prefix + 'missing_or_empty_accepted_answer')
        else:
            if not row.reason.strip():
                errors.append(prefix + 'missing_reason')
            if row.accepted_answers:
                errors.append(prefix + 'non_sufficient_has_reference_answers')
    return ValidationReport(not errors, tuple(errors))


def annotation_quality(counts: dict[str, int]) -> QualityReport:
    if (set(counts) != {'sufficient', 'insufficient', 'uncertain'}
            or any(type(v) is not int or v < 0 for v in counts.values())):
        raise ValueError('invalid_annotation_counts')
    total = sum(counts.values())
    reasons = []
    if not total or counts['uncertain'] * 5 > total:
        reasons.append('uncertain_over_20_percent_or_empty')
    for label in ('sufficient', 'insufficient'):
        if counts[label] < 20:
            reasons.append(f'too_few_{label}')
    return QualityReport(not reasons, dict(counts), tuple(reasons))


def export_blinded(queries, retrievals, destination) -> AnnotationManifest:
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if len({q.query_id for q in queries}) != len(queries):
        raise ValueError('duplicate_export_query_id')
    items, private, markdown = [], {}, ['# 근거 검수표', '',
        '질문과 세 지문만으로 판정해 주세요. 답은 미리 채우지 않았습니다.',
        '별도 안내문을 읽고 충분/불충분/판단 유보 중 하나를 기록해 주세요.', '']
    for index, query in enumerate(queries, 1):
        retrieval = retrievals[query.query_id]
        payload = model_payload(query, retrieval)
        annotation_id = f'B-{index:04d}'
        documents = [{'document_id': f'document_{i}', 'text': text}
                     for i, text in enumerate(payload['documents'], 1)]
        items.append({'annotation_id': annotation_id, 'question': payload['question'],
                      'documents': documents})
        private[annotation_id] = {'query_id': query.query_id,
                                 'documents': {f'document_{i}': d.document.doc_id
                                               for i, d in enumerate(retrieval.documents, 1)}}
        markdown.extend([f'## {annotation_id}', '', f"질문: {payload['question']}", ''])
        for i, document in enumerate(documents, 1):
            markdown.extend([f'### 지문 {i}', '', document['text'], ''])
        markdown.extend(['### 직접 입력', '', '- 판정: ', '- 근거 지문 번호·원문 구절: ',
                         '- 허용 정답(충분일 때): ', '- 이유(불충분/판단 유보일 때): ',
                         '- 검수 시각·소요시간: ', '', '---', ''])
    destination.mkdir(mode=0o700)
    review = destination / 'review'
    private_dir = destination / 'private'
    review.mkdir(mode=0o700)
    private_dir.mkdir(mode=0o700)
    contents = {
        review / 'items.jsonl': ''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items),
        review / '검수표.md': '\n'.join(markdown),
        private_dir / 'id_map.json': json.dumps(private, ensure_ascii=False, indent=2) + '\n',
    }
    hashes = {}
    for path, content in contents.items():
        raw = content.encode('utf-8')
        with path.open('xb') as handle:
            handle.write(raw)
        path.chmod(0o600)
        hashes[str(path.relative_to(destination))] = sha256(raw).hexdigest()
    return AnnotationManifest(review, private_dir / 'id_map.json', len(items), hashes)
