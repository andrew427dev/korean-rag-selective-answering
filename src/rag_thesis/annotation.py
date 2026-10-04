"""검수용 눈가림 내보내기·형식 검사. AI의 충분성 판정을 생성하지 않습니다."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .artifacts import file_sha256, write_json_new
from .contracts import Annotation, Candidate, Document, Query, Retrieval, ScoredDocument
from .data import model_payload, sample_ids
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


def plan_calibration(queries, labels, eligible_ids, pilot_plan):
    qmap = {q['query_id']: q for q in queries}
    lmap = {r['query_id']: r for r in labels}
    eligible = {r['query_id'] for r in eligible_ids}
    if (len(qmap) != len(queries) or len(lmap) != len(labels)
            or len(eligible) != len(eligible_ids) or not eligible <= set(qmap)
            or not set(qmap) <= set(lmap)):
        raise ValueError('invalid_calibration_identity')
    pilot_ids = pilot_plan['query_ids']
    if (len(set(pilot_ids)) != len(pilot_ids) or not set(pilot_ids) <= eligible
            or any(lmap[q]['split'] != 'train' for q in pilot_ids)):
        raise ValueError('invalid_pilot_identity')
    excluded_sources = {qmap[q]['source_doc_id'] for q in pilot_ids}
    if excluded_sources != set(pilot_plan['source_doc_ids']):
        raise ValueError('pilot_source_mapping_changed')
    candidates = [Candidate(Query(**qmap[q]), lmap[q]['is_impossible'])
                  for q in sorted(eligible) if lmap[q]['split'] == 'train']
    selected = sample_ids(candidates, {False: 100, True: 100}, 42, excluded_sources)
    review = np.random.Generator(np.random.PCG64(43)).permutation(selected).tolist()
    return {'phase': 'calibration', 'query_ids': selected, 'review_query_ids': review,
            'first10_query_ids': review[:10], 'sampling_seed': 42, 'review_order_seed': 43,
            'rng': 'NumPy_PCG64', 'numpy': np.__version__,
            'excluded_pilot_source_ids': sorted(excluded_sources),
            'human_annotations_completed': False}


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


def export_calibration_package(prepared, retrieved, pilot_plan, destination):
    """200건과 그 앞 10건을 같은 눈가림 순서로 내보냅니다. 표지는 만들지 않습니다."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    plan = plan_calibration(prepared['queries'], prepared['labels'], retrieved['eligible_ids'], pilot_plan)
    query_map = {q['query_id']: Query(**q) for q in prepared['queries']}
    documents = {d['doc_id']: Document(**d) for d in prepared['corpus']}
    hits = {r['query_id']: r for r in retrieved['retrievals']}
    if len(hits) != len(retrieved['retrievals']) or not set(plan['query_ids']) <= set(hits):
        raise ValueError('invalid_annotation_retrieval_identity')
    retrievals = {}
    for qid in plan['query_ids']:
        row = hits[qid]
        if len(row['document_ids']) != 3 or len(row['scores']) != 3:
            raise ValueError('invalid_annotation_top_k')
        # 지연 필드는 검수 내보내기에서 소비·보고하지 않습니다.
        retrievals[qid] = Retrieval(qid, tuple(ScoredDocument(documents[d], s)
                                   for d, s in zip(row['document_ids'], row['scores'])), 0)
        model_payload(query_map[qid], retrievals[qid])
    destination.mkdir(mode=0o700, parents=True)
    private = destination / 'private'
    private.mkdir(mode=0o700)
    write_json_new(private / 'plan.json', plan)
    export_blinded([query_map[q] for q in plan['review_query_ids']], retrievals, destination / 'full')
    export_blinded([query_map[q] for q in plan['first10_query_ids']], retrievals, destination / 'first10')
    full = (destination / 'full/review/items.jsonl').read_text().splitlines()
    first = (destination / 'first10/review/items.jsonl').read_text().splitlines()
    if len(full) != 200 or first != full[:10]:
        raise ValueError('first10_export_mismatch')
    report = {'kind': 'blinded_calibration_package', 'query_count': 200, 'first_batch_count': 10,
              'human_annotations_completed': False, 'AI_evidence_labels_created': False,
              'review_order_seed': 43, 'sampling_seed': 42,
              'sha256': {str(p.relative_to(destination)): file_sha256(p)
                         for p in sorted(destination.rglob('*')) if p.is_file()}}
    write_json_new(destination / 'manifest.json', report)
    return report
