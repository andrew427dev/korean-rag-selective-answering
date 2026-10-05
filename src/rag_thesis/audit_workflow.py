"""눈가림 출력과 사람 검수 형식/시간 관리. 의미 판정은 생성하지 않는다."""
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

from .annotation import validate_annotations
from .artifacts import file_sha256, write_json_new
from .contracts import Annotation, EvidenceSpan, Query, Retrieval
from .data import model_payload
from .evaluation_contracts import ReviewEvent, aware_datetime, finite_number, nonempty
from .protocol_v23 import PROTOCOL_ID
from .final_sampling import validate_final_plan

LABELS = ('sufficient', 'insufficient', 'uncertain')


def annotation_from_dict(row):
    return Annotation(row['annotation_id'], row['evidence_label'], tuple(row['evidence_doc_ids']),
                      tuple(EvidenceSpan(**x) for x in row['evidence_spans']),
                      tuple(row['accepted_answers']), row['reason'], row['annotated_at'], row['annotation_version'])


def export_audit(plan: dict, queries: dict[str, Query], retrievals: dict[str, Retrieval], destination: Path, phase: str) -> dict:
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if phase not in ('first', 'repeat') or plan.get('protocol_id') != PROTOCOL_ID:
        raise ValueError('invalid_export_phase_or_protocol')
    validate_final_plan(plan)
    if phase == 'repeat':
        originals = [annotation_from_dict(x) for x in plan.get('first_annotations', [])]
        first_map = {x.annotation_id: x for x in originals}
        now = datetime.now(timezone.utc)
        if len(first_map) != len(originals) or any(fid not in first_map for fid in plan['repeat_mapping'].values()):
            raise ValueError('48h_first_annotations_required')
        if any(now - aware_datetime(first_map[fid].annotated_at) < timedelta(hours=48) for fid in plan['repeat_mapping'].values()):
            raise ValueError('repeat_release_before_48_hours')
    prefix = 'audit' if phase == 'first' else 'repeat'
    ids = plan[prefix + '_display_order']
    if len(ids) != len(set(ids)) or set(ids) != set(plan[prefix + '_query_ids']):
        raise ValueError('display_identity_mismatch')
    internal = plan['first_id_by_query' if phase == 'first' else 'repeat_id_by_query']
    displays = plan[prefix + '_display_ids']
    if set(displays) != set(ids) or len(set(displays.values())) != len(ids):
        raise ValueError('duplicate_or_missing_display_id')
    items, private, texts = [], {}, {}
    markdown = ['# 근거 검수표', '', '질문과 세 지문만으로 판정해 주세요. 판정은 미리 채우지 않았습니다.', '']
    for qid in ids:
        payload = model_payload(queries[qid], retrievals[qid])
        docs = [{'document_id': f'document_{n}', 'text': text} for n, text in enumerate(payload['documents'], 1)]
        display = displays[qid]
        items.append({'annotation_id': display, 'question': payload['question'], 'documents': docs})
        private[display] = {'annotation_id': internal[qid], 'query_id': qid,
                            'documents': {f'document_{n}': d.document.doc_id for n, d in enumerate(retrievals[qid].documents, 1)}}
        texts[internal[qid]] = {d['document_id']: d['text'] for d in docs}
        markdown.extend([f'## {display}', '', f"질문: {payload['question']}", ''])
        for n, doc in enumerate(docs, 1):
            markdown.extend([f'### 지문 {n}', '', doc['text'], ''])
        markdown.extend(['### 직접 입력', '', '- 판정: ', '- 근거 지문 번호·원문 구절: ',
                         '- 허용 단답: ', '- 이유: ', '- 검수 시각·실제 소요시간: ', '', '---', ''])
    destination.mkdir(parents=True, mode=0o700)
    (destination / 'review').mkdir(mode=0o700)
    (destination / 'private').mkdir(mode=0o700)
    with (destination / 'review/items.jsonl').open('x', encoding='utf-8') as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + '\n')
    with (destination / 'review/검수표.md').open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(markdown))
    write_json_new(destination / 'private/id_map.json', private)
    write_json_new(destination / 'private/document_texts.json', texts)
    hashes = {str(path.relative_to(destination)): file_sha256(path) for path in destination.rglob('*') if path.is_file()}
    for path in destination.rglob('*'):
        if path.is_file():
            path.chmod(0o600)
    result = {'protocol_id': PROTOCOL_ID, 'schema_version': 1, 'phase': phase, 'count': len(items),
              'AI_evidence_labels_created': False, 'sha256': hashes}
    write_json_new(destination / 'manifest.json', result)
    return result


def validate_repeats(first: dict[str, Annotation], repeats: dict[str, Annotation], repeat_mapping: dict[str, str]) -> dict:
    if (not first or not repeats or set(repeats) != set(repeat_mapping)
            or not set(repeat_mapping.values()) <= set(first)
            or len(set(repeat_mapping.values())) != len(repeat_mapping)):
        raise ValueError('invalid_repeat_identity')
    matrix = {a: {b: 0 for b in LABELS} for a in LABELS}
    disagreements = []
    for rid, fid in repeat_mapping.items():
        before, after = first[fid], repeats[rid]
        if before.annotation_id != fid or after.annotation_id != rid or before.evidence_label not in LABELS or after.evidence_label not in LABELS:
            raise ValueError('invalid_repeat_annotation')
        if aware_datetime(after.annotated_at) - aware_datetime(before.annotated_at) < timedelta(hours=48):
            raise ValueError('repeat_before_48_hours')
        matrix[before.evidence_label][after.evidence_label] += 1
        if before.evidence_label != after.evidence_label:
            disagreements.append(fid)
    return {'repeat_count': len(repeats), 'agreement_count': len(repeats) - len(disagreements),
            'cross_table': matrix, 'disagreement_ids': sorted(disagreements), 'independent_raters': False}


def audit_quality(counts: dict[str, int]) -> dict:
    if set(counts) != set(LABELS) or any(type(x) is not int or x < 0 for x in counts.values()) or not sum(counts.values()):
        raise ValueError('invalid_audit_counts')
    warnings = []
    if counts['uncertain'] * 5 > sum(counts.values()):
        warnings.append('uncertain_over_20_percent')
    for label in ('sufficient', 'insufficient'):
        if counts[label] < 20:
            warnings.append(f'too_few_{label}')
    return {'valid_structure': True, 'counts': dict(counts), 'warnings': warnings,
            'interpretation': 'exploratory_only', 'semantic_verification_performed': False}


def merge_review_events(events: list[ReviewEvent]) -> list[ReviewEvent]:
    """문서 수정 버전과 실제 작업 세션을 분리한다. 같은 세션의 다른 시간은 거부한다."""
    merged, sessions = {}, {}
    for event in events:
        if not isinstance(event, ReviewEvent):
            raise ValueError('invalid_review_event')
        if event.event_id in merged:
            if event != merged[event.event_id]:
                raise ValueError('conflicting_review_event')
            continue
        if event.kind in ('first', 'repeat'):
            key = (event.kind, event.annotation_id)
            if key in sessions:
                raise ValueError('conflicting_review_session_identity')
            sessions[key] = event.event_id
        merged[event.event_id] = event
    return list(merged.values())


def review_budget(events: list[ReviewEvent], projected_minutes: float) -> dict:
    finite_number(projected_minutes, 'projected_minutes', 0)
    if any(not isinstance(x, ReviewEvent) for x in events) or len({x.event_id for x in events}) != len(events):
        raise ValueError('invalid_or_duplicate_review_events')
    total = math.fsum(x.active_minutes for x in events)
    if not math.isfinite(total + projected_minutes):
        raise ValueError('invalid_review_total')
    status = 'within_budget'
    if total >= 720:
        status = 'stop'
    elif total + projected_minutes > 720:
        status = 'renegotiate_before_next_batch'
    elif total >= 600:
        status = 'review_required'
    return {'active_minutes': total, 'projected_minutes': projected_minutes,
            'remaining_to_cap_minutes': max(0., 720 - total), 'status': status,
            'new_batch_allowed': status == 'within_budget', 'previous_train_38_minutes_included': False}


def freeze_audit(first: list[Annotation], repeats: list[Annotation], resolutions: list[dict], plan: dict, destination: Path) -> dict:
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    validate_final_plan(plan)
    if len(first) != 100 or len(repeats) != 10:
        raise ValueError('audit_incomplete')
    attestation = plan.get('human_attestation', {})
    if attestation.get('model_outputs_unseen') is not True or attestation.get('confirmed_by') != 'human':
        raise ValueError('human_unseen_confirmation_required')
    nonempty(attestation.get('reference'), 'attestation_reference')
    aware_datetime(attestation.get('recorded_at'))
    texts = plan.get('document_texts', {})
    expected_first, expected_repeats = list(plan['first_id_by_query'].values()), list(plan['repeat_id_by_query'].values())
    events = merge_review_events([ReviewEvent(**x) for x in plan.get('review_events', [])])
    budget = review_budget(events, 0)
    for kind, expected in [('first', expected_first), ('repeat', expected_repeats)]:
        observed = [x.annotation_id for x in events if x.kind == kind]
        if len(observed) != len(set(observed)) or set(observed) != set(expected):
            raise ValueError('complete_review_time_events_required')
    for rows, expected in [(first, expected_first), (repeats, expected_repeats)]:
        if any(set(texts.get(aid, {})) != {'document_1', 'document_2', 'document_3'} for aid in expected):
            raise ValueError('audit_documents_required')
        validation = validate_annotations(rows, expected, texts)
        if not validation.valid:
            raise ValueError('invalid_audit_annotations:' + ','.join(validation.errors))
    first_map, repeat_map = {x.annotation_id: x for x in first}, {x.annotation_id: x for x in repeats}
    repeat_report = validate_repeats(first_map, repeat_map, plan['repeat_mapping'])
    if aware_datetime(attestation['recorded_at']) < max(aware_datetime(x.annotated_at) for x in first + repeats):
        raise ValueError('attestation_before_review')
    resolution_map = {x['annotation_id']: x for x in resolutions}
    if len(resolution_map) != len(resolutions) or set(resolution_map) != set(repeat_report['disagreement_ids']):
        raise ValueError('human_disagreement_resolution_required')
    final = dict(first_map)
    for aid, record in resolution_map.items():
        nonempty(record.get('reason'), 'resolution_reason')
        if record.get('confirmed_by') != 'human':
            raise ValueError('human_resolution_required')
        corrected = annotation_from_dict(record['final_annotation'])
        report = validate_annotations([corrected], [aid], texts)
        if not report.valid:
            raise ValueError('invalid_resolution_annotation')
        repeat = next(repeat_map[rid] for rid, fid in plan['repeat_mapping'].items() if fid == aid)
        if aware_datetime(corrected.annotated_at) < aware_datetime(repeat.annotated_at):
            raise ValueError('resolution_before_repeat')
        final[aid] = corrected
    if aware_datetime(attestation['recorded_at']) < max(aware_datetime(x.annotated_at) for x in final.values()):
        raise ValueError('attestation_before_final_resolution')
    counts = Counter(x.evidence_label for x in final.values())
    quality = audit_quality({label: counts[label] for label in LABELS})
    destination.mkdir(parents=True, mode=0o700)
    for filename, value in [('first-original.json', [asdict(x) for x in first]),
                            ('repeat-original.json', [asdict(x) for x in repeats]),
                            ('resolutions.json', resolutions),
                            ('final-labels.json', [asdict(final[x]) for x in sorted(final)]),
                            ('plan.json', plan)]:
        write_json_new(destination / filename, value)
    result = {'protocol_id': PROTOCOL_ID, 'schema_version': 1, 'first_count': 100, 'repeat_count': 10,
              'quality': quality, 'repeat_agreement': repeat_report, 'human_attestation': attestation, 'budget': budget,
              'AI_evidence_labels_created': False, 'semantic_verification_performed': False,
              'sha256': {p.name: file_sha256(p) for p in destination.iterdir() if p.is_file()}}
    write_json_new(destination / 'manifest.json', result)
    return result
