"""학교 Job에서 최종 눈가림 자료·사람 입력·시간을 관리한다. 모델 호출은 없다."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import platform
import re
import sys


def run_request(root, command, request):
    """main의 학교 실행 경계 뒤 호출하는 파일 단위 처리기; 합성 통합 검사에도 사용."""
    from rag_thesis.annotation import validate_annotations
    from rag_thesis.artifacts import file_sha256, read_bundle, write_json_new
    from rag_thesis.audit_workflow import annotation_from_dict, export_audit, freeze_audit, merge_review_events, review_budget
    from rag_thesis.contracts import Document, Query, Retrieval, ScoredDocument
    from rag_thesis.evaluation_contracts import ReviewEvent
    from rag_thesis.final_sampling import plan_final
    from rag_thesis.protocol_v23 import contained_path, verify_protocol_inputs

    root = Path(root)
    def path(name):
        return contained_path(root, Path(name))
    def read(name):
        return json.loads(path(name).read_text(encoding='utf-8'))
    approval = read(request['approval'])
    checked = verify_protocol_inputs(root, tuple(path(x['path']) for x in approval['required_prerequisites']), path(request['approval']))
    if 'final_sampling' not in checked['approval']['authorized_stages'] or 'G4b' not in checked['verified_gate_ids']:
        raise ValueError('final_audit_requires_approval_and_G4b')
    if command in ('plan', 'export'):
        g2_record = next(x for x in checked['approval']['required_prerequisites'] if x['gate_id'] == 'G2')
        approved_hashes = read(g2_record['path'])['evidence_sha256']
        for name in ('prepared', 'retrieved'):
            manifest = path(request[name]) / 'manifest.json'
            relative = str(manifest.relative_to(root.resolve()))
            if relative not in approved_hashes or file_sha256(manifest) != approved_hashes[relative]:
                raise ValueError('audit_input_not_in_approved_G2')
    output = path(request['output'])
    if output.exists():
        raise FileExistsError(output)
    if command == 'plan':
        prepared, _ = read_bundle(path(request['prepared']))
        retrieved, _ = read_bundle(path(request['retrieved']))
        # 최종 표집의 대상은 validation뿐이다. train의 미사용 정답을 채점 계약으로
        # 검증하지 않되, 전체 적격 목록의 중복/누락/분할 오류는 먼저 차단한다.
        eligible = retrieved['eligible_ids']
        eligible_ids = {row['query_id'] for row in eligible}
        query_ids = {row['query_id'] for row in prepared['queries']}
        labels = {row['query_id']: row for row in prepared['labels']}
        if (len(eligible_ids) != len(eligible) or not eligible_ids <= query_ids
                or not eligible_ids <= set(labels)):
            raise ValueError('invalid_final_identity')
        if any(labels[q]['split'] not in ('train', 'validation') for q in eligible_ids):
            raise ValueError('invalid_original_label')
        validation_eligible = [row for row in eligible if labels[row['query_id']]['split'] == 'validation']
        result = plan_final(prepared['queries'], prepared['labels'], validation_eligible)
        result['input_sha256'] = {name: file_sha256(path(request[name]) / 'manifest.json') for name in ('prepared', 'retrieved')}
        result['approval_sha256'] = checked['approval_sha256']
        write_json_new(output, result)
        return result
    if command == 'export':
        plan = read(request['plan'])
        for name in ('prepared', 'retrieved'):
            if file_sha256(path(request[name]) / 'manifest.json') != plan['input_sha256'][name]:
                raise ValueError('frozen_sampling_input_changed')
        prepared, _ = read_bundle(path(request['prepared']))
        retrieved, _ = read_bundle(path(request['retrieved']))
        events = merge_review_events([ReviewEvent(**x) for filename in request.get('events', []) for x in read(filename)])
        estimate = request.get('projected_minutes', 380 if request['phase'] == 'first' else 38)
        if not review_budget(events, estimate)['new_batch_allowed']:
            raise ValueError('human_time_budget_decision_required')
        if request['phase'] == 'repeat':
            plan['first_annotations'] = read(request['first'])
        queries = {x['query_id']: Query(**x) for x in prepared['queries']}
        docs = {x['doc_id']: Document(**x) for x in prepared['corpus']}
        hits = retrieved['retrievals']
        if len({x['query_id'] for x in hits}) != len(hits):
            raise ValueError('duplicate_retrieval_id')
        retrievals = {}
        for hit in hits:
            if len(hit['document_ids']) != 3 or len(hit['scores']) != 3:
                raise ValueError('invalid_top3')
            retrievals[hit['query_id']] = Retrieval(hit['query_id'], tuple(ScoredDocument(docs[d], s) for d, s in zip(hit['document_ids'], hit['scores'])), 0.)
        return export_audit(plan, queries, retrievals, output, request['phase'])
    if command == 'import':
        package = path(request['package'])
        manifest = json.loads((package / 'manifest.json').read_text())
        for name, expected in manifest['sha256'].items():
            if file_sha256(contained_path(package, Path(name))) != expected:
                raise ValueError('review_package_changed')
        mapping = json.loads((package / 'private/id_map.json').read_text())
        texts = json.loads((package / 'private/document_texts.json').read_text())
        raw = read(request['input'])
        if not isinstance(raw, list) or not raw:
            raise ValueError('human_input_required')
        rows, events = [], []
        input_hash = file_sha256(path(request['input']))
        package_hash = file_sha256(package / 'manifest.json')
        for item in raw:
            observed = annotation_from_dict(item['annotation'])
            if observed.annotation_id not in mapping:
                raise ValueError('unknown_display_id')
            internal = mapping[observed.annotation_id]['annotation_id']
            rows.append(replace(observed, annotation_id=internal))
            timing = item['time_event'] if 'time_event' in item else {
                'active_minutes': item['active_minutes'], 'recorded_at': observed.annotated_at}
            if not isinstance(timing, dict) or set(timing) != {'active_minutes', 'recorded_at'}:
                raise ValueError('immutable_time_event_required')
            events.append(ReviewEvent(package_hash + ':' + internal, internal, manifest['phase'],
                                      timing['active_minutes'], timing['recorded_at']))
        expected = [x.annotation_id for x in rows]
        if len(expected) != len(set(expected)):
            raise ValueError('duplicate_human_annotation')
        report = validate_annotations(rows, expected, texts)
        if not report.valid:
            raise ValueError('invalid_human_input:' + ','.join(report.errors))
        review_budget(events, 0)
        output.mkdir(parents=True, mode=0o700)
        with (output / 'raw-input.json').open('xb') as handle:
            handle.write(path(request['input']).read_bytes())
        write_json_new(output / 'annotations.json', [asdict(x) for x in rows])
        write_json_new(output / 'events.json', [asdict(x) for x in events])
        result = {'count': len(rows), 'input_sha256': input_hash, 'package_manifest_sha256': file_sha256(package / 'manifest.json'),
                  'time_event_identity': 'package_manifest_sha256:internal_annotation_id',
                  'semantic_verification_performed': False, 'AI_evidence_labels_created': False}
        write_json_new(output / 'manifest.json', result)
        return result
    if command == 'budget':
        events = merge_review_events([ReviewEvent(**x) for filename in request['events'] for x in read(filename)])
        result = review_budget(events, request['projected_minutes'])
        write_json_new(output, result)
        return result
    if command == 'freeze':
        return freeze_audit([annotation_from_dict(x) for x in read(request['first'])],
                            [annotation_from_dict(x) for x in read(request['repeat'])],
                            read(request['resolutions']), read(request['plan']), output)
    raise ValueError('unknown_audit_command')


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('plan', 'export', 'import', 'freeze', 'budget'):
        sub = commands.add_parser(name)
        sub.add_argument('--root', required=True, type=Path)
        sub.add_argument('--request', required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if platform.system() != 'Linux' or not re.fullmatch(r'gpu\d+-pod-\d+', platform.node()) or root.parent.name != 'workspace':
        parser.error('학교 GPU Job과 workspace 안의 경로가 필요합니다')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '3'
    os.environ['TMPDIR'] = str(root / 'tmp')
    sys.path.insert(0, str(root / 'src'))
    from rag_thesis.protocol_v23 import contained_path
    request = json.loads(contained_path(root, args.request).read_text(encoding='utf-8'))
    result = run_request(root, args.command, request)
    print(json.dumps({'command': args.command, 'output': request['output'], 'completed': True}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
