"""읽기 전용 실행 승인·선행 증거 검사. 파일 존재만으로 게이트를 통과시키지 않는다."""
from hashlib import sha256
import json
from pathlib import Path
import re

from .artifacts import file_sha256
from .evaluation_contracts import aware_datetime, nonempty

PROTOCOL_ID = 'korean-rag-v2.3'
PROMPT_HASHES = {
    'system': '8fc08b84c1683197de545b40267d233404a6f082f79bbc26abe0b1c78accd08d',
    'answer': 'eccc9ac35c23994f5b01c64aaf9cc7bb4746e69d15b56cf24f30a0f03710fc76',
    'abstain': '84f3d92a3e9758b3aa61b3a6d23a0c0c2b4e463c8d7e73e03ca7cabd2fdcff04',
    'sufficiency': 'ff28d1cc73842e3059d07fe11d42fdfe429333186f9c21791d0b08ea56c0e542',
}
STAGES = {'implementation', 'calibration', 'final_sampling', 'final_evaluation', 'analysis', 'draft'}


def contained_path(root: Path, path: Path) -> Path:
    """존재하지 않는 출력 경로도 검사하되 경로 탈출/심볼릭 링크는 허용하지 않는다."""
    lexical_root = Path(root).absolute()
    root = lexical_root.resolve(strict=True)
    path = Path(path)
    if '..' in path.parts:
        raise ValueError('unsafe_path')
    candidate = path if path.is_absolute() else lexical_root / path
    try:
        try:
            relative = candidate.relative_to(lexical_root)
        except ValueError:
            relative = candidate.relative_to(root)
        candidate.resolve().relative_to(root)
    except ValueError as error:
        raise ValueError('path_outside_root') from error
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError('symlink_not_allowed')
    return root / relative


def make_run_config_id(manifest: dict) -> str:
    if not isinstance(manifest, dict) or manifest.get('protocol_id') != PROTOCOL_ID:
        raise ValueError('invalid_protocol_id')
    encoded = json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                         allow_nan=False, separators=(',', ':')).encode('utf-8')
    return sha256(encoded).hexdigest()


def _object(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate_json_key')
            result[key] = value
        return result
    result = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_pairs)
    if not isinstance(result, dict):
        raise ValueError('json_object_required')
    return result


def _hash_matches(path, expected):
    if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
        raise ValueError('invalid_evidence_hash')
    if not path.is_file() or file_sha256(path) != expected:
        raise ValueError('evidence_hash_mismatch')


def verify_protocol_inputs(root: Path, prerequisite_paths: tuple[Path, ...], approval_path: Path) -> dict:
    root = Path(root).absolute()
    approval_file = contained_path(root, approval_path)
    approval = _object(approval_file)
    if approval.get('protocol_id') != PROTOCOL_ID or type(approval.get('schema_version')) is not int or approval['schema_version'] != 1:
        raise ValueError('invalid_approval_protocol')
    for field in ('design_approved', 'implementation_approved'):
        if approval.get(field) is not True:
            raise ValueError('approval_required')
    for field in ('user_statement', 'evidence_reference'):
        nonempty(approval.get(field), field)
    aware_datetime(approval.get('recorded_at'))
    stages = approval.get('authorized_stages')
    if not isinstance(stages, list) or not stages or any(x not in STAGES for x in stages) or len(stages) != len(set(stages)):
        raise ValueError('invalid_authorized_stages')
    required = approval.get('required_prerequisites')
    if not isinstance(required, list) or not required:
        raise ValueError('prerequisites_required')
    expected_paths, gate_ids = [], []
    for record in required:
        if not isinstance(record, dict) or set(record) != {'gate_id', 'path', 'sha256'}:
            raise ValueError('invalid_prerequisite_record')
        gate_id = record['gate_id']
        if gate_id not in ('G1', 'G2', 'G3', 'G4b', 'G5', 'G6', 'G7') or gate_id in gate_ids:
            raise ValueError('invalid_prerequisite_gate')
        gate_ids.append(gate_id)
        expected_paths.append(contained_path(root, Path(record['path'])))
    if not {'G1', 'G2', 'G3'}.issubset(gate_ids) or len(set(expected_paths)) != len(expected_paths):
        raise ValueError('missing_or_duplicate_prerequisites')
    supplied = [contained_path(root, path) for path in prerequisite_paths]
    if len(supplied) != len(set(supplied)) or set(supplied) != set(expected_paths):
        raise ValueError('prerequisite_path_mismatch')
    for record, path in zip(required, expected_paths):
        _hash_matches(path, record['sha256'])
        gate = _object(path)
        if gate.get('gate_id') != record['gate_id'] or gate.get('status') != 'passed':
            raise ValueError('prerequisite_not_passed')
        if record['gate_id'] not in ('G1', 'G2', 'G3'):
            if gate.get('protocol_id') != PROTOCOL_ID or type(gate.get('schema_version')) is not int or gate['schema_version'] != 1:
                raise ValueError('old_protocol_gate')
        paths, hashes = gate.get('evidence_paths'), gate.get('evidence_sha256')
        if not isinstance(paths, list) or not paths or not isinstance(hashes, dict) or len(paths) != len(set(paths)) or set(paths) != set(hashes):
            raise ValueError('invalid_evidence_manifest')
        for relative in paths:
            _hash_matches(contained_path(root, Path(relative)), hashes[relative])
    for name, expected in PROMPT_HASHES.items():
        _hash_matches(contained_path(root, Path(f'prompts/{name}.txt')), expected)
    return {'protocol_id': PROTOCOL_ID, 'schema_version': 1, 'approval': approval,
            'approval_sha256': file_sha256(approval_file), 'verified_gate_ids': gate_ids,
            'prerequisite_sha256': {str(p.relative_to(root.resolve())): file_sha256(p) for p in expected_paths}}
