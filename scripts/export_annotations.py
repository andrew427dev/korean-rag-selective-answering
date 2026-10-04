"""G3 통과 후 보정용 눈가림 200건과 첫 10건을 학교 Job에서 내보냅니다."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import sys
import traceback
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser()
    for name in ('root', 'pilot', 'retrieval', 'gate', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    root, pilot, retrieval, gate_path, output = (getattr(args, n).resolve()
                         for n in ('root', 'pilot', 'retrieval', 'gate', 'output'))
    if (platform.system() != 'Linux' or not re.fullmatch(r'gpu\d+-pod-\d+', platform.node())
            or root.parent.name != 'workspace'
            or any(root not in p.parents for p in (pilot, retrieval, gate_path, output))):
        parser.error('학교 GPU Job과 workspace 안의 경로가 필요합니다')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '3'
    os.environ['TMPDIR'] = str(root / 'tmp')
    sys.path.insert(0, str(root / 'src'))
    from rag_thesis.annotation import export_calibration_package
    from rag_thesis.artifacts import file_sha256, read_bundle, write_json_new
    report = {'started_at': datetime.now(timezone.utc).isoformat(), 'hostname': platform.node(),
              'phase': 'calibration_export', 'output': str(output), 'reviewer': 'AI_format_checks_only'}
    try:
        gate = json.loads(gate_path.read_text())
        if (gate.get('gate_id') != 'G3' or gate.get('status') != 'passed'
                or gate['checks'].get('prompts_frozen_for_main') is not True):
            raise ValueError('G3_not_passed_and_frozen')
        evidence = gate['evidence_sha256']
        for required in (pilot / 'manifest.json', retrieval / 'manifest.json'):
            if str(required.relative_to(root)) not in evidence:
                raise ValueError('inputs_not_in_G3_evidence')
        for name, expected in evidence.items():
            path = (root / name).resolve()
            if root not in path.parents or file_sha256(path) != expected:
                raise ValueError('G3_evidence_changed:' + name)
        manifest = json.loads((pilot / 'manifest.json').read_text())
        config = manifest['config']
        prepared_path = root / 'data/prepared/v1'
        if (config['prepared_manifest_sha256'] != file_sha256(prepared_path / 'manifest.json')
                or config['retrieval_manifest_sha256'] != file_sha256(retrieval / 'manifest.json')):
            raise ValueError('pilot_data_changed')
        for name, expected in config['prompt_sha256'].items():
            if file_sha256(root / 'prompts' / name) != expected:
                raise ValueError('frozen_prompt_changed')
        prepared, _ = read_bundle(prepared_path)
        retrieved, _ = read_bundle(retrieval)
        summary = export_calibration_package(prepared, retrieved, manifest['plan'], output)
        if any(file_sha256(output / name) != expected for name, expected in summary['sha256'].items()):
            raise ValueError('export_hash_mismatch')
        report.update(passed=True, summary=summary,
                      G3_gate_sha256=file_sha256(gate_path),
                      pilot_manifest_sha256=file_sha256(pilot / 'manifest.json'),
                      export_manifest_sha256=file_sha256(output / 'manifest.json'),
                      code_sha256={str(p.relative_to(root)): file_sha256(p) for p in
                                  (Path(__file__), root / 'src/rag_thesis/annotation.py')})
    except Exception:
        report.update(passed=False, error=traceback.format_exc())
        traceback.print_exc()
    path = root / 'diagnostics' / f'annotation-export-{uuid4().hex}.json'
    write_json_new(path, report)
    print(json.dumps({'report': str(path), **report}, ensure_ascii=False), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
