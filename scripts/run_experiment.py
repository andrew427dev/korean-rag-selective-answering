"""학교 Job에서 v2.3 고정 보정 또는 사람 감사 후 본 평가를 실행한다."""
import argparse
from pathlib import Path
import platform
import re
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', required=True, choices=('calibration', 'final'))
    for name in ('root', 'run-dir', 'g2-gate', 'g3-gate', 'approval'):
        parser.add_argument('--' + name, required=True, type=Path)
    for name in ('g4b-gate', 'g5-gate'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if (platform.system() != 'Linux' or not re.fullmatch(r'gpu\d+-pod-\d+', platform.node())
            or root.parent.name != 'workspace'):
        parser.error('학교 GPU Job과 workspace 안의 경로가 필요합니다')
    if args.phase == 'final' and (args.g4b_gate is None or args.g5_gate is None):
        parser.error('본 평가는 G4b와 G5 증거가 모두 필요합니다')
    sys.path.insert(0, str(root / 'src'))
    from rag_thesis.execution_environment import configure_environment
    configure_environment(root)
    from rag_thesis.experiment_io import run_request
    return run_request(root, args)


if __name__ == '__main__':
    raise SystemExit(main())
