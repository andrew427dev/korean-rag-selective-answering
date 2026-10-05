"""학교 Job에서 v2.3 보정 원시 결과를 분석한다. 사람 표지를 생성하지 않는다."""
import argparse
from pathlib import Path
import platform
import re
import sys


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    sub = commands.add_parser('calibrate')
    for name in ('root', 'run-dir', 'approval'):
        sub.add_argument('--' + name, required=True, type=Path)
    report = commands.add_parser('report')
    for name in ('root', 'run-dir', 'audit', 'g6-gate', 'destination'):
        report.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if (platform.system() != 'Linux' or not re.fullmatch(r'gpu\d+-pod-\d+', platform.node())
            or root.parent.name != 'workspace'):
        parser.error('학교 GPU Job과 workspace 안의 경로가 필요합니다')
    sys.path.insert(0, str(root / 'src'))
    from rag_thesis.execution_environment import configure_environment
    configure_environment(root)
    if args.command == 'calibrate':
        from rag_thesis.experiment_io import analyze_calibration
        result = analyze_calibration(root, args.run_dir, args.approval)
    else:
        # 작업10에서 별도 모듈을 추가한다. 이 동결된 진입점은 나중에 수정하지 않는다.
        from rag_thesis.evaluation_report import run_report_request
        result = run_report_request(root, args)
    print(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
