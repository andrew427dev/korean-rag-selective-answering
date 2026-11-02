"""학교 Job 전용 v2.4 결과 보고. 합성 입력은 테스트에서만 사용한다."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_thesis.report_v24 import write_report


def main(argv=None):
    p = argparse.ArgumentParser()
    for name in ("root", "g5a", "g6", "destination"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args(argv)
    os.umask(0o077)
    summary = write_report(args.root, args.g5a, args.g6, args.destination)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("gate_id", "status", "questions", "audited", "predictions")
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
