"""학교 작업 전용 v2.4 방법 동결·봉인 생성·완료 재조회."""

import argparse
import os
from pathlib import Path
import platform
import re
import sys


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "freeze-fresh", "run", "verify"))
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if (
        platform.system() != "Linux"
        or not re.fullmatch(r"gpu\d+-pod-\d+", platform.node())
        or root.parent.name != "workspace"
    ):
        parser.error("학교 GPU Job과 workspace 복구 경로가 필요합니다")
    os.umask(0o077)
    sys.path.insert(0, str(root / "src"))
    from rag_thesis.execution_environment import configure_environment

    configure_environment(root)
    import json
    from rag_thesis.execution_v24 import freeze, run_final, load_g6, G5A, G6

    if args.command in ("freeze", "freeze-fresh"):
        record = freeze(root, fresh=args.command == "freeze-fresh")
    elif args.command == "run":
        record = run_final(root, G5A)
    else:
        record = load_g6(root, G6)
    # 실제 답변·전략 결과·사람 표지·평가자 지표는 stdout에 기록하지 않는다.
    print(
        json.dumps(
            {
                "protocol_id": record["protocol_id"],
                "gate": record["gate_id"],
                "status": record["status"],
                "terminal_count": record.get("terminal_count"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
