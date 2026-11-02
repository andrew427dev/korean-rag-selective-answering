"""학교 보조 문맥 평가. 원시 답변·표지·전략을 출력하지 않는다."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import sys


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("run", "verify"))
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args(argv)
    root = a.root.resolve()
    if (
        platform.system() != "Linux"
        or not re.fullmatch(r"gpu\d+-pod-\d+", platform.node())
        or root.parent.name != "workspace"
    ):
        p.error("학교 GPU Job과 별도 workspace 복구 경로가 필요합니다")
    os.umask(0o077)
    sys.path.insert(0, str(root / "src"))
    from rag_thesis.execution_environment import configure_environment

    configure_environment(root)
    from rag_thesis.context_judge_v24 import run_context, load_context_package

    result = (run_context if a.command == "run" else load_context_package)(root)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("purpose", "status", "terminal_count", "package_sha256")
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
