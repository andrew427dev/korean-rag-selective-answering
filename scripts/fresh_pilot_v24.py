"""새 학교 작업에서 환경→전처리·검색→train 40 예비를 실행합니다."""

import argparse
import os
from pathlib import Path
import platform
import re
import sys


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("environment", "retrieval", "pilot", "verify")
    )
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if (
        platform.system() != "Linux"
        or not re.fullmatch(r"gpu\d+-pod-\d+", platform.node())
        or root.parent != (Path.home() / "workspace").resolve()
        or root != Path(__file__).resolve().parents[1]
        or not re.fullmatch(
            r"korean-rag-thesis-fresh-[a-z0-9]+(?:-[a-z0-9]+)*", root.name
        )
    ):
        parser.error("학교 GPU Job과 이번 실행의 별도 workspace에서 실행하세요")
    job = platform.node().rsplit("-", 1)[-1]
    if os.environ.get("SLURM_JOB_ID") not in (None, "", job):
        parser.error("스케줄러와 GPU pod의 Job ID가 다릅니다")
    os.umask(0o077)
    sys.path.insert(0, str(root / "src"))
    from rag_thesis.execution_environment import configure_environment

    configure_environment(root)
    from rag_thesis.execution_v24 import lock
    from rag_thesis.fresh_pilot_v24 import (
        environment,
        pilot,
        retrieval,
        verify_fresh_pilot,
        path,
    )

    for directory in (
        "diagnostics",
        "tmp",
        "cache",
        "cache/huggingface",
        "cache/torch",
        "cache/cuda",
        "cache/triton",
        "runs",
    ):
        path(root, directory).mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.stage == "verify":
        record = verify_fresh_pilot(root)
    else:
        with lock(path(root, "diagnostics")):
            record = {
                "environment": environment,
                "retrieval": retrieval,
                "pilot": pilot,
            }[args.stage](root, job)
    print(
        f"{record['gate_id']} {record['status']} {record['run_id']} Job {record['job_id']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
