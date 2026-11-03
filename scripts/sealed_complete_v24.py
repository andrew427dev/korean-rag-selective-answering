"""Operator-only sealed completion. Private signed requests can leave only through a live pipe."""

import argparse
import json
import os
from pathlib import Path
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_thesis import sealed_complete_v24 as complete


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("register", "stream", "observe", "finish", "verify")
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--nonce")
    parser.add_argument("--job-id")
    parser.add_argument("--scheduler", type=Path)
    parser.add_argument("--scheduler-sha")
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.action == "stream":
        if not (
            stat.S_ISFIFO(os.fstat(1).st_mode) or stat.S_ISSOCK(os.fstat(1).st_mode)
        ):
            parser.error("private signed request requires an authenticated live pipe")
        sys.stdout.buffer.write(complete.dispatch_bytes(args.root, args.nonce))
        sys.stdout.buffer.flush()
        return 0
    if args.action == "register":
        complete.register_job(args.root, args.job_id, args.nonce)
        info = {"registered": True}
    elif args.action == "observe":
        if not args.scheduler or not args.scheduler_sha or not args.nonce:
            parser.error("scheduler file, independent digest and nonce required")
        path = complete._local(args.scheduler)
        complete.record_job_observation(
            args.root, args.nonce, path.read_bytes(), args.scheduler_sha
        )
        info = {"scheduler_observation_verified": True}
    elif args.action == "finish":
        gate = complete.publish_complete(args.root)
        info = {"gate": gate["gate_id"], "terminal_count": gate["terminal_count"]}
    else:
        gate = complete.load_complete(args.root, complete.ex.G6)
        info = {"gate": gate["gate_id"], "terminal_count": gate["terminal_count"]}
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
