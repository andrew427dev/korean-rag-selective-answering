"""서버 비공개 검수 원장. 공개 출력에는 검수 문항과 배포 해시만 포함한다."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_thesis.review_store_v24 import transact
from rag_thesis.review_v24 import fingerprint


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("release", "receive", "resolve", "freeze", "time")
    )
    for flag in ("root", "g5a", "request"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--g6", type=Path)
    parser.add_argument("--event-id", required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    result = transact(
        args.root,
        args.g5a,
        args.g6,
        args.event_id,
        args.action,
        args.request.read_text(encoding="utf-8"),
    )
    if args.action == "release":
        result = {"packet": result, "packet_sha256": fingerprint(result)}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
