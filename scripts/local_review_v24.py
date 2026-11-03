"""실제 검수 원장에서 열린 묶음만 SSD의 검수함에서 열고 수신한다."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_thesis.local_review_v24 import local_action


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("forms", "receive"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--g5a", type=Path, required=True)
    p.add_argument("--g6", type=Path)
    p.add_argument("--release-id", required=True)
    p.add_argument("--event-id")
    args = p.parse_args(argv)
    os.umask(0o077)
    result = local_action(args.root, args.g5a, args.g6, args.action, args.release_id, args.event_id)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
