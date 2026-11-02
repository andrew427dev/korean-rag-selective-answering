"""검증된 배포 파일의 노션 입력 양식과 수신 요청을 생성한다."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_thesis.artifacts import write_json_new
from rag_thesis.notion_review_v24 import blank_page, notion_receipt, release_packet
from rag_thesis.review_store_v24 import parse


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("forms", "receipt"))
    p.add_argument("--packet", required=True, type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--destination", required=True, type=Path)
    a = p.parse_args(argv)
    os.umask(0o077)
    envelope = parse(a.packet.read_bytes())
    if a.action == "forms":
        packet = release_packet(envelope)
        result = [
            {"title": item["display_id"], "content": blank_page(item, packet["phase"])}
            for item in packet["items"]
        ]
    else:
        if not a.source:
            p.error("receipt에는 --source가 필요합니다.")
        source = parse(a.source.read_bytes())
        result = notion_receipt(
            envelope, source["pages"], source["session"], source["confirmation"]
        )
    write_json_new(a.destination, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
