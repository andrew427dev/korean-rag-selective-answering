"""SSD canary controller. Secret options are file paths; print no private contents."""

import argparse
from pathlib import Path
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "anchor", "attest"))
    for name in ("request", "operator", "issuer", "signing-key", "recipient"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--decryption-key", type=Path)
    parser.add_argument("--interrupt-scheduler-sha256")
    parser.add_argument("--resume-scheduler-sha256")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from rag_thesis import sealed_canary_v24 as c

    request = json.loads(c._read(args.request))
    if args.action == "prepare":
        c.prepare(request, args.operator, args.issuer, args.signing_key, args.recipient)
    else:
        if (
            not args.captures
            or not args.decryption_key
            or not args.interrupt_scheduler_sha256
        ):
            parser.error(
                "캡처 위치·수신키 경로·별도 조회한 scheduler 해시가 필요합니다."
            )
        params = (
            request,
            args.operator,
            args.captures,
            args.issuer,
            args.signing_key,
            args.recipient,
            args.decryption_key,
            args.interrupt_scheduler_sha256,
        )
        if args.action == "anchor":
            c.anchor(*params)
        else:
            if not args.resume_scheduler_sha256:
                parser.error("resume scheduler SHA가 필요합니다.")
            c.attest(*params, args.resume_scheduler_sha256)
    print(json.dumps({"canary_action": args.action, "real_study_run": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
