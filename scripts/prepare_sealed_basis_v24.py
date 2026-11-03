"""SSD preparation and public-only school preflight verification. No G5a issuance."""

import argparse
import json
import os
from pathlib import Path
import secrets
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_thesis import sealed_basis_v24 as service
from rag_thesis.protocol_v23 import _object


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(required=True, dest="action")
    stage = cmds.add_parser("stage")
    for name in ("origin", "frozen", "destination"):
        stage.add_argument("--" + name, type=Path, required=True)
    request = cmds.add_parser("request")
    request.add_argument("--origin", type=Path, required=True)
    request.add_argument("--worker-root", required=True)
    request.add_argument("--release-sha", required=True)
    request.add_argument("--recipient-sha", required=True)
    request.add_argument("--issuer-sha", required=True)
    request.add_argument("--method-sha", required=True)
    request.add_argument("--output", type=Path, required=True)
    check = cmds.add_parser("check-public")
    check.add_argument("--request", type=Path, required=True)
    check.add_argument("--evidence", type=Path, required=True)
    check.add_argument("--receipt-sha", required=True)
    check.add_argument("--scheduler-sha", required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.action == "stage":
        result = service.prepare(args.origin, args.frozen, args.destination)
        summary = {"status": result["status"], "release_allowed": False}
    elif args.action == "request":
        result = service.request_contract(
            args.origin,
            args.worker_root,
            args.release_sha,
            args.recipient_sha,
            secrets.token_hex(24),
            method_sha=args.method_sha,
            issuer_sha=args.issuer_sha,
        )
        path = service._local(args.output)
        from rag_thesis.execution_v24 import publish

        publish(path, result)
        summary = {"public_preflight_request_created": True, "release_allowed": False}
    else:
        request = _object(service._local(args.request))
        summary = service.check_public_receipt(
            request, args.evidence, args.receipt_sha, args.scheduler_sha
        )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
