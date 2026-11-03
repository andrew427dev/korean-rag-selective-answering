"""Collect the public preflight on a school release root after authorized submission."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "origin",
        "request",
        "destination",
        "signed-storage",
        "issuer",
        "recipient",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--request-sha", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from rag_thesis import execution_v24 as ex
    from rag_thesis import sealed_school_preflight_v24 as pre
    from rag_thesis.protocol_v23 import contained_path
    from rag_thesis.sealed_worker_v24 import digest, _json

    os.umask(0o077)
    ex.current_job(root)

    def local(path):
        return contained_path(root, path)

    req = local(args.request)
    content = req.read_bytes()
    if digest(content) != args.request_sha:
        raise ValueError("public_request_bytes_changed")
    result = pre.collect(
        _json(content),
        args.origin,
        root,
        local(args.destination),
        local(args.signed_storage).read_bytes(),
        local(args.issuer).read_bytes(),
        local(args.recipient).read_bytes(),
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
