"""Issue or validate an SSD freeze only after a trusted public preflight and separate issuer signature."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_thesis import (
    execution_v24 as ex,
    sealed_basis_v24 as basis,
    sealed_gate_v24 as gate,
)
from rag_thesis.protocol_v23 import _object


def main(argv=None):
    p = argparse.ArgumentParser()
    cmds = p.add_subparsers(dest="action", required=True)
    for action in ("register", "intent", "publish", "verify"):
        cmd = cmds.add_parser(action)
        cmd.add_argument("--root", type=Path, required=True)
        if action != "verify":
            cmd.add_argument("--setup", type=Path, required=True)
        if action == "intent":
            cmd.add_argument("--output", type=Path, required=True)
        if action == "publish":
            cmd.add_argument("--signed-intent", type=Path, required=True)
    args = p.parse_args(argv)
    os.umask(0o077)
    if args.action == "register":
        gate.register_authority(args.root, _object(basis._local(args.setup)))
        result = {"independent_pins_registered": True, "gate_issued": False}
    elif args.action == "intent":
        intent = gate.make_intent(args.root, _object(basis._local(args.setup)))
        target = basis._local(args.output)
        if (
            target.parent != gate._authority(gate._root(args.root))
            or target.parent.stat().st_mode & 0o077
        ):
            raise ValueError("private_operator_intent_output_required")
        ex.publish(target, intent)
        result = {"intent_ready": True, "gate_issued": False}
    elif args.action == "publish":
        made = gate.publish_method(
            args.root,
            _object(basis._local(args.setup)),
            basis._local(args.signed_intent).read_bytes(),
        )
        result = {
            "gate_id": made["gate_id"],
            "execution_mode": made["execution_mode"],
            "human_rows_created": 0,
        }
    else:
        made = ex.load_g5a(gate._root(args.root), ex.G5A)
        if made.get("execution_mode") != gate.MODE:
            raise ValueError("sealed_mode_required")
        result = {"method_reverified": True, "human_rows_created": 0}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
