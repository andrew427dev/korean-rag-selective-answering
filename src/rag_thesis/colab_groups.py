"""Validate one received group's registered signer, predecessor and authenticated payload."""
import base64
import hashlib
import json
import re
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def verified_group(ledger, config, decrypt, raw, end, parent):
    outer = json.loads(raw)
    cipher = base64.b64decode(outer["cipher"], validate=True)
    meta = json.loads(cipher)["meta"]
    signer = meta["signer"]
    if not isinstance(signer, str) or not re.fullmatch("[0-9a-f]{64}", signer):
        raise ValueError("invalid_signer")
    pin = json.loads((ledger / f"pin-{signer}.json").read_bytes())
    start = pin["start"]
    if (type(start) is not int or not 0 <= start < end or start % 20 or pin["config"] != config):
        raise ValueError("invalid_session_pin")
    anchor = "0" * 64 if start == 0 else hashlib.sha256((ledger / f"group-{start:04d}.bin").read_bytes()).hexdigest()
    if pin["parent"] != anchor:
        raise ValueError("session_pin_anchor_changed")
    expected = dict(config=config, first=end-19, last=end, parent=parent, signer=signer)
    if meta != expected:
        raise ValueError("group_chain_changed")
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(signer)).verify(bytes.fromhex(outer["sig"]), cipher)
    return decrypt(cipher, expected)
