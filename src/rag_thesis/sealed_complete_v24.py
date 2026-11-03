"""Finalize an SSD run from authenticated worker records and independently observed school Jobs."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from . import execution_v24 as ex
from .artifacts import file_sha256
from .evaluation_contracts import aware_datetime
from .protocol_v23 import _object, contained_path
from .sealed_basis_v24 import _local
from .sealed_receive_v24 import (
    decryptor,
    read_spool,
    verify_checkpoint,
    _only_private_file,
)
from .sealed_worker_v24 import PROTOCOL, NONCE, canonical, digest, verify_request

OP = Path("private-operator")
OUTPUT = Path("runs/sealed-final-v24")
OPENSSL = "/opt/homebrew/bin/openssl"


def _need(condition, code):
    if not condition:
        raise ValueError(code)


def _folder(root, rel, *, create=False):
    p = contained_path(root, rel)
    if create:
        current = root
        for part in Path(rel).parts:
            current /= part
            current.mkdir(mode=0o700, exist_ok=True)
            _need(
                current.is_dir() and not current.stat().st_mode & 0o077,
                "private_run_folder_required",
            )
    _need(p.is_dir() and not p.stat().st_mode & 0o077, "private_run_folder_required")
    return p


def _immutable(path, data):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".sealed-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            _only_private_file(path)
            _need(path.read_bytes() == data, "immutable_sealed_file_changed")
        dirfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    finally:
        Path(name).unlink(missing_ok=True)


def _binding(gate, gate_sha):
    _need(
        gate.get("execution_mode") == "sealed_ssd_v24"
        and gate.get("gate_id") == "G5a"
        and gate.get("status") == "passed",
        "verified_sealed_G5a_required",
    )
    return {
        "protocol": PROTOCOL,
        "mode": "school",
        "run_id": gate["run_id"],
        "freeze_sha256": gate_sha,
        "tasks": gate["sealed_tasks"],
        **{
            k: gate[k]
            for k in (
                "source_sha256",
                "issuer_sha256",
                "recipient_sha256",
                "auth_key_sha256",
            )
        },
    }


def _private_file(root, rel):
    p = contained_path(root, rel)
    _only_private_file(p)
    return p


def _certificate(root, gate, name):
    path = contained_path(root, OP / (name + ".pem"))
    _need(file_sha256(path) == gate[name + "_sha256"], "operator_certificate_changed")
    return path


def _secret(root, gate):
    value = _private_file(root, OP / "auth.hex").read_text().strip()
    _need(
        re.fullmatch("[0-9a-f]{64}", value)
        and digest(bytes.fromhex(value)) == gate["auth_key_sha256"],
        "private_run_key_mismatch",
    )
    return value


def _sign(root, gate, content):
    cert = _certificate(root, gate, "issuer")
    key = _private_file(root, OP / "issuer.key")
    p = subprocess.run(
        [
            OPENSSL,
            "cms",
            "-sign",
            "-binary",
            "-nodetach",
            "-outform",
            "DER",
            "-signer",
            str(cert),
            "-inkey",
            str(key),
        ],
        input=canonical(content),
        capture_output=True,
        timeout=45,
    )
    _need(
        p.returncode == 0
        and verify_request(p.stdout, cert.read_bytes(), OPENSSL) == content,
        "operator_attestation_failed",
    )
    return p.stdout


def _method(root):
    root = _local(root)
    _need(root.is_dir() and not root.stat().st_mode & 0o077, "private_ssd_run_required")
    gate = ex.load_g5a(root, ex.G5A)
    sha = file_sha256(contained_path(root, ex.G5A))
    return root, gate, _binding(gate, sha)


def _jobs(root):
    base = _folder(root, OP / "dispatches", create=True)
    jobs = {}
    for d in base.iterdir():
        p = contained_path(root, d)
        _need(
            p.is_dir() and NONCE.fullmatch(p.name) and not p.stat().st_mode & 0o077,
            "invalid_dispatch_folder",
        )
        intent = _object(contained_path(p, "intent.json"))
        _need(
            intent["job_nonce"] == p.name
            and re.fullmatch("[1-9][0-9]*", intent["job_id"]),
            "invalid_dispatch",
        )
        jobs[p.name] = intent
    _need(
        len(jobs) == len({j["job_id"] for j in jobs.values()}),
        "duplicate_job_for_nonce",
    )
    return jobs


def register_job(root, job_id, nonce):
    """Record a scheduler allocation on SSD before releasing any private request to the worker."""
    root, gate, binding = _method(root)
    _need(
        not (root / ex.G6).exists()
        and NONCE.fullmatch(nonce)
        and re.fullmatch("[1-9][0-9]*", job_id),
        "invalid_or_closed_dispatch",
    )
    _folder(root, OP / "ciphertexts", create=True)
    base = _folder(root, OP / "dispatches", create=True)
    operator = _folder(root, OP)
    with ex.lock(operator):
        intents = _jobs(root)
        config = digest(canonical(binding))
        old = intents.get(nonce)
        if old:
            _need(
                old["job_id"] == job_id and old["run_config_id"] == config,
                "dispatch_changed",
            )
            return old
        _need(
            job_id not in {r["job_id"] for r in intents.values()},
            "duplicate_job_for_nonce",
        )
        row = {
            "job_id": job_id,
            "job_nonce": nonce,
            "run_config_id": config,
            "issued_at": datetime.now(timezone.utc).isoformat(),
        }
        # Build outside the registry so a crash cannot leave a half-created allocation.
        with tempfile.TemporaryDirectory(prefix=".new-dispatch-", dir=operator) as temp:
            stage = Path(temp) / "intent"
            stage.mkdir(mode=0o700)
            _immutable(stage / "intent.json", canonical(row))
            stage.rename(base / nonce)
        return row


def record_job_observation(root, nonce, scheduler_bytes, independent_hash):
    """The caller obtains this numeric Job observation through an independently authenticated channel."""
    root, _, binding = _method(root)
    _need(
        digest(scheduler_bytes) == independent_hash and nonce in _jobs(root),
        "unverified_scheduler_evidence",
    )
    row = json.loads(scheduler_bytes)
    intent = _jobs(root)[nonce]
    _need(
        intent["run_config_id"] == digest(canonical(binding))
        and row["job_id"] == intent["job_id"]
        and row["state"]
        in ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL")
        and re.fullmatch(r"[0-9]+:[0-9]+", row["exit_code"])
        and (row["state"] != "COMPLETED" or row["exit_code"] == "0:0")
        and aware_datetime(row["started_at"])
        <= aware_datetime(row["ended_at"])
        <= datetime.now(timezone.utc)
        and aware_datetime(intent["issued_at"]) <= aware_datetime(row["ended_at"]),
        "invalid_scheduler_observation",
    )
    p = _folder(root, OP / "dispatches" / nonce)
    _immutable(p / "scheduler.json", scheduler_bytes)
    _immutable(p / "scheduler.sha256", independent_hash.encode())


def _recover(root, gate, binding, *, complete):
    intents = _jobs(root)
    _need(
        all(i["run_config_id"] == digest(canonical(binding)) for i in intents.values()),
        "run_dispatch_changed",
    )
    prior = {}
    evidence = {}
    spool = _folder(root, OP / "ciphertexts")
    ciphertexts, partial = read_spool(spool)
    secret = _secret(root, gate)
    key = _private_file(root, OP / "recipient.key")
    _certificate(root, gate, "recipient")
    origin = _local(gate["sealed_origin"])
    from .artifacts import read_bundle

    retrieved, _ = read_bundle(contained_path(origin, "data/retrieval/v2"))
    hits = {r["query_id"]: r for r in retrieved["retrievals"]}
    for nonce in intents:
        d = _folder(root, OP / "dispatches" / nonce)
        seen = contained_path(root, d / "before.json")
        if seen.exists():
            hmap = _object(seen)
            _need(
                all(prior.get(n, h) == h for n, h in hmap.items()),
                "inconsistent_dispatch_checkpoint",
            )
            prior.update(hmap)
        evidence[str((d / "intent.json").relative_to(root))] = file_sha256(
            d / "intent.json"
        )
        if seen.exists():
            evidence[str(seen.relative_to(root))] = file_sha256(seen)
    result = verify_checkpoint(
        binding=binding,
        fixed_tasks=gate["sealed_tasks"],
        hits=hits,
        issued_nonces=intents,
        auth_key=secret,
        ciphertexts=ciphertexts,
        previous_hashes=prior,
        decrypt=decryptor(key, OPENSSL),
        require_complete=complete,
    )
    for receipt in result["receipts"]:
        r = receipt["record"]
        if r["kind"] == "attempt":
            intent = intents[r["job_nonce"]]
            _need(
                r["data"]["scheduler_job_id"] == intent["job_id"]
                and aware_datetime(intent["issued_at"])
                <= aware_datetime(r["data"]["started_at"]),
                "worker_job_or_issue_time_mismatch",
            )
    if complete:
        _need(
            intents
            and all(
                (root / OP / "dispatches" / n / "before.json").is_file()
                for n in intents
            ),
            "each_private_dispatch_must_be_anchored",
        )
        finished = 0
        for n, intent in intents.items():
            d = _folder(root, OP / "dispatches" / n)
            sched = contained_path(root, d / "scheduler.json")
            pin = contained_path(root, d / "scheduler.sha256")
            _need(
                file_sha256(sched) == pin.read_text()
                and _object(sched)["job_id"] == intent["job_id"],
                "immutable_scheduler_receipt_required",
            )
            observed = _object(sched)
            for receipt in result["receipts"]:
                r = receipt["record"]
                if r["kind"] == "attempt" and r["job_nonce"] == n:
                    _need(
                        aware_datetime(observed["started_at"])
                        <= aware_datetime(r["data"]["started_at"])
                        <= aware_datetime(observed["ended_at"]),
                        "attempt_outside_school_job",
                    )
            if observed["state"] == "COMPLETED" and observed["exit_code"] == "0:0":
                finished += 1
            for f in (sched, pin):
                evidence[str(f.relative_to(root))] = file_sha256(f)
        _need(finished > 0, "no_successful_scheduler_job")
    return result, partial, evidence


def dispatch_bytes(root, nonce):
    """Return a signed, confidential request for a trusted live stream; never write it to the school spool."""
    root, gate, binding = _method(root)
    _need(
        not (root / ex.G6).exists() and nonce in _jobs(root),
        "unknown_or_closed_dispatch",
    )
    p = _folder(root, OP / "dispatches" / nonce)
    with ex.lock(p):
        result, _, _ = _recover(root, gate, binding, complete=False)
        _need(
            all(r["record"]["job_nonce"] != nonce for r in result["receipts"]),
            "worker_nonce_already_used_request_new_job",
        )
        _immutable(p / "before.json", canonical(result["hashes"]))
        payload = {
            "binding": binding,
            "auth_key": _secret(root, gate),
            "job_nonce": nonce,
            "run_config_id": result["run_config_id"],
            "receipts": result["receipts"],
        }
        return _sign(root, gate, payload)


def _summary(root, gate, binding, checked_at):
    result, partial, evidence = _recover(root, gate, binding, complete=True)
    predictions = b"".join(canonical(p) + b"\n" for p in result["predictions"])
    pred = OUTPUT / "predictions.jsonl"
    data = {
        "protocol_id": ex.PROTOCOL,
        "schema_version": 1,
        "gate_id": "G6",
        "status": "passed",
        "execution_mode": "sealed_ssd_v24",
        "run_config_id": result["run_config_id"],
        "parent_plan_path": gate["parent_plan_path"],
        "parent_plan_sha256": gate["parent_plan_sha256"],
        "g5a_path": ex.G5A,
        "g5a_sha256": binding["freeze_sha256"],
        "predictions_path": str(pred),
        "predictions_sha256": digest(predictions),
        "terminal_count": len(result["predictions"]),
        "error_count": sum(p["status"] == "error" for p in result["predictions"]),
        "ciphertexts": result["hashes"],
        "partial_ciphertexts": partial,
        "scheduler_evidence": evidence,
        "checked_at": checked_at,
        "human_decisions_required_before_answer_release": "G5b",
    }
    return data, predictions


def publish_complete(root):
    root, gate, binding = _method(root)
    dest = _folder(root, OUTPUT, create=True)
    with ex.lock(dest):
        path = contained_path(root, ex.G6)
        if path.exists():
            return load_complete(root, path)
        current = datetime.now(timezone.utc).isoformat()
        data, predictions = _summary(root, gate, binding, current)
        _immutable(dest / "predictions.jsonl", predictions)
        sig = dest / "complete.cms"
        if sig.exists():
            previous = verify_request(
                sig.read_bytes(),
                _certificate(root, gate, "issuer").read_bytes(),
                OPENSSL,
            )
            data["checked_at"] = previous["checked_at"]
            _need(data == previous, "inconsistent_pending_finalization")
        else:
            _immutable(sig, _sign(root, gate, data))
        record = {**data, "signature_sha256": file_sha256(sig)}
        _immutable(path, canonical(record))
        return record


def load_complete(root, gate_path):
    root, gate, binding = _method(root)
    ex._same_gate_path(root, gate_path, ex.G6)
    data = _object(contained_path(root, ex.G6))
    sig = contained_path(root, OUTPUT / "complete.cms")
    _need(
        data.get("signature_sha256") == file_sha256(sig), "signed_finalization_required"
    )
    signed = verify_request(
        sig.read_bytes(), _certificate(root, gate, "issuer").read_bytes(), OPENSSL
    )
    _need(
        signed == {k: v for k, v in data.items() if k != "signature_sha256"}
        and signed["g5a_sha256"] == binding["freeze_sha256"]
        and signed["terminal_count"] == 4800
        and signed["protocol_id"] == ex.PROTOCOL
        and signed["execution_mode"] == "sealed_ssd_v24"
        and signed["gate_id"] == "G6"
        and signed["status"] == "passed"
        and signed["predictions_path"] == str(OUTPUT / "predictions.jsonl")
        and signed["human_decisions_required_before_answer_release"] == "G5b"
        and aware_datetime(gate["checked_at"])
        <= aware_datetime(signed["checked_at"])
        <= datetime.now(timezone.utc),
        "sealed_finalization_changed",
    )
    _need(
        digest(canonical(binding)) == data["run_config_id"]
        and file_sha256(contained_path(root, data["predictions_path"]))
        == data["predictions_sha256"],
        "final_predictions_changed",
    )
    blobs, partial = read_spool(_folder(root, OP / "ciphertexts"))
    _need(
        {n: digest(b) for n, b in blobs.items()} == data["ciphertexts"]
        and partial == data["partial_ciphertexts"],
        "sealed_final_spool_changed",
    )
    for rel, h in data["scheduler_evidence"].items():
        _need(
            file_sha256(contained_path(root, rel)) == h,
            "sealed_scheduler_evidence_changed",
        )
    return data
