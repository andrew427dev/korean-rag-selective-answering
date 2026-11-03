"""SSD-side witness for an integrated synthetic storage canary. No research gate is issued."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import tempfile

from . import sealed_basis_v24 as basis
from . import execution_v24 as ex
from .evaluation_contracts import aware_datetime
from .sealed_receive_v24 import decryptor, verify_checkpoint, _only_private_file
from .sealed_school_preflight_v24 import verify_storage
from .sealed_worker_v24 import (
    canonical,
    digest,
    source_digest,
    verify_request,
    OBJECT,
    PENDING,
    MAX_BLOB,
    PROTOCOL,
)

ROOT = Path(__file__).resolve().parents[2]
OPENSSL = "/opt/homebrew/bin/openssl"


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _read(path, maximum=MAX_BLOB):
    path = basis._local(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(fd)
        _need(
            stat.S_ISREG(st.st_mode)
            and st.st_nlink == 1
            and 0 <= st.st_size <= maximum,
            "invalid_canary_evidence_file",
        )
        data = f.read(maximum + 1)
        _need(len(data) == st.st_size, "canary_evidence_changed")
        return data


def _private_dir(path):
    path = basis._local(path)
    st = path.lstat()
    _need(
        stat.S_ISDIR(st.st_mode) and not st.st_mode & 0o077,
        "private_ssd_directory_required",
    )
    return path


def _save(path, data):
    # Atomic/no overwrite. Private retry artifacts are either identical or explicitly rejected.
    _private_dir(path.parent)
    if path.exists():
        _need(_read(path) == data, "canary_artifact_conflict")
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            _need(_read(path) == data, "canary_artifact_conflict")
        folder = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _expected(request, issuer, recipient):
    challenge = request["challenge"]
    _need(
        request["format"] == "sealed-public-preflight-v1"
        and request["real_inputs_allowed"] is False
        and request["origin_gate_sha256"] == basis.PILOT_SHA
        and re.fullmatch("[0-9a-f]{32,64}", challenge)
        and aware_datetime(request["issued_at"]) <= datetime.now(timezone.utc)
        and source_digest(ROOT) == request["release_sha256"]
        and ex.digest(ex.code_hashes(ROOT)) == request["method_sha256"]
        and digest(_read(issuer, 4000)) == request["issuer_sha256"]
        and digest(_read(recipient, 4000)) == request["recipient_sha256"]
        and request["issuer_sha256"] != request["recipient_sha256"],
        "preflight_challenge_release_or_certificates_changed",
    )
    ids = [
        "synthetic-canary-" + digest((challenge + "/" + str(i)).encode())[:32]
        for i in range(2)
    ]
    return [{"query_id": q, "strategy": s} for q in ids for s in "ABCD"]


def _binding(request, secret, tasks):
    return {
        "protocol": PROTOCOL,
        "run_id": "canary-" + request["challenge"],
        "mode": "synthetic",
        "freeze_sha256": ex.digest(request),
        "source_sha256": request["release_sha256"],
        "issuer_sha256": request["issuer_sha256"],
        "recipient_sha256": request["recipient_sha256"],
        "auth_key_sha256": digest(bytes.fromhex(secret)),
        "tasks": tasks,
    }


def _sign(data, issuer, key, openssl):
    issuer = basis._local(issuer)
    key = basis._local(key)
    _only_private_file(key)
    result = subprocess.run(
        [
            openssl,
            "cms",
            "-sign",
            "-nodetach",
            "-binary",
            "-noattr",
            "-md",
            "sha256",
            "-outform",
            "DER",
            "-signer",
            str(issuer),
            "-inkey",
            str(key),
        ],
        input=canonical(data),
        capture_output=True,
        timeout=45,
    )
    _need(
        result.returncode == 0
        and verify_request(result.stdout, _read(issuer, 4000), openssl) == data,
        "operator_signature_failed",
    )
    return result.stdout


def _envelope(plan, stage, receipts=()):
    return {
        "binding": plan["binding"],
        "run_config_id": digest(canonical(plan["binding"])),
        "auth_key": plan["auth_key"],
        "job_nonce": plan["nonces"][stage],
        "receipts": list(receipts),
    }


def prepare(request, operator, issuer, signing_key, recipient, openssl=OPENSSL):
    operator = _private_dir(operator)
    tasks = _expected(request, issuer, recipient)
    planfile = operator / "dispatch.json"
    if not planfile.exists():
        secret = secrets.token_hex(32)
        _save(
            planfile,
            canonical(
                {
                    "binding": _binding(request, secret, tasks),
                    "auth_key": secret,
                    "nonces": {
                        s: secrets.token_hex(16)
                        for s in ("interrupt", "control", "resume")
                    },
                }
            ),
        )
    plan = _plan(request, operator, issuer, recipient)
    for phase in ("interrupt", "control"):
        _save(
            operator / (phase + "-request.cms"),
            _sign(_envelope(plan, phase), issuer, signing_key, openssl),
        )
    return plan["nonces"]


def _plan(request, operator, issuer, recipient):
    tasks = _expected(request, issuer, recipient)
    raw = operator / "dispatch.json"
    _only_private_file(raw)
    plan = json.loads(_read(raw))
    _need(
        re.fullmatch("[0-9a-f]{64}", plan["auth_key"])
        and plan["binding"] == _binding(request, plan["auth_key"], tasks)
        and set(plan["nonces"]) == {"interrupt", "resume", "control"}
        and len(set(plan["nonces"].values())) == 3
        and all(re.fullmatch("[0-9a-f]{32}", n) for n in plan["nonces"].values()),
        "operator_dispatch_changed",
    )
    return plan


def _scanner(plan, request):
    # Concrete full markers include the canary IDs and actual synthetic model text.
    values = [
        "synthetic-private-question",
        "synthetic-private-passage",
        "synthetic-private-answer",
        plan["binding"]["run_id"],
        plan["auth_key"],
        "raw_gate_output",
        "timing_ms",
    ]
    values.extend(t["query_id"] for t in plan["binding"]["tasks"])
    markers = [v.encode() for v in values] + [bytes.fromhex(plan["auth_key"])]

    def scan(data):
        _need(
            not any(marker in data for marker in markers),
            "plaintext_canary_marker_detected",
        )

    return scan


def _spool(path, scan):
    data, hashes = {}, {}
    _need(path.is_dir() and not path.is_symlink(), "invalid_canary_spool")
    for child in path.iterdir():
        name = child.name
        _need(
            OBJECT.fullmatch(name) or PENDING.fullmatch(name),
            "unexpected_canary_spool_file",
        )
        raw = _read(child)
        scan(name.encode())
        scan(raw)
        hashes[name] = digest(raw)
        if OBJECT.fullmatch(name):
            data[name] = raw
    return data, hashes


def _capture(root, stage, expected_scheduler_sha, request, plan):
    folder = basis._local(root) / stage
    required = {"scheduler.json", "stdout.log", "stderr.log", "spool"}
    if stage == "resume":
        required.add("control")
    _need(
        folder.is_dir()
        and not folder.is_symlink()
        and set(p.name for p in folder.iterdir()) == required,
        "unexpected_canary_evidence_members",
    )
    raw = _read(folder / "scheduler.json")
    _need(
        digest(raw) == basis._hash(expected_scheduler_sha),
        "independent_scheduler_hash_mismatch",
    )
    info = json.loads(raw)
    job = info["job_id"]
    start, end = aware_datetime(info["started_at"]), aware_datetime(info["ended_at"])
    _need(
        isinstance(job, str)
        and re.fullmatch("[1-9][0-9]*", job)
        and aware_datetime(request["issued_at"])
        <= start
        <= end
        <= datetime.now(timezone.utc),
        "invalid_school_canary_schedule",
    )
    _need(
        re.fullmatch("gpu[0-9]+-pod-" + job, info["hostname"]),
        "invalid_canary_job_node",
    )
    if stage == "interrupt":
        _need(
            info["state"] in ("FAILED", "CANCELLED")
            and re.fullmatch("[0-9]+:[0-9]+", info["exit_code"])
            and info["exit_code"] != "0:0",
            "intentional_stop_job_required",
        )
    else:
        _need(
            info["state"] == "COMPLETED" and info["exit_code"] == "0:0",
            "successful_canary_job_required",
        )
    scan = _scanner(plan, request)
    blobs = {n: _read(folder / n) for n in ("stdout.log", "stderr.log")}
    for blob in (raw, *blobs.values()):
        scan(blob)
    json_stdout = []
    for line in blobs["stdout.log"].splitlines():
        try:
            value = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(value, dict):
            json_stdout.append(value)
    if stage == "interrupt":
        _need(
            {
                "canary_event": "forced_stop",
                "request_sha256": ex.digest(request),
                "job_nonce": plan["nonces"]["interrupt"],
            }
            in json_stdout,
            "forced_stop_event_missing",
        )
    else:
        expected = {
            "worker_status": "finished",
            "terminal_count": len(plan["binding"]["tasks"]),
        }
        _need(
            json_stdout.count(expected) == 2, "control_and_resumed_completion_required"
        )
    log_sha = {n: digest(b) for n, b in blobs.items()}
    _need(info.get("log_sha256") == log_sha, "scheduler_log_content_mismatch")
    inventory = info.get("spool_inventory_sha256")
    required_spools = {"spool", "control"} if stage == "resume" else {"spool"}
    _need(
        isinstance(inventory, dict)
        and set(inventory) == required_spools
        and all(
            isinstance(h, str) and OBJECT.fullmatch(h + ".cms")
            for h in inventory.values()
        ),
        "independent_spool_inventory_required",
    )
    return {
        "job": job,
        "start": start,
        "end": end,
        "scheduler_sha": digest(raw),
        "log_sha": log_sha,
        "inventories": inventory,
        "folder": folder,
        "scan": scan,
    }


def _checkpoint(plan, ciphertexts, nonces, previous, decrypt, complete):
    tasks = plan["binding"]["tasks"]
    hits = {
        t["query_id"]: {
            "query_id": t["query_id"],
            "document_ids": ["0", "1", "2"],
            "scores": [0.86, 0.72, 0.51],
        }
        for t in tasks
    }
    return verify_checkpoint(
        binding=plan["binding"],
        fixed_tasks=tasks,
        hits=hits,
        issued_nonces=nonces,
        auth_key=plan["auth_key"],
        ciphertexts=ciphertexts,
        previous_hashes=previous,
        decrypt=decrypt,
        require_complete=complete,
    )


def _job_records(cp, schedules):
    for receipt in cp["receipts"]:
        r = receipt["record"]
        if r["kind"] == "attempt":
            sched = schedules[r["job_nonce"]]
            stamp = aware_datetime(r["data"]["started_at"])
            # sacct commonly reports whole seconds. Do not discard real sub-second events.
            _need(
                r["data"]["scheduler_job_id"] == sched["job"]
                and sched["start"] <= stamp < sched["end"] + timedelta(seconds=1),
                "canary_attempt_job_mismatch",
            )


def _early(request, operator, captured, expected_sha, plan, decrypt):
    early = _capture(captured, "interrupt", expected_sha, request, plan)
    blobs, all_hashes = _spool(early["folder"] / "spool", early["scan"])
    _need(
        digest(canonical(all_hashes)) == early["inventories"]["spool"],
        "interrupt_spool_inventory_changed",
    )
    nonce = plan["nonces"]["interrupt"]
    cp = _checkpoint(plan, blobs, {nonce}, {}, decrypt, False)
    _job_records(cp, {nonce: early})
    _need(
        0 < cp["count"]["terminals"] < cp["count"]["tasks"]
        and cp["count"]["failures"] == 0,
        "partial_but_nonempty_canary_required",
    )
    first = next(
        (
            r
            for r in cp["receipts"]
            if r["record"]["kind"] == "terminal" and r["record"]["sequence"] == 0
        ),
        None,
    )
    _need(first is not None, "first_canary_terminal_missing")
    proof = {
        "request_sha256": ex.digest(request),
        "interrupt_scheduler_sha256": expected_sha,
        "first_object": first["name"],
        "first_sha256": first["sha256"],
        "hashes": cp["hashes"],
        "all_object_hashes": all_hashes,
        "log_hashes": early["log_sha"],
        "checkpoint_sha256": digest(canonical(cp)),
    }
    return early, cp, proof


def anchor(
    request,
    operator,
    captures,
    issuer,
    signing_key,
    recipient,
    decryption_key,
    interrupt_sha,
    openssl=OPENSSL,
):
    operator = _private_dir(operator)
    plan = _plan(request, operator, issuer, recipient)
    decrypt = decryptor(basis._local(decryption_key), openssl)
    _, cp, proof = _early(request, operator, captures, interrupt_sha, plan, decrypt)
    path = operator / "interrupt-witness.json"
    if path.exists():
        old = json.loads(_read(path))
        _need(old["proof"] == proof, "pre_resume_witness_changed")
    else:
        _save(
            path,
            canonical(
                {"observed_at": datetime.now(timezone.utc).isoformat(), "proof": proof}
            ),
        )
    _save(
        operator / "resume-request.cms",
        _sign(_envelope(plan, "resume", cp["receipts"]), issuer, signing_key, openssl),
    )
    return {
        "first_sha256": proof["first_sha256"],
        "interrupted_terminals": cp["count"]["terminals"],
    }


def attest(
    request,
    operator,
    captures,
    issuer,
    signing_key,
    recipient,
    decryption_key,
    interrupt_sha,
    resume_sha,
    openssl=OPENSSL,
):
    operator = _private_dir(operator)
    plan = _plan(request, operator, issuer, recipient)
    decrypt = decryptor(basis._local(decryption_key), openssl)
    early, old, proof = _early(
        request, operator, captures, interrupt_sha, plan, decrypt
    )
    witness = json.loads(_read(operator / "interrupt-witness.json"))
    _need(witness["proof"] == proof, "pre_resume_witness_changed")
    issuer_bytes = _read(issuer, 4000)
    for phase in ("interrupt", "control", "resume"):
        signed = verify_request(
            _read(operator / (phase + "-request.cms")), issuer_bytes, openssl
        )
        _need(
            signed
            == _envelope(plan, phase, old["receipts"] if phase == "resume" else ()),
            "issued_canary_envelope_changed",
        )
    resumed = _capture(captures, "resume", resume_sha, request, plan)
    _need(
        early["job"] != resumed["job"]
        and early["end"] <= aware_datetime(witness["observed_at"]) <= resumed["start"],
        "resume_started_before_independent_first_witness",
    )
    rblobs, rhashes = _spool(resumed["folder"] / "spool", resumed["scan"])
    cblobs, chashes = _spool(resumed["folder"] / "control", resumed["scan"])
    _need(
        all(rhashes.get(name) == h for name, h in proof["all_object_hashes"].items()),
        "checkpoint_changed_or_removed",
    )
    _need(
        digest(canonical(rhashes)) == resumed["inventories"]["spool"]
        and digest(canonical(chashes)) == resumed["inventories"]["control"],
        "resume_spool_inventory_changed",
    )
    rnonce, cnonce, inonce = (
        plan["nonces"][x] for x in ("resume", "control", "interrupt")
    )
    rc = _checkpoint(plan, rblobs, {inonce, rnonce}, old["hashes"], decrypt, True)
    cc = _checkpoint(plan, cblobs, {cnonce}, {}, decrypt, True)
    _job_records(rc, {inonce: early, rnonce: resumed})
    _job_records(cc, {cnonce: resumed})
    _need(
        rc["count"]["failures"] == cc["count"]["failures"] == 0, "canary_worker_failure"
    )
    _need(
        any(
            r["record"]["kind"] == "terminal" and r["record"]["job_nonce"] == rnonce
            for r in rc["receipts"]
        ),
        "resume_did_not_finish_a_missing_task",
    )
    for a, b in zip(rc["predictions"], cc["predictions"], strict=True):
        _need(
            {k: v for k, v in a.items() if k != "timing_ms"}
            == {k: v for k, v in b.items() if k != "timing_ms"}
            and a["status"] == "answer"
            and a["answer_text"] == "synthetic-private-answer",
            "control_result_mismatch",
        )
    blob = rblobs[proof["first_object"]]
    altered = bytearray(blob)
    altered[-1] ^= 1
    try:
        decrypt(bytes(altered))
    except ValueError as exc:
        _need(
            str(exc) == "sealed_cipher_authentication_failed", "unexpected_tamper_error"
        )
    else:
        raise ValueError("altered_cipher_was_accepted")
    report = {
        "format": "sealed-integrated-storage-v1",
        "request_sha256": ex.digest(request),
        "release_sha256": request["release_sha256"],
        "issuer_sha256": request["issuer_sha256"],
        "recipient_sha256": request["recipient_sha256"],
        "real_inputs_used": False,
        "normal_verified": cc["count"]["terminals"],
        "resumed_verified": rc["count"]["terminals"],
        "plaintext_matches": 0,
        "tamper_rejected": True,
        "first_ciphertext_unchanged": True,
        "interrupt_job": early["job"],
        "resume_job": resumed["job"],
        "interrupt_started_at": early["start"].isoformat(),
        "interrupt_ended_at": early["end"].isoformat(),
        "resume_started_at": resumed["start"].isoformat(),
        "resume_ended_at": resumed["end"].isoformat(),
        "interrupt_scheduler_sha256": interrupt_sha,
        "resume_scheduler_sha256": resume_sha,
        "resume_checkpoint_sha256": digest(canonical(rc)),
        "control_checkpoint_sha256": digest(canonical(cc)),
        "first_cipher_before": proof["first_sha256"],
        "first_cipher_after": digest(blob),
    }
    signed = _sign(report, issuer, signing_key, openssl)
    _need(
        verify_storage(request, signed, issuer_bytes, openssl) == report,
        "school_storage_attestation_mismatch",
    )
    _save(operator / "storage-attestation.cms", signed)
    return report
