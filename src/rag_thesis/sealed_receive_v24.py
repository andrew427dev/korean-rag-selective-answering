"""Validate sealed school checkpoints on the trusted SSD. This never issues G5a or G6."""

from datetime import datetime, timezone
from pathlib import Path
import os
import stat
import subprocess
import tempfile

from .contracts import Prediction
from .evaluation_contracts import aware_datetime
from .execution_v24 import _check_decision
from .experiment_runtime import checked_measurement
from .protocol_v23 import contained_path
from .sealed_basis_v24 import PROJECT
from .sealed_worker_v24 import (
    OBJECT,
    PENDING,
    MAX_BLOB,
    canonical,
    digest,
    ReceiptValidator,
)


def _only_private_file(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_mode & 0o077:
        raise ValueError("private_regular_file_required")


def decryptor(key, openssl):
    """Return plaintext in memory only if OpenSSL completed AEAD authentication."""
    key = Path(key)
    _only_private_file(key)

    def decrypt(cipher):
        result = subprocess.run(
            [
                openssl,
                "cms",
                "-decrypt",
                "-binary",
                "-inform",
                "DER",
                "-inkey",
                str(key),
            ],
            input=cipher,
            capture_output=True,
            timeout=45,
        )
        if result.returncode != 0:
            raise ValueError("sealed_cipher_authentication_failed")
        return result.stdout

    return decrypt


def read_spool(path):
    """Read a local copy of the explicit spool. Refuse symlinks/devices/special names."""
    result, partials = {}, {}
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in sorted(os.listdir(fd)):
            if not (OBJECT.fullmatch(name) or PENDING.fullmatch(name)):
                raise ValueError("unexpected_sealed_file")
            child = os.open(
                name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
            )
            with os.fdopen(child, "rb") as handle:
                st = os.fstat(handle.fileno())
                if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_BLOB:
                    raise ValueError("invalid_sealed_file")
                data = handle.read(MAX_BLOB + 1)
                if len(data) != st.st_size:
                    raise ValueError("sealed_file_changed_during_read")
            if OBJECT.fullmatch(name):
                result[name] = data
            else:
                partials[name] = digest(data)
    finally:
        os.close(fd)
    return result, partials


def verify_checkpoint(
    *,
    binding,
    fixed_tasks,
    hits,
    issued_nonces,
    auth_key,
    ciphertexts,
    previous_hashes,
    decrypt,
    require_complete=False,
):
    """The task list, nonces, hits and previous hashes must come from the trusted controller."""
    tasks = [(task["query_id"], task["strategy"]) for task in binding["tasks"]]
    if (
        binding["tasks"] != fixed_tasks
        or not tasks
        or len(set(tasks)) != len(tasks)
        or any(s not in ("A", "B", "C", "D") for _, s in tasks)
    ):
        raise ValueError("frozen_tasks_changed")
    if not previous_hashes.keys() <= ciphertexts.keys() or any(
        digest(ciphertexts[name]) != h for name, h in previous_hashes.items()
    ):
        raise ValueError("sealed_checkpoint_rollback")
    qs = {q for q, _ in tasks}
    if binding["mode"] == "school" and (len(tasks) != 4800 or len(qs) != 1200):
        raise ValueError("full_cohort_required")
    if not qs <= hits.keys():
        raise ValueError("frozen_retrieval_hits_missing")
    validator = ReceiptValidator(binding, auth_key)
    receipts = []
    for name, cipher in sorted(ciphertexts.items()):
        receipts.append(validator.verify(decrypt(cipher), cipher, name))
    measurements, attempts, terminals, failures = {}, {}, {}, set()
    attempted_ids = set()
    for receipt in receipts:
        record = receipt["record"]
        nonce, seq, kind = record["job_nonce"], record["sequence"], record["kind"]
        if nonce not in issued_nonces:
            raise ValueError("unissued_worker_nonce")
        data = record["data"]
        if kind == "measurement":
            query_id = data["query_id"]
            expected = checked_measurement(
                query_id,
                list(zip(data["document_ids"], data["remeasured_scores"], strict=True)),
                hits[query_id],
                data["retrieval_ms"],
            )
            if expected != data or query_id in measurements:
                raise ValueError("sealed_measurement_mismatch")
            measurements[query_id] = data
        if kind == "attempt":
            aid = record["attempt_id"]
            if (
                (seq, nonce) in attempts
                or aid in attempted_ids
                or aware_datetime(data["started_at"]) > datetime.now(timezone.utc)
            ):
                raise ValueError("sealed_attempt_invalid")
            attempts[seq, nonce] = aid
            attempted_ids.add(aid)
        if kind == "terminal":
            if seq in terminals:
                raise ValueError("duplicate_sealed_terminal")
            terminals[seq] = record
        if kind == "failure":
            failures.add((seq, nonce))
    for receipt in receipts:
        record = receipt["record"]
        if record["kind"] in ("failure", "terminal"):
            attempt = (record["sequence"], record["job_nonce"])
            if attempts.get(attempt) != record["attempt_id"] or (
                record["kind"] == "terminal" and attempt in failures
            ):
                raise ValueError("sealed_attempt_lineage_mismatch")
    predictions = []
    for seq, terminal in sorted(terminals.items()):
        row = Prediction(**terminal["data"]["prediction"])
        if row.query_id not in measurements:
            raise ValueError("sealed_terminal_without_measurement")
        _check_decision(row, measurements[row.query_id])
        predictions.append(terminal["data"]["prediction"])
    if len(measurements) != len(qs) and (attempts or terminals):
        raise ValueError("sealed_measurements_incomplete_before_generation")
    if require_complete and (
        len(terminals) != len(tasks)
        or sum(row["error_type"] == "timeout" for row in predictions) >= 2
    ):
        raise ValueError("incomplete_or_timeout_stopped_run")
    return {
        "mode": binding["mode"],
        "run_config_id": digest(canonical(binding)),
        "receipts": receipts,
        "hashes": {r["name"]: r["sha256"] for r in receipts},
        "predictions": predictions,
        "count": {
            "tasks": len(tasks),
            "measurements": len(measurements),
            "attempts": len(attempts),
            "terminals": len(terminals),
            "failures": len(failures),
        },
        "human_release_authorized": False,
    }


def save_private_checkpoint(path, checkpoint):
    """Idempotently publish one checkpoint inside an existing private SSD directory."""
    path = contained_path(PROJECT, Path(path))
    config = checkpoint["run_config_id"]
    if (
        len(config) != 64
        or any(c not in "0123456789abcdef" for c in config)
        or checkpoint.get("human_release_authorized") is not False
    ):
        raise ValueError("invalid_checkpoint_scope")
    if checkpoint["mode"] == "school":
        expected = PROJECT / "output/research-private/sealed-checkpoints-v24" / config
        if path.parent != expected:
            raise ValueError("operator_checkpoint_path_required")
    elif checkpoint["mode"] == "synthetic":
        # Local rehearsal may use a disposable isolated run inside the project's own TMPDIR.
        relative = path.relative_to(PROJECT)
        if (
            len(relative.parts) != 4
            or relative.parts[0] != "tmp"
            or not relative.parts[1].startswith("sealed-receiver-")
            or relative.parts[2] != "operator-checkpoints"
        ):
            raise ValueError("operator_checkpoint_path_required")
    else:
        raise ValueError("invalid_checkpoint_mode")
    if (
        not path.parent.is_dir()
        or path.parent.is_symlink()
        or path.parent.stat().st_mode & 0o077
    ):
        raise ValueError("protected_ssd_directory_required")
    data = canonical(checkpoint)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".checkpoint-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            _only_private_file(path)
            if path.read_bytes() != data:
                raise ValueError("checkpoint_already_exists_with_other_content")
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)
