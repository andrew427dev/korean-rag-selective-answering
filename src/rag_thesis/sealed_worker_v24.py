"""Sealed worker. Signed requests and plaintext records are only ever held in memory."""

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import hmac
import json
import os
import platform
from pathlib import Path
import re
import stat
import subprocess
from uuid import uuid4

from .journal import _unique_object, _validate
from .strategies import run_strategy

PROTOCOL = "hufs-sealed-worker-v1"
TAU = 0.6477861404418945
HASH = re.compile(r"[0-9a-f]{64}")
NONCE = re.compile(r"[0-9a-f]{32}")
OBJECT = re.compile(r"[0-9a-f]{64}\.cms")
PENDING = re.compile(r"\.partial-[0-9a-f]{32}")
MAX_BLOB = 8 * 1024 * 1024


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return json.loads(
        data,
        object_pairs_hook=_unique_object,
        parse_constant=lambda _: _check(False, "invalid_number"),
    )


def source_digest(root):
    """Called by the trusted controller and worker before any private operation."""
    root = Path(root)
    names = []
    for pattern in (
        "src/rag_thesis/*.py",
        "prompts/*.txt",
        "scripts/sealed_worker_v24.py",
        "scripts/sealed_canary_v24.py",
    ):
        matches = sorted(root.glob(pattern))
        _check(matches, "missing_worker_sources")
        names.extend(matches)
    hashes = {}
    for path in names:
        _check(
            not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
            "unexpected_source_link",
        )
        hashes[str(path.relative_to(root))] = digest(path.read_bytes())
    return digest(canonical(hashes))


def _cms(args, data, certificate, openssl):
    """Pass the already-pinned certificate bytes through a kernel fd, never a mutable cert path."""
    _check(
        0 < len(certificate) <= 4000
        and certificate.count(b"-----BEGIN ") == 1
        and certificate.strip().startswith(b"-----BEGIN CERTIFICATE-----")
        and certificate.strip().endswith(b"-----END CERTIFICATE-----")
        and b"PRIVATE KEY" not in certificate,
        "single_public_certificate_required",
    )
    read_fd, write_fd = os.pipe()
    try:
        _check(
            os.write(write_fd, certificate) == len(certificate),
            "certificate_pipe_error",
        )
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)
    try:
        cert_fd = f"/dev/fd/{read_fd}"
        cmd = [
            openssl,
            "cms",
            *[cert_fd if value == "{cert}" else value for value in args],
        ]
        result = subprocess.run(
            cmd, input=data, capture_output=True, pass_fds=(read_fd,), timeout=45
        )
    finally:
        os.close(read_fd)
    _check(result.returncode == 0, "cms_operation_failed")
    return result.stdout


def verify_request(signed, issuer, openssl):
    _check(0 < len(signed) <= 64 * 1024 * 1024, "invalid_signed_request_size")
    payload = _cms(
        [
            "-verify",
            "-binary",
            "-inform",
            "DER",
            "-nointern",
            "-noverify",
            "-certfile",
            "{cert}",
        ],
        signed,
        issuer,
        openssl,
    )
    return _json(payload)


def _encrypt(payload, recipient, openssl):
    return _cms(
        [
            "-encrypt",
            "-binary",
            "-outform",
            "DER",
            "-aes-256-gcm",
            "-recip",
            "{cert}",
            "-keyopt",
            "rsa_padding_mode:oaep",
            "-keyopt",
            "rsa_oaep_md:sha256",
        ],
        payload,
        recipient,
        openssl,
    )


def _mac(secret, namespace, value):
    return hmac.new(
        secret, namespace.encode() + b"\x00" + canonical(value), hashlib.sha256
    ).hexdigest()


def _slot(secret, run_config, kind, sequence, nonce):
    # Stable names for terminal/measurement, distinct names for every attempted Job.
    coords = [run_config, kind, sequence]
    if kind in ("attempt", "failure"):
        coords.append(nonce)
    return _mac(secret, "slot", coords) + ".cms"


def _fd_digest(directory, name, maximum=MAX_BLOB, links=None):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as source:
        s = os.fstat(fd)
        _check(
            stat.S_ISREG(s.st_mode)
            and s.st_size <= maximum
            and (s.st_nlink == 1 or links == {(s.st_dev, s.st_ino): s.st_nlink}),
            "invalid_cipher_file",
        )
        raw = source.read(maximum + 1)
    _check(len(raw) == s.st_size and len(raw) <= maximum, "cipher_size_changed")
    return digest(raw)


@contextmanager
def _locked_spool(path):
    path = Path(path)
    _check(
        path.is_absolute() and path == path.resolve(strict=True), "invalid_spool_path"
    )
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield directory
    finally:
        os.close(directory)


def _commit(directory, name, cipher):
    # A partially written temporary is ciphertext. Its presence never signifies completion.
    pending = ".partial-" + uuid4().hex
    fd = os.open(
        pending,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=directory,
    )
    with os.fdopen(fd, "wb") as target:
        target.write(cipher)
        target.flush()
        os.fsync(target.fileno())
    os.link(
        pending, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False
    )
    os.fsync(directory)
    os.unlink(pending, dir_fd=directory)
    os.fsync(directory)


def _validate_plan(request, pins, nonce, mode):
    _check(
        type(request) is dict
        and set(request)
        == {"binding", "run_config_id", "job_nonce", "auth_key", "receipts"},
        "invalid_request",
    )
    binding = request["binding"]
    _check(
        type(binding) is dict
        and set(binding)
        == {
            "protocol",
            "mode",
            "run_id",
            "freeze_sha256",
            "source_sha256",
            "issuer_sha256",
            "recipient_sha256",
            "auth_key_sha256",
            "tasks",
        },
        "invalid_binding",
    )
    _check(
        binding["protocol"] == PROTOCOL
        and binding["mode"] == mode
        and mode in ("synthetic", "school")
        and binding["run_id"]
        and bool(HASH.fullmatch(binding["freeze_sha256"])),
        "invalid_run_identity",
    )
    _check(
        all(binding[k] == v for k, v in pins.items())
        and request["run_config_id"] == digest(canonical(binding)),
        "binding_pin_mismatch",
    )
    _check(
        NONCE.fullmatch(nonce) and request["job_nonce"] == nonce, "incorrect_job_nonce"
    )
    _check(HASH.fullmatch(request["auth_key"]), "invalid_auth_key")
    secret = bytes.fromhex(request["auth_key"])
    _check(digest(secret) == binding["auth_key_sha256"], "invalid_auth_key")
    tasks = binding["tasks"]
    _check(type(tasks) is list and tasks and len(tasks) <= 4800, "invalid_task_count")
    keys = []
    for task in tasks:
        _check(
            type(task) is dict
            and set(task) == {"query_id", "strategy"}
            and isinstance(task["query_id"], str)
            and task["query_id"]
            and task["strategy"] in ("A", "B", "C", "D"),
            "invalid_task",
        )
        keys.append((task["query_id"], task["strategy"]))
    _check(len(keys) == len(set(keys)), "duplicate_task")
    if mode == "school":
        _check(
            len(keys) == 4800 and len({q for q, _ in keys}) == 1200,
            "fixed_cohort_required",
        )
    return binding, secret, keys


def _record_binding(record, binding, keys, secret, run_config, queries):
    required = {
        "protocol",
        "run_id",
        "run_config_id",
        "job_nonce",
        "kind",
        "sequence",
        "attempt_id",
        "data",
    }
    _check(type(record) is dict and set(record) == required, "invalid_record")
    kind, seq = record["kind"], record["sequence"]
    _check(
        record["protocol"] == PROTOCOL
        and record["run_id"] == binding["run_id"]
        and record["run_config_id"] == run_config
        and NONCE.fullmatch(record["job_nonce"])
        and type(seq) is int
        and seq >= 0,
        "record_identity_mismatch",
    )
    if kind == "measurement":
        _check(
            seq < len(queries)
            and record["attempt_id"] is None
            and record["data"]["query_id"] == queries[seq],
            "measurement_mismatch",
        )
    else:
        _check(
            kind in ("attempt", "terminal", "failure")
            and seq < len(keys)
            and NONCE.fullmatch(record["attempt_id"]),
            "attempt_identity_mismatch",
        )
        key = dict(zip(("query_id", "strategy"), keys[seq]))
        _check(record["data"]["key"] == key, "task_identity_mismatch")
        if kind == "terminal":
            from .contracts import Prediction

            prediction = Prediction(**record["data"]["prediction"])
            _validate(prediction)
            _check(
                (prediction.query_id, prediction.strategy) == keys[seq]
                and prediction.run_config_id == run_config,
                "terminal_identity_mismatch",
            )
    return _slot(secret, run_config, kind, seq, record["job_nonce"])


class ReceiptValidator:
    """SSD controller verifies the whole cohort with a single frozen binding digest."""

    def __init__(self, binding, auth_key):
        self.binding = binding
        self.secret = bytes.fromhex(auth_key)
        _check(digest(self.secret) == binding["auth_key_sha256"], "invalid_auth_key")
        self.run_config = digest(canonical(binding))
        self.keys = [(task["query_id"], task["strategy"]) for task in binding["tasks"]]
        self.queries = list(dict.fromkeys(q for q, _ in self.keys))

    def name(self, record):
        return _record_binding(
            record, self.binding, self.keys, self.secret, self.run_config, self.queries
        )

    def verify(self, plaintext, cipher, name):
        envelope = _json(plaintext)
        _check(
            isinstance(envelope, dict)
            and set(envelope) == {"record", "mac"}
            and hmac.compare_digest(
                envelope["mac"], _mac(self.secret, "record", envelope["record"])
            ),
            "record_authentication_failed",
        )
        _check(self.name(envelope["record"]) == name, "wrong_record_slot")
        return {"name": name, "sha256": digest(cipher), "record": envelope["record"]}


def validated_receipt(plaintext, cipher, name, binding, auth_key):
    """Convenience API for verification of one already decrypted object."""
    return ReceiptValidator(binding, auth_key).verify(plaintext, cipher, name)


def _previous(directory, receipts, validator, nonce):
    _check(isinstance(receipts, list), "invalid_receipts")
    expected = {}
    known = {k: {} for k in ("measurement", "attempt", "terminal", "failure")}
    for receipt in receipts:
        _check(
            isinstance(receipt, dict) and set(receipt) == {"name", "sha256", "record"},
            "invalid_receipt",
        )
        name = receipt["name"]
        record = receipt["record"]
        _check(
            validator.name(record) == name
            and name not in expected
            and record["job_nonce"] != nonce
            and HASH.fullmatch(receipt["sha256"]),
            "invalid_resume_receipt",
        )
        expected[name] = receipt["sha256"]
        bucket = known[record["kind"]]
        index = (
            (record["sequence"], record["job_nonce"])
            if record["kind"] in ("attempt", "failure")
            else record["sequence"]
        )
        _check(index not in bucket, "duplicate_resume_slot")
        bucket[index] = record
    names = set(os.listdir(directory))
    aliases = {}
    for name in names:
        _check(
            PENDING.fullmatch(name) or OBJECT.fullmatch(name), "unexpected_spool_name"
        )
        st = os.stat(name, dir_fd=directory, follow_symlinks=False)
        _check(
            stat.S_ISREG(st.st_mode) and st.st_size <= MAX_BLOB, "invalid_cipher_file"
        )
        key = (st.st_dev, st.st_ino)
        aliases.setdefault(key, []).append(name)
    own_links = {}
    for identity, local_names in aliases.items():
        st = os.stat(local_names[0], dir_fd=directory, follow_symlinks=False)
        # The brief link-before-unlink window of _commit can leave two owned names.
        _check(
            st.st_nlink == len(local_names)
            and (
                len(local_names) == 1
                or (
                    len(local_names) == 2
                    and sum(bool(PENDING.fullmatch(n)) for n in local_names) == 1
                )
            ),
            "external_cipher_hardlink",
        )
        for n in local_names:
            own_links[n] = {identity: len(local_names)}
    for name in names:
        if PENDING.fullmatch(name):
            # Reject special files. Leave all partial ciphertext as forensic evidence.
            continue
        else:
            _check(
                OBJECT.fullmatch(name) and name in expected,
                "unverified_existing_cipher",
            )
            _check(
                _fd_digest(directory, name, links=own_links[name]) == expected[name],
                "checkpoint_cipher_changed",
            )
    _check(set(expected) <= names, "checkpoint_cipher_missing")
    for record in [*known["terminal"].values(), *known["failure"].values()]:
        attempt = known["attempt"].get((record["sequence"], record["job_nonce"]))
        _check(
            attempt and attempt["attempt_id"] == record["attempt_id"],
            "orphan_terminal_or_failure",
        )
    return known


def run_sealed_request(
    signed,
    *,
    spool,
    issuer,
    recipient,
    issuer_sha256,
    recipient_sha256,
    source_sha256,
    job_nonce,
    mode,
    backend,
    openssl,
):
    """Only ciphertext is persisted. Never pass private inputs as scheduler argv/env/file paths."""
    root = Path(__file__).resolve().parents[2]
    scheduler_id = None
    if mode == "synthetic" and platform.system() == "Linux":
        # Synthetic canaries run in two real Jobs; no environment override on a Mac.
        node = re.fullmatch(r"gpu[0-9]+-pod-([1-9][0-9]*)", platform.node())
        if node:
            scheduler_id = node.group(1)
            _check(
                os.environ.get("SLURM_JOB_ID", scheduler_id) == scheduler_id,
                "scheduler_identity_changed",
            )
    if mode == "school":
        from .sealed_runtime_v24 import SchoolMemoryBackend
        from .execution_v24 import current_job

        _check(
            isinstance(backend, SchoolMemoryBackend) and backend.runtime_root == root,
            "school_backend_required",
        )
        scheduler_id = current_job(root)
    _check(
        digest(issuer) == issuer_sha256
        and digest(recipient) == recipient_sha256
        and issuer != recipient
        and source_digest(root) == source_sha256,
        "launch_pin_mismatch",
    )
    request = verify_request(signed, issuer, openssl)
    pins = {
        "source_sha256": source_sha256,
        "issuer_sha256": issuer_sha256,
        "recipient_sha256": recipient_sha256,
    }
    binding, secret, keys = _validate_plan(request, pins, job_nonce, mode)
    run_config = request["run_config_id"]
    validator = ReceiptValidator(binding, request["auth_key"])
    query_ids = validator.queries
    with _locked_spool(spool) as directory:
        known = _previous(directory, request["receipts"], validator, job_nonce)

        def write(kind, sequence, attempt_id, data):
            record = {
                "protocol": PROTOCOL,
                "run_id": binding["run_id"],
                "run_config_id": run_config,
                "job_nonce": job_nonce,
                "kind": kind,
                "sequence": sequence,
                "attempt_id": attempt_id,
                "data": data,
            }
            name = validator.name(record)
            sealed = canonical(
                {"record": record, "mac": _mac(secret, "record", record)}
            )
            _commit(directory, name, _encrypt(sealed, recipient, openssl))

        timeouts = sum(
            r["data"]["prediction"]["error_type"] == "timeout"
            for r in known["terminal"].values()
        )
        _check(timeouts < 2, "repeated_timeouts_requires_review")
        if len(known["terminal"]) == len(keys):
            _check(len(known["measurement"]) == len(query_ids), "missing_measurement")
            return len(keys)
        previous = {
            r["data"]["query_id"]: r["data"] for r in known["measurement"].values()
        }
        rows = backend.measure(query_ids, previous)
        _check(
            set(rows) == set(query_ids)
            and all(rows[q] == v for q, v in previous.items()),
            "measurement_set_changed",
        )
        for i, q in enumerate(query_ids):
            _check(rows[q]["query_id"] == q, "unknown_measurement")
            if q not in previous:
                write("measurement", i, None, rows[q])
        generator = backend.open_generator(rows)
        event_index = 0
        retrieval_events = list(backend.events)
        try:
            for seq, (q, strategy) in enumerate(keys):
                if seq in known["terminal"]:
                    continue
                attempt = uuid4().hex
                task = {"query_id": q, "strategy": strategy}
                write(
                    "attempt",
                    seq,
                    attempt,
                    {
                        "key": task,
                        "scheduler_job_id": scheduler_id,
                        "started_at": datetime.now(timezone.utc).isoformat(),
                        "retrieval_events": retrieval_events,
                    },
                )
                retrieval_events = []
                try:
                    query, retrieval = backend.task_inputs(q, rows[q])
                    _check(
                        query.query_id == q
                        and retrieval.query_id == q
                        and retrieval.retrieval_ms == rows[q]["retrieval_ms"],
                        "measurement_task_mismatch",
                    )
                    result = run_strategy(
                        query,
                        retrieval,
                        strategy,
                        TAU,
                        generator,
                        run_config_id=run_config,
                        timeout_s=300,
                    )
                    _validate(result)
                except Exception as error:
                    write(
                        "failure",
                        seq,
                        attempt,
                        {
                            "key": task,
                            "reason": type(error).__name__,
                            "events": generator.events[event_index:],
                        },
                    )
                    raise RuntimeError("strategy_worker_failed") from None
                new_events = generator.events[event_index:]
                event_index = len(generator.events)
                write(
                    "terminal",
                    seq,
                    attempt,
                    {"key": task, "prediction": asdict(result), "events": new_events},
                )
                timeouts += result.error_type == "timeout"
                _check(timeouts < 2, "repeated_timeouts_requires_review")
        finally:
            getattr(generator, "dispose", generator.close)()
        return len(keys)
