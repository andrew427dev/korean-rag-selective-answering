"""Public GPU preflight. Its inputs are a read-only public origin and a fresh worker release."""

import os
from datetime import datetime, timezone
from pathlib import Path
import platform
import re
import subprocess
import sys

from . import execution_v24 as ex
from . import sealed_basis_v24 as basis
from .artifacts import file_sha256
from .experiment_io import verify_execution_environment
from .protocol_v23 import contained_path, _object
from .sealed_worker_v24 import digest as raw_digest, source_digest, verify_request


FILES = (
    "tests.log",
    "warmups.json",
    "synthetic-storage.json",
    "storage-attestation.cms",
    "issuer.pem",
)


def verify_storage(request, signed, issuer, openssl):
    if raw_digest(issuer) != request["issuer_sha256"]:
        raise ValueError("independent_storage_issuer_changed")
    data = verify_request(signed, issuer, openssl)
    if (
        data.get("format") != "sealed-integrated-storage-v1"
        or data.get("request_sha256") != ex.digest(request)
        or data.get("release_sha256") != request["release_sha256"]
        or data.get("issuer_sha256") != request["issuer_sha256"]
        or data.get("recipient_sha256") != request["recipient_sha256"]
        or data.get("real_inputs_used") is not False
        or type(data.get("normal_verified")) is not int
        or data["normal_verified"] < 4
        or data["normal_verified"] % 4
        or data.get("resumed_verified") != data["normal_verified"]
        or type(data.get("plaintext_matches")) is not int
        or data["plaintext_matches"] != 0
        or data.get("tamper_rejected") is not True
        or data.get("first_ciphertext_unchanged") is not True
    ):
        raise ValueError("independent_integrated_storage_proof_required")
    from .evaluation_contracts import aware_datetime

    if not (
        aware_datetime(request["issued_at"])
        <= aware_datetime(data["interrupt_started_at"])
        <= aware_datetime(data["interrupt_ended_at"])
        <= aware_datetime(data["resume_started_at"])
        <= aware_datetime(data["resume_ended_at"])
        <= datetime.now(timezone.utc)
    ):
        raise ValueError("storage_jobs_must_postdate_request")
    interrupt, resume = data["interrupt_job"], data["resume_job"]
    if interrupt == resume or not all(
        isinstance(v, str) and re.fullmatch(r"[1-9][0-9]*", v)
        for v in (interrupt, resume)
    ):
        raise ValueError("two_real_storage_jobs_required")
    for field in (
        "interrupt_scheduler_sha256",
        "resume_scheduler_sha256",
        "resume_checkpoint_sha256",
        "control_checkpoint_sha256",
        "first_cipher_before",
        "first_cipher_after",
    ):
        basis._hash(data[field])
    if data["first_cipher_before"] != data["first_cipher_after"]:
        raise ValueError("integrated_first_ciphertext_changed")
    return data


def school_warmup(origin, release, request):
    from .sealed_runtime_v24 import SchoolMemoryBackend

    backend = SchoolMemoryBackend(origin, release)
    ids = backend.inputs["warmup_ids"]
    if ids != request["public_train_warmup_ids"]:
        raise ValueError("public_train_warmups_changed")
    measured = backend.measure(ids, {})
    worker = backend.open_generator(measured)
    try:
        result = worker(
            [{"role": "user", "content": "가상 환경 점검입니다. 숫자 1을 답하세요."}],
            max_new_tokens=32,
            timeout_s=300,
        )
        summaries = [r for r in worker.events if r.get("event") == "qwen_warmup"]
        if (
            result.finish_reason != "eos"
            or not result.raw_output.strip()
            or len(summaries) != 1
            or summaries[0].get("calls") != 15
            or len(summaries[0]["finish_reasons"]) != 15
            or summaries[0]["dtype"] != "torch.bfloat16"
            or "RTX 4000 Ada" not in summaries[0]["device"]
        ):
            raise ValueError("school_memory_warmup_missing")
        return {
            "gpu": "RTX 4000 Ada",
            "qwen_dtype": "bfloat16",
            "bge_dtype": "float32",
            "warmup_ids": ids,
            "retrieval_ms": {q: measured[q]["retrieval_ms"] for q in ids},
            "calls": [
                {"query_id": q, "stage": stage}
                for q in ids
                for stage in ("answer", "abstain", "sufficiency")
            ],
            "synthetic_finish_reason": result.finish_reason,
            "synthetic_output_tokens": result.output_tokens,
        }
    finally:
        worker.dispose()


def _regression(release, path):
    temp = release / "tmp"
    temp.mkdir(mode=0o700, exist_ok=True)
    env = dict(
        os.environ,
        TMPDIR=str(temp),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(release / "src"),
    )
    with path.open("xb") as log:
        process = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-v", "-s", "tests"],
            cwd=release,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if process.returncode:
        raise ValueError("public_school_regression_failed")
    basis._check_regression_text(path.read_text())


def collect(request, origin, release, destination, signed_storage, issuer, recipient):
    """Run after the SSD operator authenticated an independent integrated canary; never creates a gate."""
    origin, release = (
        Path(origin).resolve(strict=True),
        Path(release).resolve(strict=True),
    )
    job = ex.current_job(release)
    if (
        request["format"] != "sealed-public-preflight-v1"
        or request["real_inputs_allowed"] is not False
        or str(origin) != request["origin_workspace"]
        or str(release) != request["worker_workspace"]
        or not basis._disjoint(origin, release)
        or origin.parent != release.parent
        or raw_digest(recipient) != request["recipient_sha256"]
    ):
        raise ValueError("public_preflight_binding_changed")

    def verify_sources():
        method = ex.code_hashes(release)
        if (
            not basis.SEALED_METHOD_FILES <= method.keys()
            or source_digest(release) != request["release_sha256"]
            or ex.digest(method) != request["method_sha256"]
        ):
            raise ValueError("submitted_school_sources_changed")
        basis.school_origin_check(origin, request)

    verify_sources()
    storage = verify_storage(request, signed_storage, issuer, "/usr/bin/openssl")
    if job in {storage["interrupt_job"], storage["resume_job"]}:
        raise ValueError("independent_preflight_job_required")
    verify_execution_environment(origin)
    dest = contained_path(release, destination)
    if (
        not dest.is_relative_to(release / "diagnostics/sealed-public-preflight")
        or dest == release / "diagnostics/sealed-public-preflight"
    ):
        raise ValueError("public_preflight_destination_required")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    _regression(release, dest / "tests.log")
    ex.publish(dest / "warmups.json", school_warmup(origin, release, request))
    ex.publish(dest / "synthetic-storage.json", storage)
    for name, payload in (
        ("storage-attestation.cms", signed_storage),
        ("issuer.pem", issuer),
    ):
        with (dest / name).open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
    basis._check_warmup(_object(dest / "warmups.json"), request)
    verify_sources()
    receipt = {
        "format": request["format"],
        "request_sha256": ex.digest(request),
        "job_id": job,
        "hostname": platform.node(),
        "origin_workspace": str(origin),
        "worker_workspace": str(release),
        "verified_origin_sha256": basis.PILOT_SHA,
        "release_sha256": request["release_sha256"],
        "recipient_sha256": request["recipient_sha256"],
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "evidence_sha256": {name: file_sha256(dest / name) for name in FILES},
    }
    ex.publish(dest / "receipt.json", receipt)
    return {
        "receipt_sha256": file_sha256(dest / "receipt.json"),
        "research_gate_issued": False,
        "release_allowed": False,
    }
