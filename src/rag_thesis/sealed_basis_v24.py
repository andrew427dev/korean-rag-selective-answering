"""Prepare a sealed SSD-only basis from an independently pinned school evidence mirror.

This module never creates a G5a/G6, a first-ten export, or a human decision.
"""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile

from . import execution_v24 as ex
from . import fresh_basis_v24 as basis
from .evaluation_contracts import aware_datetime
from .fresh_pilot_v24 import FRESH_PILOT, verify_fresh_pilot
from .protocol_v23 import _hash_matches, _object, contained_path


PROJECT = Path("/Volumes/HUFS-Thesis/Project")
# Independently retrieved Job 339 gate as recorded before this storage implementation.
PILOT_SHA = "3c47bf0bbb6d9844fc21bcffe5e06c0d81bf3437cb69aeb262c96f3aacd40a71"
FORMAT = "sealed-basis-v24-1"
BASIS_RECEIPT = "basis-receipt.json"
PRIVATE_FILES = (ex.PARENT, ex.SAMPLE, ex.ITEMS)
SEALED_CASES = (
    "test_sealed_worker_v24",
    "test_v24_sealed_runtime",
    "test_v24_sealed_receive",
    "test_v24_sealed_canary",
    "test_v24_sealed_gate",
    "test_v24_sealed_complete",
    "test_v24_local_review",
    "test_v24_sealed_basis",
)
SEALED_METHOD_FILES = {
    *(f"tests/{case}.py" for case in SEALED_CASES),
    *(
        f"src/rag_thesis/{name}.py"
        for name in (
            "sealed_basis_v24",
            "sealed_school_preflight_v24",
            "sealed_receive_v24",
            "sealed_canary_v24",
            "sealed_gate_v24",
            "sealed_complete_v24",
            "sealed_runtime_v24",
            "sealed_worker_v24",
            "local_review_v24",
        )
    ),
    *(
        f"scripts/{name}.py"
        for name in (
            "sealed_worker_v24",
            "prepare_sealed_basis_v24",
            "sealed_canary_v24",
            "issue_sealed_method_v24",
            "sealed_complete_v24",
            "sealed_public_preflight_v24",
            "local_review_v24",
        )
    ),
}


def _local(path):
    candidate = Path(path).absolute()
    if (
        not candidate.is_relative_to(PROJECT)
        or candidate == PROJECT
        or ".." in candidate.parts
    ):
        raise ValueError("ssd_project_subdirectory_required")
    return contained_path(PROJECT, candidate)


def _disjoint(a, b):
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def _hash(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("sha256_required")
    return value


def _reference(origin):
    gate = contained_path(origin, FRESH_PILOT)
    _hash_matches(gate, PILOT_SHA)
    proof = _object(gate)
    workspace = PurePosixPath(proof["workspace"])
    if (
        not workspace.is_absolute()
        or ".." in workspace.parts
        or workspace.parent.name != "workspace"
        or workspace.name != proof["run_id"]
        or not re.fullmatch(r"korean-rag-thesis-fresh-[a-z0-9-]+", workspace.name)
        or proof["gate_id"] != "G3-fresh-v24"
        or proof["status"] != "passed"
        or proof["phase"] != "pilot"
        or proof["terminal_count"] != 160
        or proof["error_rate"] > 0.05
        or proof["timeouts"] >= 2
        or not re.fullmatch(r"[1-9][0-9]*", proof["job_id"])
        or not re.fullmatch(r"gpu[0-9]+-pod-" + proof["job_id"], proof["hostname"])
    ):
        raise ValueError("pinned_school_pilot_identity_changed")
    for rel, expected in proof["evidence_sha256"].items():
        _hash_matches(contained_path(origin, rel), _hash(expected))
    inputs = {
        basis.PREPARED: proof["prepared_manifest_sha256"],
        basis.RETRIEVED: proof["retrieval_manifest_sha256"],
    }
    for key, expected in inputs.items():
        if proof["evidence_sha256"].get(key) != expected:
            raise ValueError("origin_missing_pinned_inputs")
    return proof, inputs


def _calculated(origin, frozen):
    proof, inputs = _reference(origin)
    pins = basis._fixed_inputs(frozen, ex)
    stages = basis._stage_files(origin, ex, inputs, PILOT_SHA)
    meta = {
        "format": FORMAT,
        "status": "private_staging_only",
        "release_allowed": False,
        "protocol_id": ex.PROTOCOL,
        "method_sha256": ex.digest(ex.METHOD),
        "school_origin_workspace": proof["workspace"],
        "school_origin_job": proof["job_id"],
        "school_origin_gate_sha256": PILOT_SHA,
        "school_input_hashes": inputs,
        "frozen_input_hashes": pins,
        "private_files": {p: basis.json_file_hash(stages[p]) for p in PRIVATE_FILES},
        "deferred_files": {
            p: basis.json_file_hash(obj)
            for p, obj in stages.items()
            if p not in PRIVATE_FILES
        },
    }
    return meta, {p: stages[p] for p in PRIVATE_FILES}


def _check_package(dest, meta):
    allowed = set(meta["private_files"]) | {BASIS_RECEIPT}
    found = set()
    for path in [dest, *dest.rglob("*")]:
        if path.is_symlink() or path.stat().st_mode & 0o077:
            raise ValueError("private_ssd_permissions_required")
        if path.is_file():
            found.add(path.relative_to(dest).as_posix())
    if found != allowed or _object(dest / BASIS_RECEIPT) != meta:
        raise ValueError("prepared_basis_changed")
    for rel, h in meta["private_files"].items():
        _hash_matches(dest / rel, h)


def prepare(origin, frozen, destination):
    """origin is a read-only mirror. frozen holds independent calibration evidence on SSD."""
    origin, frozen, dest = map(_local, (origin, frozen, destination))
    if not all(
        _disjoint(a, b) for a, b in ((origin, frozen), (origin, dest), (frozen, dest))
    ):
        raise ValueError("separate_origin_frozen_destination_required")
    meta, files = _calculated(origin, frozen)
    if not dest.exists():
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".private-basis-", dir=dest.parent))
        try:
            for rel, obj in {**files, BASIS_RECEIPT: meta}.items():
                path = stage / rel
                parent = stage
                for part in Path(rel).parent.parts:
                    parent /= part
                    parent.mkdir(mode=0o700, exist_ok=True)
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as out:
                    json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
                    out.write("\n")
                    out.flush()
                    os.fsync(out.fileno())
            _check_package(stage, meta)
            # A concurrent successful publication is immutable; never replace its nonempty folder.
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    _check_package(dest, meta)
    return meta


def _job_root(name):
    root = PurePosixPath(name)
    if (
        not root.is_absolute()
        or str(root) != name
        or ".." in root.parts
        or root.parent.name != "workspace"
    ):
        raise ValueError("separate_school_workspace_required")
    return root


def request_contract(
    origin,
    worker_root,
    release_sha,
    recipient_sha,
    challenge,
    *,
    method_sha,
    issuer_sha,
):
    """Only public identifiers. Supply a new random, locally retained challenge for each dispatch."""
    origin = _local(origin)
    proof, _ = _reference(origin)
    manifest = _object(contained_path(origin, proof["pilot_dir"] + "/manifest.json"))
    warmups = manifest["plan"]["warmup_query_ids"]
    if len(warmups) != 5 or warmups != sorted(manifest["plan"]["query_ids"])[:5]:
        raise ValueError("fixed_train_warmups_required")
    old, new = _job_root(proof["workspace"]), _job_root(worker_root)
    if not _disjoint(old, new) or old.parent != new.parent:
        raise ValueError("separate_worker_root_required")
    if not isinstance(challenge, str) or not re.fullmatch("[0-9a-f]{32,64}", challenge):
        raise ValueError("unique_dispatch_challenge_required")
    if _hash(issuer_sha) == _hash(recipient_sha):
        raise ValueError("separate_signing_and_encryption_keys_required")
    return {
        "format": "sealed-public-preflight-v1",
        "origin_workspace": str(old),
        "origin_gate_sha256": PILOT_SHA,
        "worker_workspace": str(new),
        "release_sha256": _hash(release_sha),
        "recipient_sha256": _hash(recipient_sha),
        "method_sha256": _hash(method_sha),
        "issuer_sha256": _hash(issuer_sha),
        "challenge": challenge,
        "issued_at": datetime.now(timezone.utc).isoformat(),
        "real_inputs_allowed": False,
        "public_train_warmup_ids": warmups,
    }


def school_origin_check(original_root, request):
    """Run on a school Job only. Reverify the genuine original at its original location, read-only."""
    from .experiment_runtime import require_school_job

    root = Path(original_root).resolve(strict=True)
    require_school_job(root)
    if (
        str(root) != request["origin_workspace"]
        or request["origin_gate_sha256"] != PILOT_SHA
    ):
        raise ValueError("original_school_path_required")
    _hash_matches(contained_path(root, FRESH_PILOT), PILOT_SHA)
    proof = verify_fresh_pilot(root)
    if proof["workspace"] != str(root) or proof["terminal_count"] != 160:
        raise ValueError("verified_current_pilot_required")
    return proof


def check_public_receipt(request, folder, receipt_sha, scheduler_sha):
    """Verify a copied evidence folder. The two digests must come from trusted independent channels.

    A successful result checks a public school preflight. It never issues a research gate.
    """
    folder = _local(folder)

    def evidence(name):
        return contained_path(folder, name)

    _hash_matches(evidence("receipt.json"), _hash(receipt_sha))
    _hash_matches(evidence("scheduler.json"), _hash(scheduler_sha))
    report, scheduler = (
        _object(evidence(name)) for name in ("receipt.json", "scheduler.json")
    )
    if (
        report.get("format") != request.get("format")
        or request.get("format") != "sealed-public-preflight-v1"
        or request.get("origin_gate_sha256") != PILOT_SHA
        or request.get("real_inputs_allowed") is not False
        or report["origin_workspace"] != request["origin_workspace"]
        or report["worker_workspace"] != request["worker_workspace"]
        or report["verified_origin_sha256"] != PILOT_SHA
        or report["request_sha256"] != ex.digest(request)
        or report["release_sha256"] != request["release_sha256"]
        or report["recipient_sha256"] != request["recipient_sha256"]
    ):
        raise ValueError("preflight_request_mismatch")
    job = report["job_id"]
    if (
        not re.fullmatch(r"[1-9][0-9]*", job)
        or not re.fullmatch(r"gpu[0-9]+-pod-" + job, report["hostname"])
        or scheduler.get("job_id") != job
        or scheduler.get("state") != "COMPLETED"
        or scheduler.get("exit_code") != "0:0"
        or not aware_datetime(request["issued_at"])
        <= aware_datetime(scheduler["started_at"])
        <= aware_datetime(report["checked_at"])
        <= aware_datetime(scheduler["ended_at"])
        <= datetime.now(timezone.utc)
    ):
        raise ValueError("preflight_school_job_mismatch")
    from .sealed_school_preflight_v24 import FILES, verify_storage

    if set(report["evidence_sha256"]) != set(FILES):
        raise ValueError("preflight_evidence_missing")
    for name, h in report["evidence_sha256"].items():
        _hash_matches(evidence(name), _hash(h))
    _check_regression_text(evidence("tests.log").read_text())
    _check_warmup(_object(evidence("warmups.json")), request)
    openssl = (
        "/opt/homebrew/bin/openssl" if sys.platform == "darwin" else "/usr/bin/openssl"
    )
    signed = verify_storage(
        request,
        evidence("storage-attestation.cms").read_bytes(),
        evidence("issuer.pem").read_bytes(),
        openssl,
    )
    if signed != _object(evidence("synthetic-storage.json")) or job in {
        signed["interrupt_job"],
        signed["resume_job"],
    }:
        raise ValueError("independent_storage_proof_mismatch")
    return {
        "public_preflight_verified": True,
        "research_gate_issued": False,
        "release_allowed": False,
    }


def _check_regression_text(log):
    modules, minimum = ex._regression_requirements(True)
    count = re.findall(r"^Ran (\d+) tests? in ", log, flags=re.M)
    if (
        not re.search(r"\nOK\s*\Z", log)
        or len(count) != 1
        or int(count[0]) < minimum
        or not all(m in log for m in [*modules, *SEALED_CASES])
    ):
        raise ValueError("school_regression_incomplete")


def _check_warmup(warm, request):
    if (
        warm.get("gpu") != "RTX 4000 Ada"
        or warm.get("qwen_dtype") != "bfloat16"
        or warm.get("bge_dtype") != "float32"
        or len(set(warm["warmup_ids"])) != 5
        or warm["warmup_ids"] != request["public_train_warmup_ids"]
        or len(warm["warmup_ids"]) != 5
        or len(warm["calls"]) != 15
        or {(c["query_id"], c["stage"]) for c in warm["calls"]}
        != {
            (q, s)
            for q in warm["warmup_ids"]
            for s in ("answer", "abstain", "sufficiency")
        }
        or warm.get("synthetic_finish_reason") != "eos"
        or warm.get("synthetic_output_tokens", 0) <= 0
    ):
        raise ValueError("school_warmup_incomplete")
    timings = warm.get("retrieval_ms", {})
    if set(timings) != set(request["public_train_warmup_ids"]) or any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0
        for v in timings.values()
    ):
        raise ValueError("school_retrieval_warmup_incomplete")
