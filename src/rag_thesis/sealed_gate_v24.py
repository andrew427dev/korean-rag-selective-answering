"""SSD method freeze for signed, encrypted school execution. No legacy school gate is synthesized."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from . import execution_v24 as ex
from . import sealed_basis_v24 as basis
from .fresh_basis_v24 import json_file_hash
from .evaluation_contracts import aware_datetime
from .protocol_v23 import _hash_matches, _object, contained_path
from .sealed_worker_v24 import digest, source_digest, verify_request

MODE = "sealed_ssd_v24"
SIGNATURE = "diagnostics/sealed-freeze/intent.cms"
PACKAGE = ex.PACKAGE + "/manifest.json"
STUDY_PATHS = ("origin", "frozen", "staging", "release", "request", "evidence")
SETUP_FIELDS = {
    *STUDY_PATHS,
    "request_sha256",
    "receipt_sha256",
    "scheduler_sha256",
    "issuer_sha256",
    "recipient_sha256",
    "auth_key_sha256",
}


def _root(path):
    root = basis._local(path)
    expected = basis.PROJECT / "output/research-private/sealed-runs-v24"
    if root.parent != expected or not re.fullmatch(
        r"sealed-run-[a-z0-9-]{1,55}", root.name
    ):
        raise ValueError("private_sealed_run_namespace_required")
    return root


def _path_set(root, setup):
    if not isinstance(setup, dict) or set(setup) != SETUP_FIELDS:
        raise ValueError("explicit_sealed_freeze_inputs_required")
    paths = {k: basis._local(setup[k]) for k in STUDY_PATHS}
    if any(
        str(p) != setup[k] or not basis._disjoint(root, p) for k, p in paths.items()
    ):
        raise ValueError("immutable_separate_inputs_required")
    distinct = [
        paths[k] for k in ("origin", "frozen", "staging", "release", "evidence")
    ]
    if any(
        not basis._disjoint(a, b)
        for i, a in enumerate(distinct)
        for b in distinct[i + 1 :]
    ):
        raise ValueError("separate_source_and_workspaces_required")
    for k in SETUP_FIELDS - set(STUDY_PATHS):
        basis._hash(setup[k])
    return paths


def _authority(root):
    return (
        basis.PROJECT
        / "output/research-private/sealed-method-authority-v24"
        / root.name
    )


def register_authority(root, setup):
    """Pin independently obtained digests and certificates outside the future research run."""
    root = _root(root)
    if root.exists():
        raise ValueError("register_authority_before_method")
    _evidence(root, setup, registered=False)
    base = basis._local(_authority(root))
    parent = basis.PROJECT / "output"
    parent.mkdir(mode=0o700, exist_ok=True)
    for part in base.relative_to(parent).parts:
        parent /= part
        parent.mkdir(mode=0o700, exist_ok=True)
        if parent.is_symlink() or parent.stat().st_mode & 0o077:
            raise ValueError("private_separate_authority_required")
    target = base / "setup.json"
    if not target.exists():
        try:
            ex.publish(target, setup)
        except FileExistsError:
            pass
    if _object(_private_file(base, "setup.json")) != setup:
        raise ValueError("independent_authority_pin_mismatch")


def _evidence(root, setup, *, registered=True):
    paths = _path_set(root, setup)
    if registered:
        authority = basis._local(_authority(root))
        if (
            authority.stat().st_mode & 0o077
            or _object(_private_file(authority, "setup.json")) != setup
        ):
            raise ValueError("independent_authority_pin_mismatch")
    _hash_matches(paths["request"], setup["request_sha256"])
    req = _object(paths["request"])
    if (
        req["issuer_sha256"] != setup["issuer_sha256"]
        or req["recipient_sha256"] != setup["recipient_sha256"]
    ):
        raise ValueError("preselected_school_certificate_changed")
    if req["issuer_sha256"] == req["recipient_sha256"]:
        raise ValueError("issuer_and_recipient_must_differ")
    methods = ex.code_hashes(paths["release"])
    required = basis.SEALED_METHOD_FILES | {
        "src/rag_thesis/sealed_gate_v24.py",
        "tests/test_v24_sealed_gate.py",
    }
    if (
        not required <= methods.keys()
        or source_digest(paths["release"]) != req["release_sha256"]
        or ex.digest(methods) != req["method_sha256"]
    ):
        raise ValueError("method_differs_from_preflight")
    # The local program doing the validation must be the same method that was checked on the worker.
    if paths["release"] != Path(__file__).resolve().parents[2]:
        raise ValueError("must_use_the_pinned_local_release")
    expected = basis.request_contract(
        paths["origin"],
        req["worker_workspace"],
        req["release_sha256"],
        setup["recipient_sha256"],
        req["challenge"],
        method_sha=req["method_sha256"],
        issuer_sha=setup["issuer_sha256"],
    )
    if req != {**expected, "issued_at": req["issued_at"]}:
        raise ValueError("public_request_changed")
    if basis.check_public_receipt(
        req, paths["evidence"], setup["receipt_sha256"], setup["scheduler_sha256"]
    ) != {
        "public_preflight_verified": True,
        "research_gate_issued": False,
        "release_allowed": False,
    }:
        raise ValueError("public_preflight_must_be_verified_separately")
    meta, _ = basis._calculated(paths["origin"], paths["frozen"])
    basis._check_package(paths["staging"], meta)
    parent = _object(paths["staging"] / ex.PARENT)
    tasks = ex.build_experiment_plan(
        "final", parent["query_ids"], req["public_train_warmup_ids"], ex.TAU
    )["tasks"]
    if len(tasks) != 4800 or len(set(parent["query_ids"])) != 1200:
        raise ValueError("fixed_1200_by_four_required")
    package = {
        "format": "ssd-sealed-audit-v1",
        "status": "frozen_not_released",
        "protocol_id": ex.PROTOCOL,
        "guide_version": _object(paths["staging"] / ex.SAMPLE)["guide_version"],
        "private_files_sha256": meta["private_files"],
        "human_rows_at_freeze": 0,
    }
    return paths, req, meta, tasks, package


def _intent(root, setup, req, meta, tasks, at):
    scheduler = _object(basis._local(setup["evidence"]) / "scheduler.json")
    if (
        not aware_datetime(scheduler["ended_at"])
        <= aware_datetime(at)
        <= datetime.now(timezone.utc)
    ):
        raise ValueError("method_freeze_precedes_school_preflight")
    return {
        "format": "ssd-sealed-method-intent-v1",
        "execution_mode": MODE,
        "run_id": root.name,
        "root": str(root),
        "protocol_id": ex.PROTOCOL,
        "checked_at": at,
        "setup_sha256": ex.digest(setup),
        "request_sha256": ex.digest(req),
        "basis_sha256": ex.digest(meta),
        "fixed_tasks_sha256": ex.digest(tasks),
        "method_parameters_sha256": ex.digest(ex.METHOD),
        "auth_key_sha256": setup["auth_key_sha256"],
        "initial_context_release_after_freeze": True,
        "answers_require_G5b_and_G6": True,
    }


def make_intent(root, setup):
    """Return the exact object for the pinned issuer to sign; never emits a gate."""
    root = _root(root)
    if root.exists():
        raise ValueError("fresh_sealed_run_required_for_new_intent")
    _, req, meta, tasks, _ = _evidence(root, setup)
    return _intent(
        root, setup, req, meta, tasks, datetime.now(timezone.utc).isoformat()
    )


def _derive(root, setup, signed):
    paths, req, meta, tasks, package = _evidence(root, setup)
    issuer = contained_path(paths["evidence"], Path("issuer.pem")).read_bytes()
    if digest(issuer) != setup["issuer_sha256"]:
        raise ValueError("freeze_issuer_changed")
    openssl = (
        "/opt/homebrew/bin/openssl" if sys.platform == "darwin" else "/usr/bin/openssl"
    )
    signed_obj = verify_request(signed, issuer, openssl)
    expected = _intent(root, setup, req, meta, tasks, signed_obj["checked_at"])
    if signed_obj != expected:
        raise ValueError("signed_method_intent_mismatch")
    gate = {
        "execution_mode": MODE,
        "protocol_id": ex.PROTOCOL,
        "schema_version": 1,
        "gate_id": "G5a",
        "status": "passed",
        "run_id": root.name,
        "checked_at": expected["checked_at"],
        "sealed_setup": setup,
        "sealed_origin": setup["origin"],
        "sealed_request": req,
        "sealed_intent_sha256": digest(signed),
        "sealed_basis_sha256": ex.digest(meta),
        "origin_workspace": req["origin_workspace"],
        "worker_workspace": req["worker_workspace"],
        "source_sha256": req["release_sha256"],
        "method_sha256": req["method_sha256"],
        "issuer_sha256": setup["issuer_sha256"],
        "recipient_sha256": setup["recipient_sha256"],
        "auth_key_sha256": setup["auth_key_sha256"],
        "warmup_query_ids": req["public_train_warmup_ids"],
        "sealed_tasks": tasks,
        "method": ex.METHOD,
        "package_manifest_path": PACKAGE,
        "package_manifest_sha256": json_file_hash(package),
    }
    for k, p in (
        ("parent_plan", ex.PARENT),
        ("audit_plan", ex.SAMPLE),
        ("items", ex.ITEMS),
    ):
        gate[k + "_path"], gate[k + "_sha256"] = p, meta["private_files"][p]
    return gate, package


def _private_file(root, rel):
    p = contained_path(root, rel)
    if (
        p.is_symlink()
        or not p.is_file()
        or p.stat().st_nlink != 1
        or p.stat().st_mode & 0o077
    ):
        raise ValueError("private_method_file_required")
    current = p.parent
    while current != root:
        if current.stat().st_mode & 0o077:
            raise ValueError("private_method_directory_required")
        current = current.parent
    return p


def load_method(root, gate_path):
    root = _root(root)
    ex._same_gate_path(root, gate_path, ex.G5A)
    if root.stat().st_mode & 0o077:
        raise ValueError("private_sealed_run_required")
    gate = _object(_private_file(root, ex.G5A))
    signed = _private_file(root, SIGNATURE).read_bytes()
    expected, package = _derive(root, gate["sealed_setup"], signed)
    if gate != expected:
        raise ValueError("sealed_method_gate_changed")
    for path_key in ("parent_plan", "audit_plan", "items", "package_manifest"):
        _hash_matches(
            _private_file(root, gate[path_key + "_path"]), gate[path_key + "_sha256"]
        )
    return gate


def publish_method(root, setup, signed_intent):
    """Publish into a newly created private run. Preserve the immutable preflight and staging directories."""
    root = _root(root)
    expected, package = _derive(root, setup, signed_intent)
    if root.exists():
        gate = load_method(root, root / ex.G5A)
        if gate != expected:
            raise ValueError("another_sealed_method_already_exists")
        return gate
    root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".new-sealed-method-", dir=root.parent))
    try:
        payloads = {
            k: (Path(setup["staging"]) / k).read_bytes() for k in basis.PRIVATE_FILES
        }
        for key in ("parent_plan", "audit_plan", "items"):
            if digest(payloads[expected[key + "_path"]]) != expected[key + "_sha256"]:
                raise ValueError("changed_during_method_freeze")
        payloads[SIGNATURE] = signed_intent
        for name, value in ((PACKAGE, package), (ex.G5A, expected)):
            payloads[name] = (
                json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            ).encode()
        for name, raw in payloads.items():
            p = stage / name
            parent = stage
            for part in Path(name).parent.parts:
                parent = parent / part
                parent.mkdir(mode=0o700, exist_ok=True)
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
        if _derive(root, setup, signed_intent)[0] != expected:
            raise ValueError("inputs_changed_during_method_freeze")
        for folder in sorted(
            (p for p in stage.rglob("*") if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
        ):
            ex._sync_directory(folder)
        ex._sync_directory(stage)
        # Sibling rename is atomic. A concurrent completed run cannot be overwritten.
        try:
            stage.rename(root)
            ex._sync_directory(root.parent)
        except OSError:
            if not root.is_dir():
                raise
        result = load_method(root, root / ex.G5A)
        if result != expected:
            raise ValueError("different_concurrent_method_freeze")
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)
