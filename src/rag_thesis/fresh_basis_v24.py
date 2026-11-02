"""독립 예비와 고정 표본을 검증해 새 실행의 계보를 구성한다."""

from hashlib import sha256
import json
from pathlib import Path

from .artifacts import file_sha256, read_bundle
from .audit_v24 import GUIDE, PROTOCOL, derive_plan, make_items
from .final_sampling import plan_final
from .fresh_pilot_v24 import VERSION_PINS
from .protocol_v23 import _hash_matches, _object, contained_path


G4B_RECORD = "diagnostics/G4b-gate-v23.json"
FIXED = {
    G4B_RECORD: "b4cd9d95d258d797bd74c632623c9db10bd1e7f5bf3134346e8672289db6174b",
    **VERSION_PINS,
}
REQUIRED_NEW = {
    "scripts/fresh_pilot_v24.py",
    "tests/test_v24_fresh_pilot.py",
    "src/rag_thesis/fresh_runtime_v24.py",
    "src/rag_thesis/fresh_basis_v24.py",
    "src/rag_thesis/fresh_pilot_v24.py",
    "src/rag_thesis/execution_v24.py",
    "tests/test_v24_fresh_execution.py",
}
PREPARED = "data/prepared/v1/manifest.json"
RETRIEVED = "data/retrieval/v2/manifest.json"


def json_file_hash(value):
    """write_json_new/publish와 동일한 UTF-8 바이트의 SHA-256."""
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return sha256(payload.encode()).hexdigest()


def _fixed_inputs(root, ex):
    pins = {
        **FIXED,
        **{
            p: ex.PINS[p]
            for p in (
                "recovery-history/design-v24.md",
                "recovery-history/annotation-guide-v24.md",
                ex.THRESHOLD,
                "runs/evaluator-pilot-v24-r2/report.json",
            )
        },
    }
    for path, h in pins.items():
        _hash_matches(contained_path(root, path), h)
    record = _object(root / G4B_RECORD)
    old_code = {p: h for p, h in record["evidence_sha256"].items() if p.endswith(".py")}
    if (
        record.get("gate_id") != "G4b"
        or record.get("status") != "passed"
        or len(old_code) != 33
        or record["evidence_sha256"].get(ex.THRESHOLD) != pins[ex.THRESHOLD]
    ):
        raise ValueError("frozen_calibration_evidence_changed")
    for p, h in old_code.items():
        _hash_matches(contained_path(root, p), h)
    if (
        _object(root / ex.THRESHOLD)["selection"]["tau"] != ex.TAU
        or _object(root / "runs/evaluator-pilot-v24-r2/report.json")["groups"][
            "faithfulness"
        ]["errors"]
        != 29
    ):
        raise ValueError("frozen_method_selection_changed")
    return pins


def _stage_files(root, ex, now_inputs, pilot_hash):
    prepared, _ = read_bundle(contained_path(root, Path(PREPARED).parent))
    retrieved, _ = read_bundle(contained_path(root, Path(RETRIEVED).parent))

    def keyed(rows, field):
        result = {r[field]: r for r in rows}
        if len(result) != len(rows):
            raise ValueError("duplicate_fresh_bundle_identity")
        return result

    labels = keyed(prepared["labels"], "query_id")
    eligible = keyed(retrieved["eligible_ids"], "query_id")
    if not eligible.keys() <= labels.keys() or any(
        labels[q]["split"] not in ("train", "validation") for q in eligible
    ):
        raise ValueError("fresh_sampling_split_changed")
    replay = plan_final(
        prepared["queries"],
        prepared["labels"],
        [r for q, r in eligible.items() if labels[q]["split"] == "validation"],
    )
    # 이전 직렬화로는 선정만 검증한다. 실제 산출물에는 새 입력과 새 예비 해시를 기록한다.
    old_parent = {
        **replay,
        "input_sha256": {
            "prepared": ex.PINS[PREPARED],
            "retrieved": ex.PINS[RETRIEVED],
        },
        "approval_sha256": ex.PINS[ex.BASE_APPROVAL],
    }
    if json_file_hash(old_parent) != ex.PINS[ex.PARENT]:
        raise ValueError("fixed_1200_parent_membership_or_order_changed")
    historical_audit = derive_plan(old_parent, ex.PINS[ex.PARENT])
    if json_file_hash(historical_audit) != ex.PINS[ex.SAMPLE]:
        raise ValueError("fixed_60_questions_or_repeat_order_changed")
    parent = {
        **replay,
        "input_sha256": now_inputs,
        "fresh_pilot_sha256": pilot_hash,
        "fixed_parent_reference_sha256": ex.PINS[ex.PARENT],
    }
    parent_hash = json_file_hash(parent)
    sample = derive_plan(parent, parent_hash)
    if {**sample, "parent_plan_sha256": ex.PINS[ex.PARENT]} != historical_audit:
        raise ValueError("fresh_audit_sampling_changed")
    items = make_items(
        sample,
        keyed(prepared["queries"], "query_id"),
        keyed(retrieved["retrievals"], "query_id"),
        keyed(prepared["corpus"], "doc_id"),
    )
    if json_file_hash(items) != ex.PINS[ex.ITEMS]:
        raise ValueError("fixed_60_questions_or_ranked_documents_changed")
    files = {
        ex.PARENT: parent,
        ex.SAMPLE: sample,
        ex.ITEMS: items,
        ex.PACKAGE + "/review/first10.json": items[:10],
    }
    files[ex.PACKAGE + "/manifest.json"] = {
        "protocol_id": PROTOCOL,
        "guide_version": GUIDE,
        "status": "staged_not_released",
        "parent_plan_sha256": parent_hash,
        "input_manifest_sha256": now_inputs,
        "unique_contexts": 60,
        "context_repeats": 6,
        "human_labels": 0,
        "files_sha256": {
            str(Path(p).relative_to(ex.PACKAGE)): json_file_hash(v)
            for p, v in files.items()
            if p.startswith(ex.PACKAGE + "/")
        },
    }
    return files


def fresh_basis(root, *, stage=False):
    from . import execution_v24 as ex
    from .fresh_pilot_v24 import FRESH_PILOT, verify_fresh_pilot

    proof = verify_fresh_pilot(root)
    if (
        proof["run_id"] != root.name
        or proof["gate_id"] != "G3-fresh-v24"
        or proof["status"] != "passed"
        or proof["terminal_count"] != 160
    ):
        raise ValueError("complete_current_fresh_pilot_required")
    pins = _fixed_inputs(root, ex)
    now_inputs = {
        "prepared": proof["prepared_manifest_sha256"],
        "retrieved": proof["retrieval_manifest_sha256"],
    }
    pins.update({PREPARED: now_inputs["prepared"], RETRIEVED: now_inputs["retrieved"]})
    for k in (PREPARED, RETRIEVED):
        _hash_matches(contained_path(root, k), pins[k])
    pilot_path = str(FRESH_PILOT)
    pins[pilot_path] = file_sha256(contained_path(root, pilot_path))
    files = _stage_files(root, ex, now_inputs, pins[pilot_path])
    for rel, obj in files.items():
        path = contained_path(root, rel)
        h = json_file_hash(obj)
        if stage and not path.exists():
            ex.private_dir(root, Path(rel).parent)
            try:
                ex.publish(path, obj)
            except FileExistsError:
                pass  # 동시 준비가 끝났더라도 아래에서 동일한 바이트를 확인한다.
        _hash_matches(path, h)
        if path.stat().st_mode & 0o077 or path.parent.stat().st_mode & 0o077:
            raise ValueError("fresh_review_data_must_be_private")
        pins[rel] = h
    hashes = ex.code_hashes(root)
    if not REQUIRED_NEW <= hashes.keys():
        raise ValueError("fresh_execution_source_files_required")
    return dict(
        execution_mode="independent_fresh_v24",
        fresh_run_id=proof["run_id"],
        pilot_manifest_path=proof["pilot_dir"] + "/manifest.json",
        fresh_pilot_path=pilot_path,
        fresh_pilot_sha256=pins[pilot_path],
        parent_plan_path=ex.PARENT,
        parent_plan_sha256=pins[ex.PARENT],
        audit_plan_path=ex.SAMPLE,
        audit_plan_sha256=pins[ex.SAMPLE],
        items_path=ex.ITEMS,
        items_sha256=pins[ex.ITEMS],
        package_manifest_path=ex.PACKAGE + "/manifest.json",
        package_manifest_sha256=pins[ex.PACKAGE + "/manifest.json"],
        evidence_sha256=pins,
        method=ex.METHOD.copy(),
        code_sha256=hashes,
    )
