"""v2.4 방법 동결과 봉인된 본 실행. 원래 v2.3 게이트를 생성하거나 수정하지 않는다."""

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from uuid import uuid4

from .artifacts import file_sha256, read_bundle
from .audit_v24 import PROTOCOL, derive_plan, make_items
from .experiment_io import verify_execution_environment
from .evaluation_contracts import aware_datetime
from .experiment_runner import build_experiment_plan
from .experiment_runtime import (
    cached_retrieval,
    load_runtime_inputs,
    make_generator,
    measure_retrieval,
    require_school_job,
)
from .final_sampling import plan_final
from .journal import _sync_directory, _validate, load_completed
from .protocol_v23 import contained_path, _hash_matches, _object, verify_protocol_inputs
from .strategies import run_strategy, parse_sufficiency, should_abstain
from .text import classify_answer

BASE_APPROVAL = "diagnostics/v23-after-G4b-approval.json"
PARENT = "data/annotations/final-v23-v1/private/plan.json"
PACKAGE = "data/annotations/final-v24-v1"
SAMPLE = PACKAGE + "/private/plan.json"
ITEMS = PACKAGE + "/review/items.json"
THRESHOLD = "runs/calibration-v23-v1/threshold.json"
G5A = "diagnostics/G5a-v24.json"
RUN = "runs/final-v24-v1"
G6 = "diagnostics/G6-v24.json"
RECOVERY_SEED = "recovery-history/seed-index-v1.json"
TAU = 0.6477861404418945
# 사고 이전의 독립 진단 및 보관본. 현장에서 읽은 값으로 이 기준을 다시 정하지 않는다.
PINS = {
    "recovery-history/design-v24.md": "561e66c9275526af6b193070f01214530a45ab3a423a080adc96e220f7458bcb",
    "recovery-history/annotation-guide-v24.md": "a7af08ec91a4391c3536adaca413d7e9a914ad656045b63d9eafc95289efe1e5",
    RECOVERY_SEED: "38257906b34ca872966e21c607908365455a4a2909c7da45a7c818fced776c39",
    BASE_APPROVAL: "3acef44e07af7a3e330c35701ce68222a42bdc8bfad59fe53d18d928b5e9bac4",
    "diagnostics/v24-implementation-approval.json": "a19ba6f5b6c93a41a319400db2b21b4acb9ef0bb9b2017c77cf5951e30635dd8",
    PARENT: "a02ed03ffc7f9e657bd0e9ca618f8924a207dcb881648181a4c95bae4e683af0",
    SAMPLE: "cbed161f9df888c7db8781f059959686b3a145249f46c9796004de7c1a7eb2a2",
    ITEMS: "82e0c1fa98a453b535408a21ce33d829fc40293dfd2df528fa7dd20425ea0b9e",
    PACKAGE
    + "/manifest.json": "472f325257624029aeeb3f65369bc1da40de6b6b3639336c0b90af6914f4ad65",
    THRESHOLD: "9ab5fca15e7478487c2482f9aa5d289f9ee850dd385d32f0d937f0710a11f9ac",
    "data/prepared/v1/manifest.json": "077e1ebb08abaca0bec941e890d1da3b87f18bba245e18b50ec617cd6fb8c82d",
    "data/retrieval/v2/manifest.json": "53a9ab84d76479a68297fb37d29aea3e51a4c7b255eb9cba4c4755ba21ceece5",
    "runs/evaluator-pilot-v24-r1/report.json": "78c1c503bf68b78683d91c58afd64d7b164065c602ed942c55173d0a27298764",
    "runs/evaluator-pilot-v24-r2/report.json": "e80f71b16f84fd999b7c7e8f5cdbf7a778ba8f124f099edc3068f38a71bca409",
    "diagnostics/v24-pilot-r2-source-manifest.json": "10ed57463c7bd785a827871c5ec22eed78293547c8947d0c2c1922dc33c12ce9",
}
METHOD = dict(
    strategies=["A", "B", "C", "D"],
    tau=TAU,
    generation_max_new_tokens=64,
    sufficiency_max_new_tokens=32,
    timeout_seconds=300,
    batch_size=1,
    model_dtype="bfloat16",
    do_sample=False,
    order_seed=48,
    automatic_answer_judge="excluded",
    automatic_context_judge="auxiliary_only",
    context_judge_contract={
        "model": "microsoft/Phi-4-mini-instruct",
        "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "prompts": "evaluator_prompts_v24_r2",
        "input": "question_and_three_ranked_documents_only",
        "budget": 256,
        "timeout_s": 300,
        "stop_at_timeouts": 2,
        "scope": "fixed_1200_after_G6",
        "answer_judgments": False,
    },
    primary="original.char_f1:D-C",
    primary_bootstrap_seed=45,
    human_bootstrap_seed=54,
    bootstrap_draws=2000,
    repeat_delay_hours=48,
    human_questions=60,
    context_repeats=6,
    final_output_visibility="sealed_until_G5b_and_G6",
)
REQUIRED_METHOD_FILES = {
    "scripts/run_experiment_v24.py",
    "scripts/review_v24.py",
    "scripts/report_v24.py",
    "src/rag_thesis/review_v24.py",
    "src/rag_thesis/report_v24.py",
    "tests/test_v24_execution.py",
    "tests/test_v24_review_report.py",
    "scripts/context_judge_v24.py",
    "src/rag_thesis/context_judge_v24.py",
    "tests/test_v24_context_judge.py",
}


def digest(value):
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def publish(path, value):
    """동일 디렉터리 임시 파일을 완성한 뒤 덮어쓰기 없는 링크로 공개한다."""
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(name, path)
        _sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def lock(directory):
    with (directory / "orchestration.lock").open("a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def private_dir(root, relative):
    path = contained_path(root, Path(relative))
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.stat().st_mode & 0o077:
        raise ValueError("sealed_directory_permissions_required")
    return path


def code_hashes(root):
    files = [
        p
        for pattern in (
            "src/rag_thesis/*.py",
            "scripts/*.py",
            "tests/**/*.py",
            "prompts/*.txt",
            "evaluator_prompts_v24_r2/*.txt",
        )
        for p in root.glob(pattern)
        if "__pycache__" not in p.parts
    ]
    hashes = {
        str(p.relative_to(root)): file_sha256(contained_path(root, p))
        for p in sorted(files)
    }
    if not REQUIRED_METHOD_FILES <= hashes.keys():
        raise ValueError("complete_v24_execution_review_reporting_and_tests_required")
    return hashes


def basis(root):
    """과거 명세뿐 아니라 실제 의존 파일과 원문, 표집을 재확인한다."""
    for relative, expected in PINS.items():
        _hash_matches(contained_path(root, Path(relative)), expected)
    for name, h in _object(
        root / "diagnostics/v24-pilot-r2-source-manifest.json"
    ).items():
        _hash_matches(contained_path(root, Path(name)), h)
    approval = _object(root / BASE_APPROVAL)
    checked = verify_protocol_inputs(
        root,
        tuple(Path(g["path"]) for g in approval["required_prerequisites"]),
        Path(BASE_APPROVAL),
    )
    if set(checked["verified_gate_ids"]) != {"G1", "G2", "G3", "G4b"}:
        raise ValueError("restored_parent_gates_required")
    seed = _object(root / RECOVERY_SEED)
    if seed.get("schema") != "hufs-recovery-seed-v1":
        raise ValueError("verified_recovery_seed_required")
    for prereq in approval["required_prerequisites"]:
        parent_gate = _object(root / prereq["path"])
        if set(seed["historical_groups"][prereq["gate_id"]]) != set(
            parent_gate["evidence_paths"]
        ) or any(
            seed["files"][name]["expected_sha256"] != expected
            for name, expected in parent_gate["evidence_sha256"].items()
        ):
            raise ValueError("recovery_inventory_and_historical_evidence_disagree")
    package = _object(root / PACKAGE / "manifest.json")
    if (
        package.get("protocol_id") != PROTOCOL
        or package.get("status") != "staged_not_released"
        or package.get("human_labels") != 0
        or package.get("parent_plan_sha256") != PINS[PARENT]
    ):
        raise ValueError("invalid_staged_audit_package")
    for name, h in package["files_sha256"].items():
        _hash_matches(contained_path(root, Path(PACKAGE) / name), h)
    parent = _object(root / PARENT)
    prepared, _ = read_bundle(root / "data/prepared/v1")
    retrieved, _ = read_bundle(root / "data/retrieval/v2")
    labels = {r["query_id"]: r for r in prepared["labels"]}
    eligible = [
        r
        for r in retrieved["eligible_ids"]
        if labels[r["query_id"]]["split"] == "validation"
    ]
    replay = plan_final(prepared["queries"], prepared["labels"], eligible)
    cohort = (
        json.dumps(
            sorted(replay["query_ids"]), ensure_ascii=False, separators=(",", ":")
        )
        + "\n"
    ).encode()
    if (
        sha256(cohort).hexdigest()
        != seed["validation_cohort"]["sorted_ids_json_lf_sha256"]
    ):
        raise ValueError("recovery_validation_cohort_changed")
    if (
        any(parent.get(k) != v for k, v in replay.items())
        or parent["input_sha256"] != package["input_manifest_sha256"]
    ):
        raise ValueError("parent_sample_binding_changed")
    audit = derive_plan(parent, PINS[PARENT])
    if audit != _object(root / SAMPLE):
        raise ValueError("v24_audit_mapping_changed")
    queries = {r["query_id"]: r for r in prepared["queries"]}
    hits = {r["query_id"]: r for r in retrieved["retrievals"]}
    docs = {r["doc_id"]: r for r in prepared["corpus"]}
    if make_items(audit, queries, hits, docs) != json.loads((root / ITEMS).read_text()):
        raise ValueError("v24_audit_original_text_changed")
    if (
        _object(root / THRESHOLD)["selection"]["tau"] != TAU
        or _object(root / "runs/evaluator-pilot-v24-r2/report.json")["groups"][
            "faithfulness"
        ]["errors"]
        != 29
    ):
        raise ValueError("frozen_method_selection_changed")
    return dict(
        parent_plan_path=PARENT,
        parent_plan_sha256=PINS[PARENT],
        audit_plan_path=SAMPLE,
        audit_plan_sha256=PINS[SAMPLE],
        items_path=ITEMS,
        items_sha256=PINS[ITEMS],
        package_manifest_path=PACKAGE + "/manifest.json",
        package_manifest_sha256=PINS[PACKAGE + "/manifest.json"],
        evidence_sha256=PINS.copy(),
        method=METHOD.copy(),
        code_sha256=code_hashes(root),
    )


def current_job(root):
    require_school_job(root)
    # 학교 Job 262에서 SLURM_JOB_ID는 비어 있었고 호스트는 gpu3-pod-262였다.
    job = platform.node().rsplit("-", 1)[-1]
    if (
        os.environ.get("SLURM_JOB_ID", job) != job
        or root.name == "korean-rag-thesis"
        or root.parent != (Path.home() / "workspace").resolve(strict=True)
    ):
        raise ValueError("separate_recovery_root_and_school_job_id_required")
    # 프롬프트는 동결 모듈의 __file__ 기준으로 읽힌다.
    if Path(__file__).resolve().parents[2] != root:
        raise ValueError("execute_code_from_checked_root")
    return job


def _runtime(fresh):
    if fresh:
        from . import fresh_runtime_v24

        return (
            fresh_runtime_v24.load_runtime_inputs,
            fresh_runtime_v24.measure_retrieval,
            fresh_runtime_v24.make_generator,
        )
    return load_runtime_inputs, measure_retrieval, make_generator


def _warmup_ids(root, gate):
    path = (
        gate["pilot_manifest_path"]
        if gate.get("execution_mode") == "independent_fresh_v24"
        else "runs/pilot-v2/manifest.json"
    )
    return _object(contained_path(root, path))["plan"]["warmup_query_ids"]


def _regression_requirements(fresh):
    modules = ["test_v24_execution", "test_v24_review_report"]
    if fresh:
        return modules + ["test_v24_fresh_pilot", "test_v24_fresh_execution"], 306
    return modules, 271


def school_checks(root, destination, *, fresh=False):
    """새 복구 환경에서 실제 테스트와 BGE→Qwen 예열·추론을 수행한다."""
    verify_execution_environment(root)
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1")
    with (destination / "tests.log").open("xb") as log:
        p = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-v", "-s", "tests"],
            env=env,
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    output = (destination / "tests.log").read_text()
    modules, minimum = _regression_requirements(fresh)
    if (
        p.returncode
        or not re.search(r"\nOK\s*$", output)
        or not all(name in output for name in modules)
    ):
        raise ValueError("school_method_regression_failed")
    counts = re.findall(r"^Ran (\d+) tests? in ", output, re.MULTILINE)
    if not counts or int(counts[-1]) < minimum:
        raise ValueError("incomplete_school_regression")
    load, measure, generator = _runtime(fresh)
    inputs = load(root)
    ids = inputs["warmup_ids"]
    measured = measure(root, ids, ids, destination / "warmup-retrieval")
    worker = generator(
        root, {q: inputs["queries"][q] for q in ids}, measured, destination
    )
    try:
        result = worker(
            [{"role": "user", "content": "가상 환경 점검입니다. 숫자 1을 답하세요."}],
            max_new_tokens=32,
            timeout_s=300,
        )
        if result.finish_reason != "eos" or not result.raw_output.strip():
            raise ValueError("recovery_Qwen_generation_failed")
    finally:
        worker.close()
    return {
        "test_count": int(counts[-1]),
        "synthetic_response_finish": result.finish_reason,
        "warmup_count": len(measured),
        "required_case_modules": modules,
    }


def _same_gate_path(root, supplied, required):
    if contained_path(root, Path(supplied)) != contained_path(root, Path(required)):
        raise ValueError("canonical_gate_path_required")


def _files(root, directory):
    return {
        str(p.relative_to(root)): file_sha256(contained_path(root, p))
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def _verify_preflight(root, gate):
    proof = gate["preflight"]
    modules, minimum = _regression_requirements(
        gate.get("execution_mode") == "independent_fresh_v24"
    )
    if aware_datetime(gate.get("checked_at")) > datetime.now(timezone.utc):
        raise ValueError("future_method_freeze")
    directory = contained_path(root, Path(proof["directory"]))
    if (
        not directory.is_relative_to(root / "diagnostics/v24-preflight")
        or not re.fullmatch("[0-9]+", proof["job_id"])
        or proof["recovery_root"] != str(root)
        or proof["test_count"] < minimum
        or proof.get("required_case_modules") != modules
        or proof["warmup_count"] != 5
        or proof["synthetic_response_finish"] != "eos"
        or not proof["files_sha256"]
        or _files(root, directory) != proof["files_sha256"]
    ):
        raise ValueError("current_recovery_preflight_evidence_changed")
    log = (directory / "tests.log").read_text()
    if (
        not re.search(r"\nOK\s*$", log)
        or not re.search(
            r"^Ran " + str(proof["test_count"]) + r" tests? in ", log, re.MULTILINE
        )
        or any(name not in log for name in modules)
    ):
        raise ValueError("successful_bound_school_test_log_required")
    if not re.fullmatch(r"gpu[0-9]+-pod-" + proof["job_id"], proof["host"]):
        raise ValueError("school_preflight_host_job_binding_changed")
    warmups = _warmup_ids(root, gate)
    warm_measure = directory / "warmup-retrieval"
    for q in warmups:
        row = _object(contained_path(root, warm_measure / (q + ".json")))
        if row.get("query_id") != q or row.get("retrieval_ms", -1) < 0:
            raise ValueError("recovery_retrieval_smoke_required")
    warm_events = [_object(p) for p in directory.glob("warmup-*.json")]
    calls = [_object(p) for p in directory.glob("model-call-*.json")]
    if not any(
        "RTX 4000 Ada" in event.get("device", "")
        and event.get("dtype") == "torch.bfloat16"
        and {
            (r["query_id"], r["stage"])
            for r in event["calls_excluded_from_research_latency"]
        }
        == {(q, s) for q in warmups for s in ("answer", "abstain", "sufficiency")}
        for event in warm_events
    ):
        raise ValueError("real_warmup_model_load_required")
    if not any(
        c.get("max_new_tokens") == 32
        and c.get("finish_reason") == "eos"
        and c.get("output_tokens", 0) > 0
        for c in calls
    ):
        raise ValueError("real_Qwen_synthetic_call_required")
    for relative, h in gate["snapshot_sha256"].items():
        _hash_matches(contained_path(root, directory / "source-snapshot" / relative), h)
    if gate["snapshot_sha256"] != gate["code_sha256"]:
        raise ValueError("frozen_source_snapshot_changed")


def freeze(root, *, fresh=False):
    root = Path(root).resolve(strict=True)
    job = current_job(root)
    gatepath = contained_path(root, Path(G5A))
    if gatepath.exists():
        record = load_g5a(root, gatepath)
        if (record.get("execution_mode") == "independent_fresh_v24") != fresh:
            raise ValueError("experiment_root_already_frozen_in_other_mode")
        return record
    blocked = (RUN, G6, PACKAGE + "/private/review-live/ledger.sqlite3")
    if any(contained_path(root, Path(name)).exists() for name in blocked):
        raise ValueError("final_outputs_or_review_predate_freeze")
    if fresh:
        from .fresh_basis_v24 import fresh_basis

        initial = fresh_basis(root, stage=True)
        check = fresh_basis
    else:
        initial = basis(root)
        check = basis
    directory = private_dir(root, "diagnostics/v24-preflight/" + uuid4().hex)
    for rel, h in initial["code_sha256"].items():
        dest = directory / "source-snapshot" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(contained_path(root, Path(rel)).read_bytes())
        _hash_matches(dest, h)
    checks = (
        school_checks(root, directory, fresh=True)
        if fresh
        else school_checks(root, directory)
    )
    if check(root) != initial or any(
        contained_path(root, Path(name)).exists() for name in blocked
    ):
        raise ValueError("method_changed_during_freeze")
    record = {
        "protocol_id": PROTOCOL,
        "schema_version": 1,
        "gate_id": "G5a",
        "status": "passed",
        **initial,
        "snapshot_sha256": initial["code_sha256"],
        "preflight": {
            **checks,
            "job_id": job,
            "host": platform.node(),
            "recovery_root": str(root),
            "directory": str(directory.relative_to(root)),
            "files_sha256": _files(root, directory),
        },
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    _verify_preflight(root, record)
    publish(gatepath, record)
    return record


def load_g5a(root, gate_path):
    _same_gate_path(Path(root), gate_path, G5A)
    root = Path(root).resolve(strict=True)
    gate = _object(root / G5A)
    if (
        gate.get("protocol_id"),
        gate.get("schema_version"),
        gate.get("gate_id"),
        gate.get("status"),
    ) != (PROTOCOL, 1, "G5a", "passed"):
        raise ValueError("v24_G5a_required")
    if gate.get("execution_mode") == "sealed_ssd_v24":
        from .sealed_gate_v24 import load_method

        return load_method(root, gate_path)
    if "execution_mode" in gate:
        if gate["execution_mode"] != "independent_fresh_v24":
            raise ValueError("unknown_experiment_mode")
        from .fresh_basis_v24 import fresh_basis

        expected = fresh_basis(root)
    else:
        expected = basis(root)
    if any(gate.get(key) != value for key, value in expected.items()):
        raise ValueError("G5a_frozen_input_or_code_changed")
    _verify_preflight(root, gate)
    return gate


def _plan(root, gate):
    sample = _object(root / gate["parent_plan_path"])
    warmups = _warmup_ids(root, gate)
    plan = build_experiment_plan("final", sample["query_ids"], warmups, TAU)
    plan["protocol_id"] = PROTOCOL
    if len(plan["tasks"]) != 4800:
        raise ValueError("expected_4800_tasks")
    return plan


def _record_path(run, qid, strategy):
    return run / "terminals" / (digest([qid, strategy]) + ".json")


def _timing_hashes(root, run, plan):
    timing = run / "retrieval_measured"
    files = [
        timing / "manifest.json",
        *(timing / (q + ".json") for q in plan["query_ids"]),
    ]
    return {
        str(p.relative_to(root)): file_sha256(contained_path(root, p)) for p in files
    }


def _identity(root, run, gate):
    plan = _plan(root, gate)
    return {
        "protocol_id": PROTOCOL,
        "schema_version": 1,
        "g5a_path": G5A,
        "g5a_sha256": file_sha256(root / G5A),
        "plan": plan,
        "retrieval_timing_sha256": _timing_hashes(root, run, plan),
    }


def _read_terminal(root, run, path, key, identity):
    from .contracts import Prediction

    marker = _object(contained_path(root, path))
    if not re.fullmatch("[0-9a-f]{32}", marker.get("attempt_id", "")):
        raise ValueError("invalid_execution_attempt")
    start = _object(
        contained_path(root, run / "attempts" / (marker["attempt_id"] + ".json"))
    )
    record = Prediction(**marker["prediction"])
    _validate(record)
    if (
        [record.query_id, record.strategy] != list(key)
        or record.run_config_id != identity
        or start.get("key") != list(key)
        or start.get("run_config_id") != identity
        or start.get("attempt_id") != marker["attempt_id"]
        or not re.fullmatch("[0-9]+", start.get("job_id", ""))
        or aware_datetime(start.get("started_at")) > datetime.now(timezone.utc)
        or (record.status == "answer" and not record.answer_text.strip())
    ):
        raise ValueError("invalid_terminal_lineage")
    return record


def _check_decision(record, measured, *, tau=TAU):
    """저장된 상태가 실제 게이트와 실제 생성 종료 기록에서 도출되는지 확인한다."""
    if (
        measured["query_id"] != record.query_id
        or measured["retrieval_ms"] != record.timing_ms["retrieval"]
    ):
        raise ValueError("terminal_measurement_disagrees")
    judge = record.finish_reason["judge"]
    answer = record.finish_reason["answer"]
    if record.strategy != "D" and (
        judge != "not_called"
        or record.raw_gate_output
        or record.gate_result is not None
    ):
        raise ValueError("unexpected_judge_call")
    if record.strategy == "D":
        if judge == "not_called":
            raise ValueError("two_stage_judge_call_required")
        decision = None
        if judge == "eos":
            try:
                decision = parse_sufficiency(record.raw_gate_output)
            except (ValueError, TypeError):
                pass
        if record.gate_result is not decision:
            raise ValueError("raw_judge_decision_disagrees")
        if decision is None:
            expected_error = (
                judge
                if judge != "eos"
                else "invalid_gate_json"
                if record.raw_gate_output.strip()
                else "empty_output"
            )
            if (
                record.status != "error"
                or record.error_type != expected_error
                or answer != "not_called"
            ):
                raise ValueError("judge_failure_mislabeled")
            return
    rejected = (
        record.strategy == "C"
        and should_abstain(measured["scores"][0], tau)
        or record.strategy == "D"
        and record.gate_result is False
    )
    if rejected:
        if (
            record.status != "abstain"
            or answer != "not_called"
            or record.raw_output != "ABSTAIN"
        ):
            raise ValueError("gate_abstention_mislabeled")
    elif answer == "not_called" or classify_answer(record.raw_output, answer) != (
        record.status,
        record.answer_text,
    ):
        raise ValueError("terminal_answer_mislabeled")


def _terminals(root, run, plan, identity):
    directory = contained_path(root, run / "terminals")
    allowed = {
        _record_path(run, t["query_id"], t["strategy"]).name: (
            t["query_id"],
            t["strategy"],
        )
        for t in plan["tasks"]
    }
    completed, measurements = {}, {}
    for path in directory.iterdir():
        # Atomic publication may leave an unlinked temporary payload on process death.
        if path.name.startswith(".pending-"):
            continue
        if path.name not in allowed:
            raise ValueError("unexpected_terminal_file")
        key = allowed[path.name]
        completed[key] = _read_terminal(root, run, path, key, identity)
        q = key[0]
        if q not in measurements:
            measurements[q] = _object(
                contained_path(root, run / "retrieval_measured" / (q + ".json"))
            )
        _check_decision(completed[key], measurements[q])
    if sum(p.error_type == "timeout" for p in completed.values()) >= 2:
        raise RuntimeError("repeated_timeouts_requires_review")
    return completed


def _journal_bytes(plan, completed):
    return b"".join(
        (
            json.dumps(
                asdict(completed[(t["query_id"], t["strategy"])]),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        for t in plan["tasks"]
    )


def _journal(run, payload):
    path = run / "predictions.jsonl"
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("immutable_predictions_mismatch")
        return
    fd, name = tempfile.mkstemp(prefix=".pending-journal-", dir=run)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.link(name, path)
        _sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def _g6_data(root, gate):
    run = contained_path(root, Path(RUN))
    if run.stat().st_mode & 0o077:
        raise ValueError("sealed_directory_permissions_required")
    identity = _identity(root, run, gate)
    config_id = digest(identity)
    if _object(run / "manifest.json") != {**identity, "run_config_id": config_id}:
        raise ValueError("sealed_run_identity_changed")
    completed = _terminals(root, run, identity["plan"], config_id)
    if len(completed) != 4800:
        raise ValueError("4800_terminal_keys_required")
    expected = _journal_bytes(identity["plan"], completed)
    predictions = contained_path(root, run / "predictions.jsonl")
    if not predictions.is_file() or predictions.read_bytes() != expected:
        raise ValueError("journal_and_terminals_disagree")
    if load_completed(predictions, config_id) != completed:
        raise ValueError("prediction_schema_or_key_mismatch")
    return {
        **{
            name: gate[name]
            for name in (
                "parent_plan_path",
                "parent_plan_sha256",
                "audit_plan_path",
                "audit_plan_sha256",
                "items_path",
                "items_sha256",
                "package_manifest_path",
                "package_manifest_sha256",
            )
        },
        "protocol_id": PROTOCOL,
        "schema_version": 1,
        "gate_id": "G6",
        "status": "passed",
        "g5a_path": G5A,
        "g5a_sha256": identity["g5a_sha256"],
        "run_dir": RUN,
        "run_config_id": config_id,
        "manifest_sha256": file_sha256(run / "manifest.json"),
        "predictions_path": str(predictions.relative_to(root)),
        "predictions_sha256": sha256(expected).hexdigest(),
        "terminal_count": len(completed),
        "error_count": sum(p.status == "error" for p in completed.values()),
        "logs_sha256": {
            **_files(root, run / "attempts"),
            **_files(root, run / "events"),
        },
        "terminal_files_digest": digest(
            {str(k): file_sha256(_record_path(run, *k)) for k in completed}
        ),
        "human_decisions_required_before_answer_release": "G5b",
    }


def load_g6(root, gate_path):
    _same_gate_path(Path(root), gate_path, G6)
    root = Path(root).resolve(strict=True)
    gate = load_g5a(root, G5A)
    if gate.get("execution_mode") == "sealed_ssd_v24":
        from .sealed_complete_v24 import load_complete

        return load_complete(root, gate_path)
    record = _object(root / G6)
    stamp = aware_datetime(record.get("checked_at"))
    if not aware_datetime(gate["checked_at"]) <= stamp <= datetime.now(
        timezone.utc
    ) or record != {**_g6_data(root, gate), "checked_at": record["checked_at"]}:
        raise ValueError("sealed_G6_evidence_changed")
    return record


def _ensure_manifest(path, value):
    if path.exists():
        if _object(path) != value:
            raise ValueError("frozen_run_changed")
    else:
        publish(path, value)


def run_final(root, g5a_path):
    root = Path(root).resolve(strict=True)
    job = current_job(root)
    gate = load_g5a(root, g5a_path)
    if gate.get("execution_mode") == "sealed_ssd_v24":
        raise ValueError("sealed_mode_requires_encrypted_worker")
    if contained_path(root, Path(G6)).exists():
        return load_g6(root, G6)
    verify_execution_environment(root)
    run = private_dir(root, RUN)
    with lock(run):
        if (root / G6).exists():
            return load_g6(root, G6)
        for name in ("events", "attempts", "terminals"):
            private_dir(root, Path(RUN) / name)
        plan = _plan(root, gate)
        preplan = {
            "protocol_id": PROTOCOL,
            "g5a_sha256": file_sha256(root / G5A),
            "plan": plan,
        }
        _ensure_manifest(run / "planning.json", preplan)
        if (run / "manifest.json").exists():
            old = _object(run / "manifest.json")
            if not isinstance(old.get("retrieval_timing_sha256"), dict):
                raise ValueError("frozen_retrieval_required")
            for name, value in old["retrieval_timing_sha256"].items():
                _hash_matches(contained_path(root, Path(name)), value)
        elif any((run / "terminals").iterdir()) or (run / "predictions.jsonl").exists():
            raise ValueError("orphan_terminals_without_manifest")
        load, measure, generator = _runtime(
            gate.get("execution_mode") == "independent_fresh_v24"
        )
        measured = measure(
            root,
            plan["query_ids"],
            plan["warmup_query_ids"],
            run / "retrieval_measured",
        )
        identity = _identity(root, run, gate)
        config_id = digest(identity)
        _ensure_manifest(
            run / "manifest.json", {**identity, "run_config_id": config_id}
        )
        completed = _terminals(root, run, plan, config_id)
        if (run / "predictions.jsonl").exists() and len(completed) != 4800:
            raise ValueError("orphan_incomplete_journal")
        if len(completed) < 4800:
            inputs = load(root)
            ids = plan["warmup_query_ids"]
            worker = generator(
                root,
                {q: inputs["queries"][q] for q in ids},
                {q: cached_retrieval(inputs, q) for q in ids},
                run / "events",
            )
            index = 0

            def persist():
                nonlocal index
                for event in worker.events[index:]:
                    publish(run / "events" / ("worker-" + uuid4().hex + ".json"), event)
                    index += 1

            def generate(messages, max_new_tokens, timeout_s):
                try:
                    return worker(
                        messages, max_new_tokens=max_new_tokens, timeout_s=timeout_s
                    )
                finally:
                    persist()

            timeouts = sum(p.error_type == "timeout" for p in completed.values())
            try:
                for task in plan["tasks"]:
                    q, s = key = (task["query_id"], task["strategy"])
                    if key in completed:
                        continue
                    attempt = uuid4().hex
                    publish(
                        run / "attempts" / (attempt + ".json"),
                        {
                            "attempt_id": attempt,
                            "key": list(key),
                            "job_id": job,
                            "run_config_id": config_id,
                            "started_at": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    prediction = run_strategy(
                        inputs["queries"][q],
                        measured[q],
                        s,
                        TAU,
                        generate,
                        run_config_id=config_id,
                        timeout_s=300,
                    )
                    _validate(prediction)
                    publish(
                        _record_path(run, q, s),
                        {"attempt_id": attempt, "prediction": asdict(prediction)},
                    )
                    completed[key] = prediction
                    if prediction.error_type == "timeout":
                        timeouts += 1
                        if timeouts >= 2:
                            raise RuntimeError("repeated_timeouts_requires_review")
            finally:
                try:
                    worker.close()
                finally:
                    persist()
        if len(completed) != 4800:
            raise ValueError("4800_terminal_keys_required")
        _journal(run, _journal_bytes(plan, completed))
        # Re-open all dependency hashes after generation, before committing a pass.
        result = _g6_data(root, load_g5a(root, g5a_path))
        result["checked_at"] = datetime.now(timezone.utc).isoformat()
        publish(root / G6, result)
        return result
