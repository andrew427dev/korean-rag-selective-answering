"""봉인된 보조 충분성 평가. 모델에는 질문과 순위가 고정된 지문 3개만 전달한다."""

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from uuid import uuid4

from .artifacts import file_sha256
from .contracts import GenerationResult
from .evaluator_v24 import (
    ASSET_FILES,
    BUDGETS,
    INPUT_LIMIT,
    MODEL_ID,
    REVISION,
    EvaluatorFactory,
    messages_for,
    quota_available,
    require_capacity,
    unique_object,
    validate_judgment,
)
from .execution_v24 import (
    G5A,
    G6,
    current_job,
    digest,
    load_g6,
    lock,
    private_dir,
    publish,
)
from .protocol_v23 import contained_path, _hash_matches, _object
from .runtime import IsolatedGenerator

RUN_DIR = "runs/context-v24-v1"
PACKAGE_PATH = RUN_DIR + "/package.json"
PROMPTS = "evaluator_prompts_v24_r2"
ASSET_RECORD = "diagnostics/evaluator-v24-attempt1/verified-assets.json"
PILOT = "runs/evaluator-pilot-v24-r2"
HISTORICAL = {
    ASSET_RECORD: "633456bec5c9cee3ca41c8b2cd1326f476e63f579c1076cb6affbfbba8bb5069",
    PILOT
    + "/token-lengths.json": "5198e6199de53fe70fc1465c6e9d3ad5ae5aa7f5c1392e592bd50c1d9c4b5f37",
    PILOT
    + "/judgments.jsonl": "58ebcdfe101d0e47d49ff5491113ac989bf1769bee5fbf358993c86b020831d3",
}
TAGS = ("S", "I", "U", "judge_error")


def now():
    return datetime.now(timezone.utc).isoformat()


def _rows(root, bundle, name):
    # 원래 정답·표지 파일은 이 작업 목록에 넣지 않는다.
    folder = contained_path(root, Path(bundle))
    path = contained_path(root, folder / name)
    spec = _object(folder / "manifest.json")["files"][name]
    _hash_matches(path, spec["sha256"])
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line, object_pairs_hook=unique_object) for line in stream]
    if len(rows) != spec["rows"] or path.stat().st_size != spec["bytes"]:
        raise ValueError("context_input_bundle_changed")
    return rows


def task_inputs(root, ids):
    """원래 정답·전략이나 실제 답변을 받을 인자 자체가 없는 평가 입력 경계."""
    if len(ids) != 1200 or len(set(ids)) != 1200:
        raise ValueError("fixed_1200_required")

    def project(rows, key, value):
        result = {row[key]: row[value] for row in rows}
        if len(result) != len(rows):
            raise ValueError("duplicate_context_source_identity")
        return result

    questions = project(
        _rows(root, "data/prepared/v1", "queries.jsonl"), "query_id", "question"
    )
    documents = project(
        _rows(root, "data/prepared/v1", "corpus.jsonl"), "doc_id", "text"
    )
    hits = project(
        _rows(root, "data/retrieval/v2", "retrievals.jsonl"), "query_id", "document_ids"
    )
    tasks = {}
    for q in sorted(ids):
        if len(hits[q]) != 3 or len(set(hits[q])) != 3:
            raise ValueError("three_distinct_ranked_documents_required")
        tasks[q] = {
            "question": questions[q],
            "documents": [documents[d] for d in hits[q]],
        }
    return tasks


def bound_inputs(root):
    g6 = load_g6(root, G6)
    method = _object(root / G5A)["method"]
    judge = method["context_judge_contract"]
    if (
        method["automatic_answer_judge"] != "excluded"
        or method["automatic_context_judge"] != "auxiliary_only"
        or judge
        != {
            "model": MODEL_ID,
            "revision": REVISION,
            "prompts": PROMPTS,
            "input": "question_and_three_ranked_documents_only",
            "budget": 256,
            "timeout_s": 300,
            "stop_at_timeouts": 2,
            "scope": "fixed_1200_after_G6",
            "answer_judgments": False,
        }
        or g6["g5a_sha256"] != file_sha256(root / G5A)
    ):
        raise ValueError("independent_context_only_frozen_method_required")
    for path, h in HISTORICAL.items():
        _hash_matches(contained_path(root, Path(path)), h)
    pilot = _object(root / PILOT / "report.json")
    if (
        pilot["judgments_sha256"] != HISTORICAL[PILOT + "/judgments.jsonl"]
        or pilot["groups"]["context"]["calls"] != 40
        or pilot["groups"]["context"]["errors"] != 0
    ):
        raise ValueError("context_r2_pilot_not_eligible")
    ids = _object(root / g6["parent_plan_path"])["query_ids"]
    tasks = task_inputs(root, ids)
    lengths = {}
    all_lengths = json.loads((root / PILOT / "token-lengths.json").read_text())
    for row in all_lengths:
        if row["task"] == "context" and row["query_id"] in tasks:
            q, n = row["query_id"], row["input_tokens"]
            if q in lengths or type(n) is not int or not 1 <= n <= INPUT_LIMIT:
                raise ValueError("frozen_context_length_invalid")
            lengths[q] = n
    if set(tasks) != set(lengths):
        raise ValueError("incomplete_context_length_audit")
    specs = _object(root / ASSET_RECORD)
    if (
        specs["model_id"] != MODEL_ID
        or specs["revision"] != REVISION
        or set(specs["files"]) != set(ASSET_FILES)
        or specs["path"] != "models/phi-4-mini-instruct/" + REVISION
    ):
        raise ValueError("unverified_phi_assets")
    manifest = {
        "protocol_id": "korean-rag-v2.4",
        "purpose": "auxiliary_context_only",
        "g5a_sha256": g6["g5a_sha256"],
        "g6_sha256": file_sha256(root / G6),
        "asset_record_sha256": HISTORICAL[ASSET_RECORD],
        "decision": judge,
        "inputs_sha256": {q: digest(task) for q, task in tasks.items()},
        "input_tokens": lengths,
        "human_labels_or_final_answers_in_model_input": False,
    }
    return manifest, tasks


def available_personal_bytes(root):
    try:
        quota = subprocess.run(["quota", "-v"], capture_output=True, text=True, timeout=15)
        if quota.returncode == 0:
            return min(quota_available(quota.stdout), shutil.disk_usage(root).free)
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    # 새 실험에 한해 운영자가 확인한 개인 한도와 현재 계정 사용량을 결합한다.
    evidence_path = contained_path(root, "ops/personal-storage.json")
    if (root.parent != (Path.home() / "workspace").resolve()
            or not re.fullmatch(r"korean-rag-thesis-fresh-[a-z0-9]+(?:-[a-z0-9]+)*", root.name)
            or not evidence_path.is_file()):
        raise ValueError("current_personal_quota_required")
    evidence = _object(evidence_path)
    observed = datetime.fromisoformat(evidence["verified_at"])
    limit = evidence.get("quota_limit_bytes")
    if (evidence.get("safe_to_write_new_run_workspace") is not True
            or evidence.get("approved_root") != str(root)
            or evidence.get("capacity_source") != "operator_account_specific"
            or not evidence.get("confirmation_reference") or observed.tzinfo is None
            or not timedelta(0) <= datetime.now(timezone.utc) - observed <= timedelta(days=1)
            or type(limit) is not int or limit <= 0):
        raise ValueError("current_personal_quota_required")
    used = int(subprocess.check_output(["du", "-sx", "-B1", str(Path.home())],
                                      text=True, timeout=120).split()[0])
    if used < 0:
        raise ValueError("invalid_account_usage")
    return max(0, min(limit - used, shutil.disk_usage(root).free))


def evaluator_assets(root, manifest, tasks):
    capacity = require_capacity(available_personal_bytes(root), 0)
    fields = _object(root / ASSET_RECORD)
    folder = contained_path(root, Path(fields["path"]))
    if {f.name for f in folder.iterdir() if f.name != ".cache"} != set(ASSET_FILES):
        raise ValueError("unexpected_or_missing_phi_files")
    for name, spec in fields["files"].items():
        p = contained_path(root, folder / name)
        if (
            p.stat().st_size != spec["bytes"]
            or spec.get("official_hash_verified") is not True
        ):
            raise ValueError("phi_asset_size_changed")
        _hash_matches(p, spec["sha256"])
    import torch
    from transformers import AutoTokenizer

    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or not torch.cuda.is_bf16_supported()
        or "RTX 4000 Ada" not in torch.cuda.get_device_name(0)
    ):
        raise ValueError("single_school_Ada_BF16_required")
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    for q, task in tasks.items():
        messages = prompt(root, task)
        n = len(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                padding=False,
                truncation=False,
            )
        )
        if n != manifest["input_tokens"][q] or n > INPUT_LIMIT:
            raise ValueError("frozen_full_context_length_changed")
    return IsolatedGenerator(EvaluatorFactory(str(folder))), capacity


def prompt(root, task):
    if set(task) != {"question", "documents"}:
        raise ValueError("judge_model_input_is_not_allowlisted")
    return messages_for("context", task["question"], task["documents"], root / PROMPTS)


def parse_terminal(generation, documents, expected_tokens):
    if not isinstance(generation, dict) or set(generation) != set(
        GenerationResult.__dataclass_fields__
    ):
        raise ValueError("invalid_judge_generation_schema")
    raw = GenerationResult(**generation)
    if (
        not isinstance(raw.raw_output, str)
        or raw.finish_reason not in ("eos", "max_tokens", "timeout", "runtime_error")
        or type(raw.elapsed_ms) not in (int, float)
        or not math.isfinite(raw.elapsed_ms)
        or raw.elapsed_ms < 0
    ):
        raise ValueError("invalid_judge_generation")
    for val in (raw.input_tokens, raw.output_tokens):
        if val is None and raw.finish_reason in ("timeout", "runtime_error"):
            continue
        if type(val) is not int or val < 0:
            raise ValueError("invalid_judge_token_count")
    if (
        (raw.input_tokens is not None and raw.input_tokens != expected_tokens)
        or (raw.output_tokens is not None and raw.output_tokens > BUDGETS["context"])
        or (raw.finish_reason == "eos") != (raw.error_type is None)
        or (raw.error_type is not None and not isinstance(raw.error_type, str))
    ):
        raise ValueError("judge_generation_contract_changed")
    try:
        parsed = validate_judgment(
            raw.raw_output, "context", documents, raw.finish_reason
        )
        return parsed["label"], parsed, None
    except ValueError as exc:
        return "judge_error", None, str(exc)


def _row_path(run, q):
    return run / "terminals" / (digest(q) + ".json")


def _read_rows(root, run, manifest, tasks):
    identity = digest(manifest)
    allowed = {_row_path(run, q).name: q for q in tasks}
    rows = {}
    for p in contained_path(root, run / "terminals").iterdir():
        if p.name.startswith(".pending-"):
            continue
        if p.name not in allowed:
            raise ValueError("unexpected_context_terminal")
        q = allowed[p.name]
        row = _object(contained_path(root, p))
        if (
            set(row)
            != {
                "query_id",
                "attempt",
                "identity",
                "input_sha256",
                "generation",
                "label",
                "parsed",
                "judge_error",
            }
            or row["query_id"] != q
            or row["identity"] != identity
            or row["input_sha256"] != manifest["inputs_sha256"][q]
            or not re.fullmatch("[a-f0-9]{32}", row["attempt"])
        ):
            raise ValueError("context_terminal_binding_changed")
        start = _object(
            contained_path(root, run / "attempts" / (row["attempt"] + ".json"))
        )
        if (
            start["query_id"] != q
            or start["attempt"] != row["attempt"]
            or start["identity"] != identity
            or not re.fullmatch("[0-9]+", start["job_id"])
        ):
            raise ValueError("context_attempt_binding_changed")
        label, parsed, error = parse_terminal(
            row["generation"], tasks[q]["documents"], manifest["input_tokens"][q]
        )
        if (row["label"], row["parsed"], row["judge_error"]) != (label, parsed, error):
            raise ValueError("context_raw_and_label_disagree")
        rows[q] = row
    if sum(r["generation"]["finish_reason"] == "timeout" for r in rows.values()) >= 2:
        raise RuntimeError("repeated_context_timeouts_requires_review")
    return rows


def package_record(root, manifest, tasks):
    run = contained_path(root, Path(RUN_DIR))
    if run.stat().st_mode & 0o077:
        raise ValueError("sealed_context_directory_required")
    if _object(run / "manifest.json") != manifest:
        raise ValueError("frozen_context_manifest_changed")
    rows = _read_rows(root, run, manifest, tasks)
    if set(rows) != set(tasks):
        raise ValueError("1200_context_terminals_required")
    counts = {label: sum(r["label"] == label for r in rows.values()) for label in TAGS}
    terminals = {q: file_sha256(_row_path(run, q)) for q in sorted(rows)}
    event_files = {
        str(p.relative_to(run)): file_sha256(contained_path(root, p))
        for d in ("attempts", "events")
        for p in sorted((run / d).iterdir())
        if p.is_file()
    }
    resources = {
        k: sum(
            r["generation"][k] for r in rows.values() if r["generation"][k] is not None
        )
        for k in ("elapsed_ms", "input_tokens", "output_tokens")
    }
    for k in ("input_tokens", "output_tokens"):
        resources[k + "_unknown"] = sum(
            r["generation"][k] is None for r in rows.values()
        )
    return {
        "protocol_id": "korean-rag-v2.4",
        "purpose": "auxiliary_context_only",
        "status": "complete",
        "g5a_sha256": manifest["g5a_sha256"],
        "g6_sha256": manifest["g6_sha256"],
        "manifest_sha256": file_sha256(run / "manifest.json"),
        "terminal_count": len(rows),
        "terminal_map_sha256": digest(terminals),
        "event_files_sha256": event_files,
        "counts": counts,
        "technical_error_rate": counts["judge_error"] / len(rows),
        "model_cost": resources,
        "labels": {q: rows[q]["label"] for q in sorted(rows)},
    }


def load_context_package(root):
    root = Path(root).resolve(strict=True)
    saved = _object(contained_path(root, Path(PACKAGE_PATH)))
    manifest, tasks = bound_inputs(root)
    if saved != package_record(root, manifest, tasks):
        raise ValueError("auxiliary_context_package_changed")
    g5a = _object(root / G5A)
    audit = _object(contained_path(root, Path(g5a["audit_plan_path"])))[
        "audit_query_ids"
    ]
    if (
        len(audit) != 60
        or len(set(audit)) != 60
        or not set(audit) <= saved["labels"].keys()
    ):
        raise ValueError("context_comparison_requires_frozen_60")
    return {
        **saved,
        "package_sha256": file_sha256(root / PACKAGE_PATH),
        "audit_query_ids": audit,
    }


def run_context(root):
    root = Path(root).resolve(strict=True)
    job = current_job(root)
    if contained_path(root, Path(PACKAGE_PATH)).exists():
        return load_context_package(root)
    manifest, tasks = bound_inputs(root)
    worker, capacity = evaluator_assets(root, manifest, tasks)
    try:
        run = private_dir(root, RUN_DIR)
        with lock(run):
            if (root / PACKAGE_PATH).exists():
                return load_context_package(root)
            for name in ("attempts", "events", "terminals"):
                private_dir(root, Path(RUN_DIR) / name)
            if (run / "manifest.json").exists():
                if _object(run / "manifest.json") != manifest:
                    raise ValueError("frozen_context_manifest_changed")
            else:
                if any(
                    any((run / d).iterdir())
                    for d in ("attempts", "events", "terminals")
                ):
                    raise ValueError("context_records_without_manifest")
                publish(run / "manifest.json", manifest)
            rows = _read_rows(root, run, manifest, tasks)
            identity = digest(manifest)
            timeouts = sum(
                r["generation"]["finish_reason"] == "timeout" for r in rows.values()
            )
            event = uuid4().hex
            publish(
                run / "events" / (event + "-start.json"),
                {
                    "job_id": job,
                    "at": now(),
                    "capacity": capacity,
                    "identity": identity,
                },
            )
            try:
                for q, t in tasks.items():
                    if q in rows:
                        continue
                    attempt = uuid4().hex
                    publish(
                        run / "attempts" / (attempt + ".json"),
                        {
                            "attempt": attempt,
                            "query_id": q,
                            "identity": identity,
                            "job_id": job,
                            "at": now(),
                        },
                    )
                    result = worker(prompt(root, t), BUDGETS["context"], 300)
                    generation = asdict(result)
                    label, parsed, error = parse_terminal(
                        generation, t["documents"], manifest["input_tokens"][q]
                    )
                    row = {
                        "query_id": q,
                        "attempt": attempt,
                        "identity": identity,
                        "input_sha256": manifest["inputs_sha256"][q],
                        "generation": generation,
                        "label": label,
                        "parsed": parsed,
                        "judge_error": error,
                    }
                    publish(_row_path(run, q), row)
                    if result.finish_reason == "timeout":
                        timeouts += 1
                        if timeouts >= 2:
                            raise RuntimeError(
                                "repeated_context_timeouts_requires_review"
                            )
            finally:
                worker.close()
                publish(
                    run / "events" / (event + "-stop.json"),
                    {
                        "job_id": job,
                        "at": now(),
                        "identity": identity,
                        "worker_events": worker.events,
                    },
                )
            actual, checked_tasks = bound_inputs(root)
            if actual != manifest:
                raise ValueError("judge_inputs_changed_during_execution")
            publish(root / PACKAGE_PATH, package_record(root, actual, checked_tasks))
        return load_context_package(root)
    finally:
        worker.close()


def compare_context(package, human_by_query):
    """확정된 사람 60개 문항. 모델 입력/동결과 분리한 보고용 계산."""
    ids = package["audit_query_ids"]
    if len(ids) != 60 or len(set(ids)) != 60 or set(human_by_query) != set(ids):
        raise ValueError("paired_frozen_60_required")
    if any(v not in TAGS[:3] for v in human_by_query.values()):
        raise ValueError("invalid_human_context_label")
    matrix = {h: {a: 0 for a in TAGS} for h in TAGS[:3]}
    for q in ids:
        matrix[human_by_query[q]][package["labels"][q]] += 1

    def ratio(a, b):
        return a / b if b else None

    totals = {h: sum(v.values()) for h, v in matrix.items()}
    confirmed = totals["S"] + totals["I"]
    same = matrix["S"]["S"] + matrix["I"]["I"]
    scores = {}
    for h in ("S", "I"):
        predicted = matrix["S"][h] + matrix["I"][h]
        scores[h] = {
            "human_n": totals[h],
            "predicted_on_confirmed_n": predicted,
            "precision": ratio(matrix[h][h], predicted),
            "recall": ratio(matrix[h][h], totals[h]),
        }
    ba = (
        None
        if any(scores[h]["recall"] is None for h in scores)
        else sum(scores[h]["recall"] for h in scores) / 2
    )
    accuracy = ratio(same, confirmed)
    warnings = []
    for condition, label in [
        (totals["U"] / 60 > 0.2, "human_U_above_20pct"),
        (min(totals["S"], totals["I"]) < 10, "confirmed_class_below_10"),
        (
            accuracy is None or accuracy < 0.85,
            "confirmed_agreement_below_85pct_or_undefined",
        ),
        (ba is None or ba < 0.8, "balanced_accuracy_below_0.80_or_undefined"),
        (package["technical_error_rate"] > 0.02, "full_judge_error_above_2pct"),
    ]:
        if condition:
            warnings.append(label)
    return {
        "package_sha256": package["package_sha256"],
        "n": 60,
        "confirmed_n": confirmed,
        "human_counts": totals,
        "matrix": matrix,
        "three_class_matches": same + matrix["U"]["U"],
        "three_class_agreement": (same + matrix["U"]["U"]) / 60,
        "confirmed_matches": same,
        "confirmed_agreement": accuracy,
        "class_metrics": scores,
        "balanced_accuracy": ba,
        "audit_judge_errors": sum(m["judge_error"] for m in matrix.values()),
        "full_technical_error_rate": package["technical_error_rate"],
        "warnings": warnings,
    }
