"""독립 실행의 현재 학교 환경, 검색 감사, train 예비 원시 기록을 결합한다."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from .artifacts import file_sha256, read_bundle
from .evaluation_contracts import aware_datetime
from .journal import load_completed
from .pilot import pilot_cost_report, plan_pilot
from .protocol_v23 import PROMPT_HASHES, _hash_matches, _object, contained_path

FRESH_ENV = "diagnostics/fresh-environment-v24.json"
# 동결된 전처리·검색·예비 CLI의 경로 규약. 독립 root에서 새 G1만 이 이름에 연결한다.
G1_COMPAT = "diagnostics/G1-gate-20261004.json"
FRESH_RETRIEVAL = "diagnostics/fresh-retrieval-v24.json"
FRESH_PILOT = "diagnostics/fresh-pilot-v24.json"
PILOT_DIR = "runs/pilot-fresh-v24"
PREP = "data/prepared/v1"
RETRIEVAL = "data/retrieval/v2"
EMBEDDINGS = "data/embeddings/v1"
ORIGIN = PILOT_DIR + "/origin.json"
PILOT_IDS_SHA = "fd0b9e0f37400c42fa4f45efbbf3874755b37f23f0b26777fca8d7479b4099d5"
VERSION_PINS = {
    "requirements.lock.txt": "49eb36a683dd4b17387f1755902595b0192dacace93c7044caa48633f36b2931",
    "configs/assets.json": "7e49e2de5cf579669f1f52ba787bb4b573f4c5ffa4fd4adc60b1b380c795375b",
    **{f"prompts/{k}.txt": v for k, v in PROMPT_HASHES.items()},
}
PILOT_SETTINGS = {
    "phase": "pilot",
    "gpu": "RTX 4000 Ada",
    "batch_size": 1,
    "do_sample": False,
    "qwen_dtype": "bfloat16",
    "bge_dtype": "float32",
    "answer_max_new_tokens": 64,
    "judge_max_new_tokens": 32,
    "model_call_timeout_s": 300,
    "G2_gate_path": FRESH_RETRIEVAL,
    "retrieval_path": RETRIEVAL,
    "warmup_stages_each_of_five_questions": ["answer", "abstain", "sufficiency"],
}


def path(root, name):
    return contained_path(root, Path(name))


def _hashes(root, names):
    return {name: file_sha256(path(root, name)) for name in sorted(set(names))}


def _object_at(root, name):
    return _object(path(root, name))


def _check_root(root):
    if not re.fullmatch(r"korean-rag-thesis-fresh-[a-z0-9]+(?:-[a-z0-9]+)*", root.name):
        raise ValueError("dedicated_fresh_root_required")


def _check_header(root, record, gate_id):
    _check_root(root)
    if (
        record.get("gate_id") != gate_id
        or record.get("status") != "passed"
        or record.get("run_id") != root.name
        or record.get("workspace") != str(root)
        or not re.fullmatch(r"[1-9][0-9]*", record.get("job_id", ""))
        or record["hostname"].rsplit("-", 1)[-1] != record["job_id"]
        or not re.fullmatch(r"gpu\d+-pod-\d+", record["hostname"])
        or aware_datetime(record["checked_at"]) > datetime.now(timezone.utc)
    ):
        raise ValueError("current_school_run_required")
    for name, digest in record["evidence_sha256"].items():
        _hash_matches(path(root, name), digest)


def _header(root, gate_id, names, job, **values):
    return dict(
        gate_id=gate_id,
        status="passed",
        run_id=root.name,
        workspace=str(root),
        hostname=platform.node(),
        job_id=job,
        checked_at=datetime.now(timezone.utc).isoformat(),
        evidence_sha256=_hashes(root, names),
        **values,
    )


def _publish(root, name, value):
    from .execution_v24 import publish

    publish(path(root, name), value)


def environment(root, job):
    from .experiment_io import verify_execution_environment
    from .gpu_probe import probe_cuda
    import torch

    # 존재하는 과거 G1은 덮지 않으며 중단된 새 G1 링크 게시만 이어갈 수 있다.
    if not path(root, FRESH_ENV).exists():
        if path(root, G1_COMPAT).exists():
            raise ValueError("preexisting_G1_not_accepted")
        for name, digest in VERSION_PINS.items():
            _hash_matches(path(root, name), digest)
        verify_execution_environment(root)
        report = probe_cuda(torch)
        if not report["passed"]:
            raise ValueError("current_GPU_probe_failed:" + str(report["failures"]))
        gate = _header(root, "G1", VERSION_PINS, job, probe=report)
        _publish(root, FRESH_ENV, gate)
    if not path(root, G1_COMPAT).exists():
        os.link(path(root, FRESH_ENV), path(root, G1_COMPAT))
    return verify_environment(root)


def verify_environment(root):
    env = _object_at(root, FRESH_ENV)
    _check_header(root, env, "G1")
    p = env["probe"]
    if (
        env["evidence_sha256"] != VERSION_PINS
        or file_sha256(path(root, G1_COMPAT)) != file_sha256(path(root, FRESH_ENV))
        or p.get("passed") is not True
        or p.get("bf16_supported") is not True
        or p["operations"] != {"float32_matmul": True, "bfloat16_matmul": True}
        or "RTX 4000 Ada" not in p["gpu"]["name"]
    ):
        raise ValueError("verified_current_environment_required")
    return env


def _command(root, script, flags, report_prefix):
    reports = path(root, "diagnostics")
    pattern = report_prefix + "-*.json"
    before = set(reports.glob(pattern))
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(path(root, "scripts/" + script)),
            "--root",
            str(root),
            *flags,
        ],
        check=True,
        cwd=root,
    )
    new = set(reports.glob(pattern)) - before
    if len(new) != 1:
        raise ValueError("unique_stage_report_required")
    return str(new.pop().relative_to(root))


def _retrieve_stage(root, script, flags, prefix, directory):
    # 실패한 JSONL 묶음은 자동 삭제하지 않는다. 완성된 동일 단계만 재사용한다.
    output = path(root, directory)
    if not output.exists():
        return _command(root, script, flags, prefix)
    read_bundle(output)
    digest = file_sha256(output / "manifest.json")
    candidates = []
    for candidate in path(root, "diagnostics").glob(prefix + "-*.json"):
        r = _object(candidate)
        if (
            r.get("passed") is True
            and r.get("output") == str(output)
            and r.get("manifest_sha256") == digest
        ):
            candidates.append(str(candidate.relative_to(root)))
    if len(candidates) != 1:
        raise ValueError("complete_current_stage_report_required")
    return candidates[0]


def retrieval(root, job):
    verify_environment(root)
    if path(root, FRESH_RETRIEVAL).exists():
        return verify_retrieval(root)
    prepared = _retrieve_stage(
        root, "prepare_data.py", ["--output", PREP], "prepare", PREP
    )
    retrieved = _retrieve_stage(
        root,
        "retrieve.py",
        ["--prepared", PREP, "--embeddings", EMBEDDINGS, "--output", RETRIEVAL],
        "retrieve",
        RETRIEVAL,
    )
    audit = _command(
        root,
        "audit_retrieval.py",
        ["--prepared", PREP, "--retrieval", RETRIEVAL, "--embeddings", EMBEDDINGS],
        "retrieval-audit",
    )
    names = [
        FRESH_ENV,
        G1_COMPAT,
        PREP + "/manifest.json",
        RETRIEVAL + "/manifest.json",
        prepared,
        retrieved,
        audit,
        "scripts/prepare_data.py",
        "scripts/retrieve.py",
        "scripts/audit_retrieval.py",
        "src/rag_thesis/retrieval_audit.py",
    ]
    gate = _header(
        root,
        "G2",
        names,
        job,
        preparation_report=prepared,
        retrieval_report=retrieved,
        audit_report=audit,
    )
    _verify_retrieval_record(root, gate)
    _publish(root, FRESH_RETRIEVAL, gate)
    return gate


def _verify_retrieval_record(root, gate):
    env = verify_environment(root)
    _check_header(root, gate, "G2")
    refs = [gate["preparation_report"], gate["retrieval_report"], gate["audit_report"]]
    required = {
        FRESH_ENV,
        G1_COMPAT,
        PREP + "/manifest.json",
        RETRIEVAL + "/manifest.json",
        "scripts/prepare_data.py",
        "scripts/retrieve.py",
        "scripts/audit_retrieval.py",
        "src/rag_thesis/retrieval_audit.py",
        *refs,
    }
    if set(gate["evidence_sha256"]) != required:
        raise ValueError("incomplete_current_G2")
    prep, ret, audit = [_object_at(root, r) for r in refs]
    if not all(
        re.fullmatch(r"diagnostics/" + prefix + r"-[a-f0-9]{32}\.json", ref)
        for prefix, ref in zip(("prepare", "retrieve", "retrieval-audit"), refs)
    ):
        raise ValueError("current_G2_report_paths_changed")
    pm = _object_at(root, PREP + "/manifest.json")["metadata"]
    rm = _object_at(root, RETRIEVAL + "/manifest.json")["metadata"]
    ph, rh = (gate["evidence_sha256"][x + "/manifest.json"] for x in (PREP, RETRIEVAL))
    shards = rm["shards_sha256"]
    actual_shards = {
        str(f.relative_to(root / EMBEDDINGS))
        for f in path(root, EMBEDDINGS).rglob("*.npz")
    }
    if not actual_shards or actual_shards != set(shards):
        raise ValueError("retrieval_embedding_shard_set_changed")
    for name, digest in shards.items():
        _hash_matches(path(root, EMBEDDINGS + "/" + name), digest)
    if (
        any(row.get("passed") is not True for row in (prep, ret, audit))
        or prep["output"] != str(root / PREP)
        or ret["output"] != str(root / RETRIEVAL)
        or [prep["manifest_sha256"], ret["manifest_sha256"]] != [ph, rh]
        or audit["hostname"] != gate["hostname"]
        or audit["kind"] != "G2_independent_artifact_audit"
        or [audit["prepared_manifest_sha256"], audit["retrieval_manifest_sha256"]]
        != [ph, rh]
        or pm["g1_gate_sha256"] != file_sha256(path(root, FRESH_ENV))
        or pm["summary"]["input_rows"] != {"train": 17554, "validation": 5841}
        or rm["embedding_config"]["prepared_manifest_sha256"] != ph
        or rm["prompt_sha256"] != {k + ".txt": v for k, v in PROMPT_HASHES.items()}
        or [
            audit["summary"][key]
            for key in (
                "independent_rechecks",
                "document_count",
                "query_count",
                "eligible_count",
                "excluded_count",
            )
        ]
        != [40, 15688, 20169, 20169, 0]
        or aware_datetime(prep["started_at"]) < aware_datetime(env["checked_at"])
        or aware_datetime(audit["started_at"]) > aware_datetime(gate["checked_at"])
    ):
        raise ValueError("current_G2_inputs_or_audit_changed")
    return gate


def verify_retrieval(root):
    return _verify_retrieval_record(root, _object_at(root, FRESH_RETRIEVAL))


def _start_pilot(root, job):
    directory = path(root, PILOT_DIR)
    if not directory.exists():
        directory.mkdir(mode=0o700, parents=True)
    if not path(root, ORIGIN).exists():
        if any(directory.iterdir()):
            raise ValueError("foreign_pilot_outputs_before_origin")
        _publish(
            root,
            ORIGIN,
            dict(
                run_id=root.name,
                workspace=str(root),
                job_id=job,
                started_at=datetime.now(timezone.utc).isoformat(),
                g2_sha256=file_sha256(root / FRESH_RETRIEVAL),
            ),
        )
    origin = _object_at(root, ORIGIN)
    if (
        origin["run_id"] != root.name
        or origin["workspace"] != str(root)
        or not re.fullmatch(r"[1-9][0-9]*", origin["job_id"])
        or origin["g2_sha256"] != file_sha256(root / FRESH_RETRIEVAL)
    ):
        raise ValueError("fresh_pilot_origin_mismatch")
    return origin


def _check_pilot_events(root, rows, measurements, origin_time, config_id, plan):
    """결과별 실제 호출·실측 시간과 예비 프로세스 원시 기록을 대조한다."""
    from .execution_v24 import _check_decision

    expected = Counter()
    for (qid, strategy), row in rows.items():
        _check_decision(row, measurements[qid], tau=plan["tau"])
        for stage, budget in (("judge", 32), ("answer", 64)):
            finish = row.finish_reason[stage]
            if (
                finish in ("max_tokens", "runtime_error", "timeout")
                and finish != row.error_type
            ):
                raise ValueError("pilot_call_failure_mislabeled")
            if (
                finish == "eos"
                and not row.raw_output.strip()
                and stage == "answer"
                and row.error_type != "empty_output"
            ):
                raise ValueError("empty_pilot_call_mislabeled")
            if finish != "not_called":
                expected[
                    (
                        budget,
                        finish,
                        row.input_tokens[stage],
                        row.output_tokens[stage],
                        row.timing_ms[stage],
                    )
                ] += 1
    evidence = []
    observed = Counter()
    failures = Counter()
    ready = Counter()
    warmed = Counter()
    model_pids = set()
    bge_warmups = 0
    warmups = plan["warmup_query_ids"]
    expected_warm = [
        (qid, stage)
        for qid in warmups
        for stage in PILOT_SETTINGS["warmup_stages_each_of_five_questions"]
    ]
    for event_file in sorted(path(root, PILOT_DIR + "/events").glob("*.json")):
        name = str(event_file.relative_to(root))
        event = _object_at(root, name)
        evidence.append(name)
        if event_file.name.startswith("model-call-"):
            if (
                not origin_time
                <= aware_datetime(event["recorded_at"])
                <= datetime.now(timezone.utc)
            ):
                raise ValueError("pilot_event_outside_run")
            model_pids.add(event["pid"])
            observed[
                (
                    event["max_new_tokens"],
                    event["finish_reason"],
                    event["input_tokens"],
                    event["output_tokens"],
                    event["elapsed_ms"],
                )
            ] += 1
        elif event_file.name.startswith("warmup-"):
            completed_warm = event["calls_excluded_from_research_latency"]
            if (
                event["dtype"] != "torch.bfloat16"
                or "RTX 4000 Ada" not in event["device"]
                or type(event["pid"]) is not int
                or event["pid"] <= 0
                or not origin_time
                <= aware_datetime(event["recorded_at"])
                <= datetime.now(timezone.utc)
                or [(item["query_id"], item["stage"]) for item in completed_warm]
                != expected_warm
            ):
                raise ValueError("pilot_Qwen_warmup_changed")
            warmed[event["pid"]] += 1
        elif event_file.name.startswith("bge-warmup-"):
            if (
                event["query_ids"] != warmups
                or event["calls"] != 5
                or event["excluded_from_research_latency"] is not True
            ):
                raise ValueError("pilot_BGE_warmup_changed")
            bge_warmups += 1
        elif event_file.name.startswith("worker-") and event["event"] == "worker_ready":
            ready[event["pid"]] += 1
        elif event_file.name.startswith("worker-") and event["event"] in (
            "timeout",
            "runtime_error",
        ):
            failures[(event["event"], event["elapsed_ms"])] += 1
    if (
        not bge_warmups
        or not ready
        or (ready - warmed)
        or not model_pids <= ready.keys()
    ):
        raise ValueError("pilot_worker_warmup_missing")
    for call, n in expected.items():
        # Qwen이 직접 runtime_error를 반환한 짧은 생성에는 토큰 수가 있고
        # 부모가 기록한 worker 종료/timeout에는 토큰 수가 없다.
        if (
            call[1] in ("timeout", "runtime_error")
            and call[2] is None
            and call[3] is None
        ):
            # worker 실패는 생성 토큰 없이 독립 측정된 경과시간으로 남는다.
            key = call[1], call[-1]
            if failures[key] < n:
                raise ValueError("missing_failed_pilot_call")
            failures[key] -= n
        elif observed[call] < n:
            raise ValueError("missing_measured_pilot_call")
    started = {}
    completed = set()
    for attempt in sorted(path(root, PILOT_DIR + "/attempts").glob("*-started.json")):
        name = str(attempt.relative_to(root))
        row = _object_at(root, name)
        key = row["query_id"], row["strategy"]
        if (
            key not in rows
            or row["run_config_id"] != config_id
            or not origin_time
            <= aware_datetime(row["started_at"])
            <= datetime.now(timezone.utc)
        ):
            raise ValueError("foreign_pilot_attempt")
        started[attempt.name[: -len("-started.json")]] = (key, row["started_at"])
        evidence.append(name)
    for attempt in sorted(path(root, PILOT_DIR + "/attempts").glob("*-completed.json")):
        name = str(attempt.relative_to(root))
        row = _object_at(root, name)
        ident = attempt.name[: -len("-completed.json")]
        key = row["query_id"], row["strategy"]
        if (
            ident not in started
            or started[ident][0] != key
            or row["run_config_id"] != config_id
            or key in completed
            or row["status"] != rows[key].status
            or not aware_datetime(started[ident][1])
            <= aware_datetime(row["completed_at"])
            <= datetime.now(timezone.utc)
        ):
            raise ValueError("invalid_pilot_attempt_completion")
        completed.add(key)
        evidence.append(name)
    # 종결 행 fsync 직후 중단된 경우, 재개한 실행은 그 행을 재호출하지 않는다.
    if {key for key, stamp in started.values()} != set(rows):
        raise ValueError("missing_started_pilot_keys")
    return evidence


def _pilot_basis(root, report_name):
    g2 = verify_retrieval(root)
    origin = _object_at(root, ORIGIN)
    report = _object_at(root, report_name)
    if not re.fullmatch(r"diagnostics/pilot-[a-f0-9]{32}\.json", report_name):
        raise ValueError("fresh_pilot_report_path_required")
    job = report["hostname"].rsplit("-", 1)[-1]
    if (
        not re.fullmatch(r"gpu\d+-pod-[1-9][0-9]*", report["hostname"])
        or report.get("passed") is not True
        or report.get("phase") != "pilot"
        or report["run_dir"] != str(root / PILOT_DIR)
        or origin["run_id"] != root.name
        or origin["workspace"] != str(root)
        or not re.fullmatch(r"[1-9][0-9]*", origin["job_id"])
        or origin["g2_sha256"] != file_sha256(root / FRESH_RETRIEVAL)
        or not aware_datetime(g2["checked_at"])
        <= aware_datetime(origin["started_at"])
        <= aware_datetime(report["started_at"])
        <= datetime.now(timezone.utc)
    ):
        raise ValueError("fresh_pilot_job_or_origin_mismatch")
    prepared, _ = read_bundle(path(root, PREP))
    retrieved, _ = read_bundle(path(root, RETRIEVAL))
    plan = plan_pilot(
        prepared["queries"], prepared["labels"], retrieved["eligible_ids"]
    )
    ids_hash = sha256(
        (json.dumps(plan["query_ids"], separators=(",", ":")) + "\n").encode()
    ).hexdigest()
    if ids_hash != PILOT_IDS_SHA:
        raise ValueError("fixed_train_40_changed")
    manifest = _object_at(root, PILOT_DIR + "/manifest.json")
    planning = _object_at(root, PILOT_DIR + "/planning.json")
    config = manifest["config"]
    fixed = {k: v for k, v in config.items() if k != "retrieval_timing_sha256"}
    expected_id = sha256(
        json.dumps(
            dict(plan=plan, config=config),
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    hashes = {
        PREP + "/manifest.json": config["prepared_manifest_sha256"],
        RETRIEVAL + "/manifest.json": config["retrieval_manifest_sha256"],
        FRESH_RETRIEVAL: config["G2_gate_sha256"],
        "configs/assets.json": config["assets_sha256"],
        "requirements.lock.txt": config["environment_sha256"],
    }
    if (
        manifest["plan"] != plan
        or planning != {"plan": plan, "config": fixed}
        or any(config.get(k) != v for k, v in PILOT_SETTINGS.items())
        or config["prompt_sha256"] != {k + ".txt": v for k, v in PROMPT_HASHES.items()}
        or manifest["run_config_id"] != expected_id
        or report["run_config_id"] != expected_id
    ):
        raise ValueError("current_pilot_config_mismatch")
    expected_code = {
        str(p.relative_to(root)) for p in (root / "src/rag_thesis").glob("*.py")
    }
    expected_code.add("scripts/run_pilot.py")
    if set(config["code_sha256"]) != expected_code or set(
        config["retrieval_timing_sha256"]
    ) != set(plan["query_ids"]):
        raise ValueError("incomplete_pilot_code_or_timings")
    hashes.update(config["code_sha256"])
    hits = {r["query_id"]: r for r in retrieved["retrievals"]}
    measurements = {}
    for q, digest in config["retrieval_timing_sha256"].items():
        name = f"{PILOT_DIR}/retrieval_measured/{q}.json"
        hashes[name] = digest
        row = _object_at(root, name)
        measurements[q] = row
        if (
            len(row["scores"]) != 3
            or len(row["remeasured_scores"]) != 3
            or not all(
                math.isclose(s, r, rel_tol=0, abs_tol=2e-6)
                for s, r in zip(row["scores"], row["remeasured_scores"])
            )
            or row["query_id"] != q
            or row["scores"] != hits[q]["scores"]
            or row["document_ids"] != hits[q]["document_ids"]
        ):
            raise ValueError("fresh_retrieval_identity_mismatch")
    for name, digest in hashes.items():
        _hash_matches(path(root, name), digest)
    rows = load_completed(path(root, PILOT_DIR + "/predictions.jsonl"), expected_id)
    expected = [(t["query_id"], t["strategy"]) for t in plan["tasks"]]
    if len(rows) != 160 or set(rows) != set(expected):
        raise ValueError("160_unique_current_pilot_keys_required")
    event_names = _check_pilot_events(
        root,
        rows,
        measurements,
        aware_datetime(origin["started_at"]),
        expected_id,
        plan,
    )
    costs = pilot_cost_report([rows[key] for key in expected])
    if (
        report["costs"] != costs
        or report["completed_predictions"] != 160
        or not costs["runtime_diagnostics_passed"]
    ):
        raise ValueError("fresh_pilot_error_limit_or_report_mismatch")
    names = [
        *hashes,
        *event_names,
        FRESH_ENV,
        ORIGIN,
        report_name,
        PILOT_DIR + "/predictions.jsonl",
        PILOT_DIR + "/manifest.json",
        PILOT_DIR + "/planning.json",
    ]
    return dict(
        run_id=root.name,
        workspace=str(root),
        job_id=job,
        hostname=report["hostname"],
        status="passed",
        gate_id="G3-fresh-v24",
        phase="pilot",
        pilot_dir=PILOT_DIR,
        pilot_report=report_name,
        pilot_config_id=expected_id,
        terminal_count=160,
        error_rate=costs["error_rate"],
        timeouts=costs["error_types"].get("timeout", 0),
        prepared_manifest_sha256=hashes[PREP + "/manifest.json"],
        retrieval_manifest_sha256=hashes[RETRIEVAL + "/manifest.json"],
        evidence_sha256=_hashes(root, names),
    )


def pilot(root, job):
    verify_retrieval(root)
    if path(root, FRESH_PILOT).exists():
        return verify_fresh_pilot(root)
    _start_pilot(root, job)
    report = _command(
        root,
        "run_pilot.py",
        [
            "--run-dir",
            PILOT_DIR,
            "--retrieval",
            RETRIEVAL,
            "--g2-gate",
            FRESH_RETRIEVAL,
        ],
        "pilot",
    )
    result = _pilot_basis(root, report)
    if result["job_id"] != job:
        raise ValueError("pilot_school_job_mismatch")
    _publish(root, FRESH_PILOT, result)
    return result


def verify_fresh_pilot(root):
    root = Path(root).resolve(strict=True)
    saved = _object_at(root, FRESH_PILOT)
    current = _pilot_basis(root, saved["pilot_report"])
    if current != saved:
        raise ValueError("fresh_pilot_evidence_changed")
    return current
