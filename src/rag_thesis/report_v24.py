"""v2.4 최종 사람 60과 원래 QA 1,200을 별도 분모로 분석한다."""

from collections import Counter
from pathlib import Path
import csv
import os
import tempfile

import numpy as np

from .artifacts import file_sha256, read_bundle, write_json_new
from .audit_v24 import PROTOCOL, SEEDS
from .contracts import Query
from .evaluation_contracts import EvaluationRow, OriginalLabel
from .evaluation_statistics import cluster_draw, paired_bootstrap, summarize_interval
from .experiment_runtime import require_school_job
from .journal import load_completed
from .protocol_v23 import contained_path
from .review_store_v24 import parse, reviewed_state
from .review_v24 import fingerprint


def divide(n, d):
    return n / d if d else None


def derived_rates(rows, strategy, weights):
    def total(test):
        return sum(w for w, row in zip(weights, rows) if test(row))

    def status(row):
        return row[strategy][0]

    def label(row):
        return row[strategy][1]

    all_mass = sum(weights)
    answered = total(lambda r: status(r) == "answer")
    h = total(lambda r: label(r) == "H")
    unknown = total(lambda r: label(r) == "U")
    insufficient = total(lambda r: r["context"] == "I")
    sufficient = total(lambda r: r["context"] == "S")
    values = {
        "H_per_question": (h, all_mass),
        "upper_H_per_question": (h + unknown, all_mass),
        "H_per_answer": (h, answered),
        "upper_H_per_answer": (h + unknown, answered),
        "H_per_confirmed_answer": (h, answered - unknown),
        "coverage": (answered, all_mass),
        "error_rate": (total(lambda r: status(r) == "error"), all_mass),
        "answer_given_I": (
            total(lambda r: r["context"] == "I" and status(r) == "answer"),
            insufficient,
        ),
        "abstain_given_S": (
            total(lambda r: r["context"] == "S" and status(r) == "abstain"),
            sufficient,
        ),
    }
    return {
        k: {"numerator": n, "denominator": d, "value": divide(n, d)}
        for k, (n, d) in values.items()
    }


def risk_contrasts(c, d):
    out = {}

    def diff(high, low):
        return None if high is None or low is None else high - low

    for k in c:
        out[k] = diff(d[k]["value"], c[k]["value"])
    for k in ("H_per_question", "H_per_answer"):
        out[k + "_conservative_low"] = diff(d[k]["value"], c["upper_" + k]["value"])
        out[k + "_conservative_high"] = diff(d["upper_" + k]["value"], c[k]["value"])
    return out


def human_summary(rows, *, repetitions=2000):
    if (
        len(rows) != 60
        or len({r["qid"] for r in rows}) != 60
        or Counter(r["kind"] for r in rows) != {False: 30, True: 30}
    ):
        raise ValueError("balanced_human_60_required")
    rows = sorted(rows, key=lambda r: r["qid"])
    by_strategy = {s: derived_rates(rows, s, [1] * 60) for s in "CD"}
    point = risk_contrasts(by_strategy["C"], by_strategy["D"])
    samples = {k: [] for k in point}
    invalid = {k: Counter() for k in point}
    sources = [r["source"] for r in rows]
    rng = np.random.Generator(np.random.PCG64(SEEDS["human_statistics"]))
    for _ in range(repetitions):
        draw = cluster_draw(sources, rng)
        raw = [draw[s] for s in sources]
        mass = {
            v: sum(w for w, r in zip(raw, rows) if r["kind"] == v)
            for v in (True, False)
        }
        if not all(mass.values()):
            for k in point:
                invalid[k]["missing_original_type"] += 1
            continue
        weights = [0.5 * w / mass[r["kind"]] for r, w in zip(rows, raw)]
        values = risk_contrasts(
            derived_rates(rows, "C", weights), derived_rates(rows, "D", weights)
        )
        for k, v in values.items():
            if v is None:
                invalid[k]["zero_denominator"] += 1
            else:
                samples[k].append(v)
    intervals = {
        k: summarize_interval(samples[k], v, repetitions, invalid[k])
        for k, v in point.items()
    }
    warnings = []
    contexts = Counter(r["context"] for r in rows)
    if contexts["U"] > 12:
        warnings.append("context_U_over_20_percent")
    for k in ("S", "I"):
        if contexts[k] < 10:
            warnings.append("few_context_" + k)
    counts = {}
    for s in "CD":
        counts[s] = {
            "status": dict(Counter(r[s][0] for r in rows)),
            "answer_labels": dict(
                Counter(r[s][1] for r in rows if r[s][0] == "answer")
            ),
            "unique_query_count": 60,
            "cluster_count": len(set(sources)),
        }
        labels = counts[s]["answer_labels"]
        if sum(labels.values()) < 20:
            warnings.append("few_answers_" + s)
        for category in "GH":
            if labels.get(category, 0) < 10:
                warnings.append("few_" + category + "_" + s)
    cross = {
        str(k): dict(Counter(r["context"] for r in rows if r["kind"] == k))
        for k in (False, True)
    }
    return {
        "context_counts": dict(contexts),
        "original_context_cross": cross,
        "counts": counts,
        "strategy_metrics": by_strategy,
        "paired_D_minus_C": intervals,
        "seed": SEEDS["human_statistics"],
        "repetitions": repetitions,
        "resampling_unit": "source_doc_id",
        "warnings": warnings,
        "strong_reduction_decision": "not_evaluable_without_automatic_answer_judge",
    }


def repeat_summary(review, phase):
    matrix = review.frozen[phase]["first_repeat_counts"]
    count = sum(sum(v.values()) for v in matrix.values())
    agree = sum(v.get(k, 0) for k, v in matrix.items())
    questions = {}
    answer_questions = {
        aid: qid for (qid, _), (_, aid) in review.cd.items() if aid is not None
    }
    for key, _ in review.decks[phase + "_repeat"]:
        qid = key if phase == "context" else answer_questions[key]
        matched = (
            review.received[phase, key]["label"]
            == review.received[phase + "_repeat", key]["label"]
        )
        questions[qid] = questions.get(qid, True) and matched
    question_agree = sum(questions.values())
    question_count = len(questions)
    return {
        "counts": matrix,
        "count": count,
        "agree": agree,
        "agreement_rate": divide(agree, count),
        "questions": question_count,
        "questions_all_labels_agree": question_agree,
        "question_agreement_rate": divide(question_agree, question_count),
        "warning": question_count < 6
        or not count
        or 6 * agree < 5 * count
        or 6 * question_agree < 5 * question_count,
    }


def select_cases(rows, auto_rows):
    primary, secondary = [], []
    for r in sorted(rows, key=lambda r: r["qid"]):
        q = r["qid"]
        statuses = [r[s][0] for s in "CD"]
        if (
            statuses[0] != statuses[1]
            or "error" in statuses
            or (r["context"] == "I" and "answer" in statuses)
            or (r["context"] == "S" and "abstain" in statuses)
        ):
            primary.append(q)
        elif auto_rows[q].predictions["A"].status != auto_rows[q].predictions[
            "B"
        ].status or any(auto_rows[q].predictions[s].status == "error" for s in "AB"):
            secondary.append(q)
    rng = np.random.Generator(np.random.PCG64(SEEDS["cases"]))
    chosen = []
    for available in (primary, secondary):
        chosen.extend(
            rng.choice(
                available, size=min(4 - len(chosen), len(available)), replace=False
            ).tolist()
        )
    return chosen


def report_data(root, g5a, g6):
    from .execution_v24 import load_g6

    review, gate, ledger_digest = reviewed_state(root, g5a, g6)
    if set(review.frozen) != {"context", "answer"} or review.open_batch:
        raise ValueError("both_frozen_human_stages_required")
    if review.minutes >= 720:
        raise ValueError("human_time_cap_requires_reconsult")
    completed = load_g6(root, g6)
    parent = parse(contained_path(root, gate["parent_plan_path"]).read_bytes())
    data_root = Path(gate["sealed_origin"]) if gate.get("execution_mode") == "sealed_ssd_v24" else root
    data, _ = read_bundle(contained_path(data_root, Path("data/prepared/v1")))
    originals = {r["query_id"]: r for r in data["labels"]}
    queries = {r["query_id"]: r for r in data["queries"]}
    predictions = load_completed(
        contained_path(root, completed["predictions_path"]), completed["run_config_id"]
    )
    keys = {(q, s) for q in parent["query_ids"] for s in "ABCD"}
    if set(predictions) != keys or len(keys) != 4800:
        raise ValueError("complete_sealed_4800_required")
    evaluated = {}
    for q in sorted(parent["query_ids"]):
        raw = originals[q]
        label = OriginalLabel(
            raw["split"], raw["is_impossible"], tuple(raw["references"])
        )
        query = Query(**queries[q])
        if (
            label.split != "validation"
            or label.is_impossible != parent["original_types"][q]
            or query.source_doc_id != parent["source_mapping"][q]
        ):
            raise ValueError("original_label_or_cluster_changed")
        evaluated[q] = EvaluationRow(
            query, label, {s: predictions[q, s] for s in "ABCD"}, None
        )
    if sum(r.original.is_impossible for r in evaluated.values()) != 600:
        raise ValueError("final_type_balance_changed")
    human = []
    for q in review.plan["audit_query_ids"]:
        r = {
            "qid": q,
            "source": parent["source_mapping"][q],
            "kind": parent["original_types"][q],
            "context": review.frozen["context"]["rows"][q]["label"],
        }
        for s in "CD":
            status, aid = review.cd[q, s]
            lbl = (
                review.frozen["answer"]["rows"][aid]["label"]
                if aid is not None
                else None
            )
            r[s] = (status, lbl)
        human.append(r)
    return (
        evaluated,
        human,
        review,
        {
            "g5a_sha256": review.g5a_sha,
            "g6_sha256": review.g6_sha,
            "G5b_digest": fingerprint(review.frozen["context"]),
            "G5c_digest": fingerprint(review.frozen["answer"]),
            "ledger_digest": ledger_digest,
            "run_config_id": completed["run_config_id"],
        },
    )


def save_csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def scatter_svg(path, points, xlabel, ylabel):
    """실제 관측된 운영점만 그려서 연속적인 보류 곡선을 암시하지 않는다."""
    title = f"{xlabel} vs {ylabel}"
    marks = []
    for i, (name, x, y) in enumerate(points):
        if x is None or y is None:
            continue
        px, py = 64 + 360 * x, 244 - 190 * y
        dy = (-10, 17, -10, 17)[i]
        dx = (-13, -13, 6, 6)[i]
        marks.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.5"/><text x="{px + dx:.2f}" y="{py + dy:.2f}">{name}</text>'
        )
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 485 300"><title>{title}</title>'
        f'<rect width="485" height="300" fill="white"/><g font-family="sans-serif" fill="#173e51">'
        f'<text x="24" y="25">{title} (0–1)</text><path d="M64 54V244H424" fill="none" stroke="#677"/>'
        f'<text x="42" y="57">1</text><text x="48" y="249">0</text><text x="420" y="264">1</text>'
        f'<text x="220" y="284">{xlabel}</text>{"".join(marks)}</g></svg>',
        encoding="utf-8",
    )


def primary_interval_svg(path, interval):
    def x(value):
        return 248 + 190 * value

    marks = ""
    if interval["lower"] is not None and interval["upper"] is not None:
        marks = f'<line x1="{x(interval["lower"]):.2f}" x2="{x(interval["upper"]):.2f}" y1="68" y2="68" stroke="#39616c" stroke-width="3"/>'
    if interval["point"] is not None:
        marks += (
            f'<circle cx="{x(interval["point"]):.2f}" cy="68" r="5" fill="#173e51"/>'
        )
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 115"><title>Paired D minus C character F1</title>'
        '<rect width="500" height="115" fill="white"/><text x="22" y="26">D minus C character F1 with 95% cluster interval</text>'
        '<path d="M58 85H438M248 47V85" stroke="#789" fill="none"/><text x="50" y="105">-1</text>'
        f'<text x="245" y="105">0</text><text x="435" y="105">1</text>{marks}</svg>',
        encoding="utf-8",
    )


def auxiliary_context(root, basis, human):
    from .context_judge_v24 import PACKAGE_PATH, compare_context, load_context_package

    path = contained_path(root, Path(PACKAGE_PATH))
    if not path.exists():
        partial = (path.parent / "manifest.json").exists() or (
            path.parent / "terminals"
        ).exists()
        return {"status": "partial_without_verified_package" if partial else "not_run"}
    package = load_context_package(root)
    if any(package[k] != basis[k] for k in ("g5a_sha256", "g6_sha256")):
        raise ValueError("auxiliary_package_linked_to_another_experiment")
    human_labels = {r["qid"]: r["context"] for r in human}
    return {
        "status": "verified_auxiliary_only",
        "full_1200_counts": package["counts"],
        "model_cost_separate_from_response_latency": package["model_cost"],
        "package_sha256": package["package_sha256"],
        "against_frozen_human_60": compare_context(package, human_labels),
    }


def write_report(root, g5a, g6, destination):
    g5a = contained_path(Path(root), Path(g5a))
    g6 = contained_path(Path(root), Path(g6))
    destination = contained_path(Path(root), Path(destination))
    root = Path(root).resolve(strict=True)
    require_school_job(root)
    if destination.exists():
        raise FileExistsError(destination)
    evaluated, human, review, basis = report_data(root, g5a, g6)
    automatic = paired_bootstrap(list(evaluated.values()))
    # The gate binds the inputs and seed; keep compact intervals, not duplicated per-draw ID maps.
    automatic.pop("resamples")
    for report in automatic["point_reports"].values():
        report["metrics"] = {
            k: v for k, v in report["metrics"].items() if not k.startswith("evidence.")
        }
    for obj in [automatic["metrics"], *automatic["strategies"].values()]:
        for k in list(obj):
            if k.startswith("evidence."):
                del obj[k]
    audited = human_summary(human)
    auxiliary = auxiliary_context(root, basis, human)
    repeat = {phase: repeat_summary(review, phase) for phase in ("context", "answer")}
    cases = select_cases(human, evaluated)
    audited.update(
        unique_answers=len(review.frozen["answer"]["rows"]),
        repeat=repeat,
        selected_case_query_ids=cases,
        automatic_answer_judge="excluded",
        automatic_context_judge=auxiliary["status"],
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".report-", dir=destination.parent) as tmp:
        work = Path(tmp)
        write_json_new(work / "automatic.json", automatic)
        write_json_new(work / "human.json", audited)
        write_json_new(work / "auxiliary-context.json", auxiliary)
        point = automatic["point_reports"]
        save_csv(
            work / "automatic.csv",
            ["strategy", "metric", "value", "numerator", "denominator", "warnings"],
            (
                (
                    s,
                    k,
                    m["value"],
                    m["numerator"],
                    m["denominator"],
                    "|".join(m["warnings"]),
                )
                for s in "ABCD"
                for k, m in point[s]["metrics"].items()
            ),
        )
        save_csv(
            work / "human-rates.csv",
            ["strategy", "metric", "value", "numerator", "denominator"],
            (
                (s, k, m["value"], m["numerator"], m["denominator"])
                for s in "CD"
                for k, m in audited["strategy_metrics"][s].items()
            ),
        )
        save_csv(
            work / "human-context.csv",
            ["original_impossible", "context_label", "count"],
            (
                (k, category, audited["original_context_cross"][k].get(category, 0))
                for k in ("False", "True")
                for category in "SIU"
            ),
        )
        auto_points = [
            (
                s,
                point[s]["metrics"]["coverage"]["value"],
                point[s]["metrics"]["answered.em"]["value"],
            )
            for s in "ABCD"
        ]
        human_points = [
            (
                s,
                audited["strategy_metrics"][s]["coverage"]["value"],
                audited["strategy_metrics"][s]["H_per_question"]["value"],
            )
            for s in "CD"
        ]
        save_csv(
            work / "automatic-operating-points.csv",
            ["strategy", "coverage_1200", "answered_EM"],
            auto_points,
        )
        save_csv(
            work / "human-operating-points.csv",
            ["strategy", "coverage_60", "observed_H_per_question_60"],
            human_points,
        )
        save_csv(
            work / "human-contrasts.csv",
            ["D_minus_C", "point", "lower", "upper", "valid", "warnings"],
            (
                (
                    k,
                    v["point"],
                    v["lower"],
                    v["upper"],
                    v["valid_repetitions"],
                    "|".join(v["warnings"]),
                )
                for k, v in audited["paired_D_minus_C"].items()
            ),
        )
        scatter_svg(
            work / "automatic-operating-points.svg",
            auto_points,
            "Coverage",
            "EM among answers",
        )
        scatter_svg(
            work / "human-coverage-risk.svg",
            human_points,
            "Coverage",
            "Observed H per question",
        )
        primary_interval_svg(
            work / "primary-difference.svg", automatic["metrics"]["original.char_f1"]
        )
        summary = {
            "gate_id": "G7-results",
            "protocol_id": PROTOCOL,
            "status": "analysis_artifacts_verified",
            "scope": "analysis_only; author confirmation and manuscript submission outstanding",
            "basis": basis,
            "questions": 1200,
            "audited": 60,
            "predictions": 4800,
            "source_clusters": len({v.query.source_doc_id for v in evaluated.values()}),
            "primary": automatic["metrics"]["original.char_f1"],
            "files_sha256": {p.name: file_sha256(p) for p in sorted(work.iterdir())},
        }
        write_json_new(work / "manifest.json", summary)
        # The destination must stay new; a completed nonempty directory cannot be replaced.
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(work, destination)
    return summary
