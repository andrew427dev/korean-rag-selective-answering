"""Join the frozen Colab stream to its signed inputs and publish one immutable report."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from .artifacts import file_sha256, write_json_new
from .colab_analysis import assemble_colab_analysis
from .contracts import Prediction, Query
from .evaluation_contracts import EvaluationRow, OriginalLabel
from .report_v24 import save_csv, scatter_svg, primary_interval_svg
from .review_store_v24 import event_digest


def frozen_ledger_tip(private):
    """Read-only preflight before even the review-source loader can open a cipher."""
    ledger = private / "ledger.sqlite3"
    if not all((private / name).is_file() for name in ("G5b-v24.json", "G5c-v24.json")):
        raise ValueError("both_frozen_human_stages_required")
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        if db.execute("SELECT 1 FROM exposure LIMIT 1").fetchone():
            raise ValueError("recorded_exposure")
        head, = db.execute("SELECT g5a FROM binding WHERE singleton=1").fetchone()
        phases = []
        for uid, at, action, raw, g6, digest in db.execute(
            "SELECT uid,at,action,payload,g6,digest FROM events ORDER BY seq"
        ):
            payload = json.loads(raw)
            if digest != event_digest(head, uid, at, action, payload, g6):
                raise ValueError("review_event_chain_mismatch")
            head = digest
            if action == "freeze":
                if payload.get("human_attestation") is not True or payload.get("exposed") is not False:
                    raise ValueError("invalid_freeze_attestation")
                phases.append(payload["phase"])
            elif phases == ["context", "answer"]:
                raise ValueError("review_changed_after_freeze")
        if phases != ["context", "answer"]:
            raise ValueError("both_frozen_human_stages_required")
        return head


def load_evaluation_rows(paths, verify_group, tasks, config, terminal_head, queries, labels):
    expected = [(t["query_id"], t["strategy"]) for t in tasks]
    grid = {(q, s) for q in queries for s in "ABCD"}
    if len(paths) != 240 or len(queries) != 1200 or set(labels) != set(queries):
        raise ValueError("incomplete_inputs")
    if len(expected) != 4800 or set(expected) != grid:
        raise ValueError("invalid_task_grid")
    head = "0" * 64
    predictions = {q: {} for q in queries}
    for index, path in enumerate(paths, 1):
        end = index * 20
        if path.name != f"group-{end:04d}.bin":
            raise ValueError("noncontiguous_group")
        raw = path.read_bytes()
        rows = verify_group(raw, end, head)
        if len(rows) != 20:
            raise ValueError("wrong_group_size")
        for key, record in zip(expected[end-20:end], rows, strict=True):
            q, s = key
            prediction = Prediction(**record)
            if (prediction.query_id, prediction.strategy, prediction.run_config_id) != (q, s, config):
                raise ValueError("signed_task_identity_changed")
            predictions[q][s] = prediction
        head = hashlib.sha256(raw).hexdigest()
    if head != terminal_head:
        raise ValueError("terminal_chain_head_mismatch")
    return [
        EvaluationRow(Query(**queries[q]), OriginalLabel(labels[q]["split"], labels[q]["is_impossible"],
                      tuple(labels[q]["references"])), predictions[q], None) for q in sorted(queries)
    ]


def write_outputs(work, result, kind):
    automatic, human = result["automatic"], result["human"]
    for name, data in result.items():
        write_json_new(work / (name + ".json"), data)
    prefix = "SYNTHETIC — " if kind == "synthetic" else ""
    def table(name, header, rows):
        save_csv(work / (name + ".csv"), ["data_kind", *header], ((kind, *row) for row in rows))

    reports = automatic["point_reports"]
    table("automatic", ("strategy","metric","value","numerator","denominator","warnings"),
          ((s,k,m["value"],m["numerator"],m["denominator"],"|".join(m["warnings"]))
           for s in "ABCD" for k,m in reports[s]["metrics"].items()))
    table("human-rates", ("strategy","metric","value","numerator","denominator"),
          ((s,k,m["value"],m["numerator"],m["denominator"]) for s in "CD"
           for k,m in human["strategy_metrics"][s].items()))
    for name, intervals in [("automatic-contrasts", automatic["metrics"]),
                            ("human-contrasts", human["paired_D_minus_C"])]:
        table(name, ("D_minus_C","point","lower_95","upper_95","valid","draws","warnings"),
              ((k,m["point"],m["lower"],m["upper"],m["valid_repetitions"],m["total_repetitions"],
                "|".join(m["warnings"])) for k,m in intervals.items()))
    table("human-context", ("original_impossible","context","count"),
          ((k,c,human["original_context_cross"][k].get(c,0)) for k in ("False","True") for c in "SIU"))
    points = [(s,reports[s]["metrics"]["coverage"]["value"],
               reports[s]["metrics"]["original.char_f1"]["value"]) for s in "ABCD"]
    table("operating-points", ("strategy","coverage","original_char_f1"), points)
    scatter_svg(work / "operating-points.svg", points, "Coverage", "Character F1")
    primary_interval_svg(work / "primary-difference.svg", automatic["metrics"]["original.char_f1"])
    risk = [(s,human["strategy_metrics"][s]["coverage"]["value"],
             human["strategy_metrics"][s]["H_per_question"]["value"]) for s in "CD"]
    scatter_svg(work / "human-risk.svg", risk, "Coverage", "H per question")
    if prefix:
        for path in work.glob("*.svg"):
            svg = path.read_text(encoding="utf-8")
            # Label the visible title as well as the accessible name.
            svg = svg.replace("<title>", "<title>" + prefix, 1)
            import re
            svg = re.sub(r"(<text\b[^>]*>)", r"\g<1>SYNTHETIC · ", svg, count=1)
            path.write_text(svg, encoding="utf-8")


def publish_analysis(review, parent, load_rows, basis, destination, *, kind, repetitions=2000,
                     check_unchanged=None):
    if kind not in ("synthetic","observed") or (kind == "observed" and repetitions != 2000):
        raise ValueError("invalid_run_mode")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    result = assemble_colab_analysis(review, parent, load_rows, basis, repetitions=repetitions)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".colab-analysis-") as tmp:
        work = Path(tmp) / "report"
        work.mkdir(mode=0o700)
        write_outputs(work, result, kind)
        hashes = {p.name:file_sha256(p) for p in sorted(work.iterdir())}
        manifest = {"data_kind":kind,"counts":result["counts"],"basis":basis,"repetitions":repetitions,
                    "automatic_seed":result["automatic"]["seed"],"human_seed":result["human"]["seed"],
                    "files_sha256":hashes}
        write_json_new(work / "manifest.json", manifest)
        if any(file_sha256(work / n) != h for n,h in hashes.items()):
            raise ValueError("written_artifact_mismatch")
        if check_unchanged:
            check_unchanged()
        # Renaming between directories on one filesystem publishes a complete nonempty report.
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(work, destination)
    return manifest
