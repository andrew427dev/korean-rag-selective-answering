"""Post-review Colab analysis assembly. No decryption, ledger mutation or GPU calls.

The caller must replay and verify the signed method, terminal receipt, input
manifest and private ledger before passing Review/parent/provenance here.
This module enforces state/linkage checks before invoking the result loader.
"""
from collections import Counter
from .review_v24 import Review, answer_material, fingerprint
from .evaluation_contracts import EvaluationRow, finite_number
from .colab_statistics import post_retrieval_statistics
from .report_v24 import human_summary, repeat_summary, select_cases


def require_finished_review(review, provenance):
    if not isinstance(review, Review) or set(review.frozen) != {"context", "answer"}:
        raise ValueError("both_frozen_human_stages_required")
    if review.open_batch is not None:
        raise ValueError("open_review_batch")
    finite_number(review.minutes, "active_minutes", 0)
    if review.minutes >= 720:
        raise ValueError("human_time_cap_requires_reconsult")
    for phase in ("context", "context_repeat", "answer", "answer_repeat"):
        if not review.complete(phase):
            raise ValueError("incomplete_review")
    for phase in ("context", "answer"):
        final = review.frozen[phase]
        if final["g5a_sha256"] != review.g5a_sha:
            raise ValueError("method_link_changed")
        expected = {
            k: review.resolved.get((phase, k), review.received[phase, k])
            for k, _ in review.decks[phase]
        }
        if final["rows"] != expected:
            raise ValueError("frozen_review_rows_changed")
        if provenance.get("G5b_digest" if phase == "context" else "G5c_digest") != fingerprint(final):
            raise ValueError("frozen_digest_changed")
    answer = review.frozen["answer"]
    if answer["g5b_digest"] != fingerprint(review.frozen["context"]):
        raise ValueError("answer_context_link_changed")
    if answer.get("g6_sha256") != review.g6_sha:
        raise ValueError("terminal_link_changed")
    if provenance.get("g5a_sha256") != review.g5a_sha or provenance.get("g6_sha256") != review.g6_sha:
        raise ValueError("provenance_changed")
    for key in ("ledger_digest", "run_config_id"):
        if not isinstance(provenance.get(key), str) or not provenance[key].strip():
            raise ValueError("provenance_required")
    amendment = getattr(review, "interval_amendment", None)
    for phase in ("context", "answer"):
        if amendment and (
            review.frozen[phase].get("repeat_minimum_hours") != 24
            or review.frozen[phase].get("interval_amendment_sha256") != fingerprint(amendment)
        ):
            raise ValueError("interval_amendment_link_changed")


def assemble_colab_analysis(review, parent, load_rows, provenance, *, repetitions=2000):
    require_finished_review(review, provenance)  # Must precede any result read.
    rows = list(load_rows())
    if len(rows) != 1200 or any(not isinstance(r, EvaluationRow) for r in rows):
        raise ValueError("evaluation_1200_required")
    evaluated = {r.query.query_id: r for r in rows}
    if len(evaluated) != 1200 or set(evaluated) != set(parent["query_ids"]):
        raise ValueError("evaluation_identity_changed")
    if Counter(r.original.is_impossible for r in rows) != {False: 600, True: 600}:
        raise ValueError("original_balance_changed")
    for q, r in evaluated.items():
        if (r.original.split != "validation" or r.annotation is not None
                or r.original.is_impossible != parent["original_types"][q]
                or r.query.source_doc_id != parent["source_mapping"][q]):
            raise ValueError("original_label_or_cluster_changed")
        if set(r.predictions) != set("ABCD"):
            raise ValueError("paired_four_strategy_rows_required")
        if any(p.run_config_id != provenance["run_config_id"] for p in r.predictions.values()):
            raise ValueError("mixed_run_config")
    audit_ids = review.plan["audit_query_ids"]
    if len(audit_ids) != 60 or len(set(audit_ids)) != 60 or not set(audit_ids) <= set(evaluated):
        raise ValueError("human_60_membership_changed")
    cd_input = [
        dict(query_id=q, strategy=s, status=evaluated[q].predictions[s].status,
             answer_text=evaluated[q].predictions[s].answer_text)
        for q in audit_ids for s in "CD"
    ]
    _, cd = answer_material(review.plan, review.contexts, cd_input)
    if cd != review.cd:
        raise ValueError("reviewed_answers_differ_from_results")
    human = []
    for q in audit_ids:
        row = dict(qid=q, source=parent["source_mapping"][q],
                   kind=parent["original_types"][q],
                   context=review.frozen["context"]["rows"][q]["label"])
        if row["context"] not in ("S", "I", "U"):
            raise ValueError("invalid_context_label")
        for s in "CD":
            status, aid = cd[q, s]
            label = review.frozen["answer"]["rows"][aid]["label"] if aid is not None else None
            if (status == "answer" and label not in ("G", "H", "U")) or (status != "answer" and label is not None):
                raise ValueError("invalid_answer_label")
            row[s] = (status, label)
        human.append(row)
    automatic = post_retrieval_statistics(rows, repetitions=repetitions)
    audited = human_summary(human, repetitions=repetitions)
    audited.update(
        unique_answers=len(review.frozen["answer"]["rows"]),
        repeat={p: repeat_summary(review, p) for p in ("context", "answer")},
        selected_case_query_ids=select_cases(human, evaluated),
        automatic_answer_judge="excluded",
        automatic_context_judge="not_run_by_this_adapter",
    )
    return {
        "automatic": automatic, "human": audited, "basis": dict(provenance),
        "counts": {"questions": 1200, "predictions": 4800, "audited_questions": 60},
        "scope": "post_review_analysis; not author approval or manuscript submission",
    }
