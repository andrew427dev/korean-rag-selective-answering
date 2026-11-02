"""눈가림 검수의 순서·시각·예산을 재생 가능한 사건 단위로 검증한다."""

from copy import deepcopy
from datetime import timedelta
from hashlib import sha256
import json

import numpy as np

from .audit_v24 import (
    GUIDE,
    PROTOCOL,
    SEEDS,
    answer_key,
    budget,
    presentation,
    repeat_ready,
    timestamp,
    validate_context_label,
)
from .evaluation_contracts import finite_number, nonempty


def fingerprint(data):
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return sha256(raw.encode()).hexdigest()


def exact_fields(row, fields):
    if not isinstance(row, dict) or set(row) != set(fields):
        raise ValueError("unexpected_review_fields")


def marked(row):
    if (
        row["human_attestation"] is not True
        or row["exposed"] is not False
        or row["guide_version"] != GUIDE
    ):
        raise ValueError("human_attestation_or_blinding_required")


def validate_answer(row, item, now):
    exact_fields(
        row,
        (
            "display_id",
            "label",
            "subtype",
            "problematic_claim",
            "evidence",
            "note",
            "completed_at",
            "time_basis",
            "guide_version",
            "human_attestation",
            "exposed",
        ),
    )
    marked(row)
    if row["display_id"] != item["display_id"] or row["time_basis"] not in (
        "actual",
        "estimated",
        "user_confirmed_retrospective",
    ):
        raise ValueError("answer_identity_or_time_basis")
    timestamp(row["completed_at"], now)
    codes = {
        "G": {"none"},
        "H": {"unsupported", "contradiction", "both"},
        "U": {"unclear", "no_substantive_answer"},
    }
    label = row["label"]
    if label not in codes or row["subtype"] not in codes[label]:
        raise ValueError("answer_label_subtype")
    claim = row["problematic_claim"]
    if (
        not isinstance(claim, str)
        or (label == "G" and claim)
        or (claim and claim not in item["answer"])
    ):
        raise ValueError("problematic_claim_must_match_answer")
    if label == "H" and not claim.strip():
        raise ValueError("missing_problematic_claim")
    if not isinstance(row["note"], str) or (label != "G" and not row["note"].strip()):
        raise ValueError("answer_explanation_required")
    evidence = row["evidence"]
    if not isinstance(evidence, list) or (
        not evidence and (label == "G" or row["subtype"] in ("contradiction", "both"))
    ):
        raise ValueError("answer_quote_required")
    for span in evidence:
        exact_fields(span, ("doc", "quote"))
        n, quote = span["doc"], span["quote"]
        if (
            type(n) is not int
            or not 1 <= n <= 3
            or not isinstance(quote, str)
            or not quote.strip()
            or quote not in item["documents"][n - 1]["text"]
        ):
            raise ValueError("answer_evidence_not_in_document")


def answer_material(plan, contexts, predictions):
    expected = {(q, s) for q in plan["audit_query_ids"] for s in "CD"}
    observed = {}
    content = {}
    for p in predictions:
        key = p["query_id"], p["strategy"]
        if key not in expected:
            continue
        if key in observed or p["status"] not in ("answer", "abstain", "error"):
            raise ValueError("invalid_CD_prediction")
        q, _ = key
        aid = None
        if p["status"] == "answer":
            item = contexts[q]
            aid = answer_key(
                q, [d["text"] for d in item["documents"]], p["answer_text"]
            )
            content[aid] = q, {**item, "answer": p["answer_text"]}
        observed[key] = p["status"], aid
    if set(observed) != expected:
        raise ValueError("missing_CD_predictions")
    return content, observed


class Review:
    def __init__(self, plan, items, g5a_sha, answers=None, g6_sha=None):
        self.plan, self.g5a_sha, self.g6_sha = plan, g5a_sha, g6_sha
        order = plan["display_order"]
        if (
            len(order) != 60
            or len(items) != 60
            or [v["display_id"] for v in items]
            != [plan["display_ids"][q] for q in order]
        ):
            raise ValueError("staged_context_order")
        self.contexts = dict(zip(order, items))
        self.decks = {
            "context": [(q, self.contexts[q]) for q in order],
            "context_repeat": [
                (q, {**self.contexts[q], "display_id": plan["repeat_display_ids"][q]})
                for q in plan["repeat_display_order"]
            ],
        }
        self.cd = {}
        if answers is not None:
            if not g6_sha:
                raise ValueError("verified_g6_required")
            content, self.cd = answer_material(plan, self.contexts, answers)
            rng = np.random.Generator(np.random.PCG64(SEEDS["answer_repeat"]))
            eligible = sorted({q for q, _ in content.values()})
            selected = set(
                rng.choice(eligible, size=min(6, len(eligible)), replace=False).tolist()
            )
            # Same question's one or two distinct answers are handled in the same batch.
            used = {
                item["display_id"] for deck in self.decks.values() for _, item in deck
            }
            for phase, selected_questions, seed in [
                ("answer", set(eligible), SEEDS["answer_order"]),
                ("answer_repeat", selected, SEEDS["answer_repeat"]),
            ]:
                keys = [a for a, (q, _) in content.items() if q in selected_questions]
                shuffled, aliases = presentation(keys, seed, used)
                used.update(aliases.values())
                grouped = {}
                for key in shuffled:
                    q, item = content[key]
                    grouped.setdefault(q, []).append(
                        (key, {**item, "display_id": aliases[key]})
                    )
                self.decks[phase] = [
                    pair for group in grouped.values() for pair in group
                ]
        self.releases, self.received, self.resolved, self.frozen = {}, {}, {}, {}
        self.minutes, self.periods = 0.0, []
        self.open_batch = None
        self.latest_completion = {}
        self.packets = {}
        self.used_pages = set()
        self.category_minutes = {}

    def reserved_minutes(self):
        """첫 묶음 실측 후 남은 사람 일감을 다시 계산하고 원고 확인 시간을 예약한다."""
        n = sum(p == "context" for p, _ in self.received)
        remaining_context = 66 - sum(p.startswith("context") for p, _ in self.received)
        rate = self.category_minutes.get("context", 0) / n if n >= 10 else 3.8
        answer_rate, repeat_rate = 0.5, 5 / 6
        if "context" not in self.frozen or "answer" not in self.decks:
            answers, repeats = 60, 6
        else:
            by_answer = {
                aid: q for (q, _), (_, aid) in self.cd.items() if aid is not None
            }

            def question_workload(phase, minimum_rate):
                # C/D 답변이 둘인 문항도 한 번 센다. 일부 답변만 받은 문항은 남겨 둔다.
                questions = {by_answer[key] for key, _ in self.decks[phase]}
                pending = {by_answer[key] for key, _ in self.decks[phase]
                           if (phase, key) not in self.received}
                completed = len(questions) - len(pending)
                if completed:
                    observed = self.category_minutes.get(phase, 0) / completed
                    minimum_rate = max(minimum_rate, observed)
                return len(pending), minimum_rate

            answers, answer_rate = question_workload("answer", answer_rate)
            repeats, repeat_rate = question_workload("answer_repeat", max(repeat_rate, answer_rate))
        return (
            remaining_context * rate
            + answers * answer_rate
            + repeats * repeat_rate
            + max(0, 20 - self.category_minutes.get("guidance", 0))
            + max(0, 15 - self.category_minutes.get("resolution", 0))
            + max(0, 60 - self.category_minutes.get("results", 0))
        )

    def phase(self, name):
        if name not in self.decks:
            raise ValueError("phase_or_G6_unavailable")
        parent = name.removesuffix("_repeat")
        if parent in self.frozen or (
            parent == "answer" and "context" not in self.frozen
        ):
            raise ValueError("phase_frozen_or_previous_stage_incomplete")
        if name.endswith("_repeat") and not self.complete(parent):
            raise ValueError("all_initial_rows_required")
        return parent

    def complete(self, phase):
        return all((phase, key) in self.received for key, _ in self.decks[phase])

    def capacity(self, payload):
        if type(payload["renewed_human_confirmation"]) is not bool:
            raise ValueError("explicit_budget_confirmation_required")
        finite_number(payload["remaining_minutes"], "remaining_minutes", 0)
        reserved = self.reserved_minutes()
        result = budget(self.minutes, max(reserved, payload["remaining_minutes"]))
        result["reserved_minutes"] = reserved
        if result["hard_stop"] or (
            result["reconsult"] and payload["renewed_human_confirmation"] is not True
        ):
            raise ValueError("budget_stop_or_reconsult")
        return result

    def release(self, request, now, event_id):
        exact_fields(
            request, ("phase", "remaining_minutes", "renewed_human_confirmation")
        )
        name = request["phase"]
        parent = self.phase(name)
        projection = self.capacity(request)
        if self.open_batch is not None:
            raise ValueError("previous_batch_pending")
        pending = [
            (k, v) for k, v in self.decks[name] if (name, k) not in self.received
        ]
        if not pending:
            raise ValueError("no_remaining_items")
        selected = []
        questions = set()
        for key, item in pending:
            qid = (
                key
                if parent == "context"
                else next(q for (q, _), (_, aid) in self.cd.items() if aid == key)
            )
            if qid not in questions and len(questions) >= 10:
                break
            if name.endswith("_repeat") and not repeat_ready(
                self.latest_completion[parent, key].isoformat(), now
            ):
                continue
            questions.add(qid)
            selected.append((key, item))
        if not selected:
            raise ValueError("not_yet_48_hours")
        packet = {
            "protocol_id": PROTOCOL,
            "guide_version": GUIDE,
            "phase": name,
            "batch_id": event_id,
            "time_budget": projection,
            "items": [item for _, item in selected],
        }
        self.releases[event_id] = (name, now, selected, fingerprint(packet))
        self.packets[event_id] = packet
        self.open_batch = event_id
        return packet

    def time(self, session, now, *, earliest=None):
        exact_fields(session, ("start", "end", "active_minutes"))
        start, end = timestamp(session["start"], now), timestamp(session["end"], now)
        minutes = session["active_minutes"]
        finite_number(minutes, "active_minutes", 0)
        if (
            minutes <= 0
            or end <= start
            or minutes > (end - start).total_seconds() / 60 + 1e-8
        ):
            raise ValueError("invalid_session_time")
        if (
            earliest
            and start < earliest
            or any(start < b and a < end for a, b in self.periods)
        ):
            raise ValueError("overlap_or_session_before_release")
        self.periods.append((start, end))
        self.minutes += minutes
        return start, end

    def receive(self, request, now):
        exact_fields(
            request, ("batch_id", "packet_sha256", "rows", "session", "source_snapshot")
        )
        if self.open_batch is None or request["batch_id"] != self.open_batch:
            raise ValueError("wrong_open_batch")
        name, released, selected, expected_sha = self.releases[self.open_batch]
        if request["packet_sha256"] != expected_sha:
            raise ValueError("packet_hash_mismatch")
        nonempty(request["source_snapshot"], "raw_human_source")
        from .evaluator_v24 import unique_object
        from .notion_review_v24 import notion_receipt

        source = json.loads(request["source_snapshot"], object_pairs_hook=unique_object)
        exact_fields(source, ("pages", "confirmation", "session"))
        if source["session"] != request["session"]:
            raise ValueError("source_session_mismatch")
        expected = notion_receipt(
            {"packet": self.packets[self.open_batch], "packet_sha256": expected_sha},
            source["pages"],
            source["session"],
            source["confirmation"],
        )
        if expected["rows"] != request["rows"]:
            raise ValueError("source_rows_do_not_match")
        page_ids = {p["id"].replace("-", "").lower() for p in source["pages"]}
        if len(page_ids) != len(source["pages"]) or page_ids & self.used_pages:
            raise ValueError("blinded_page_reused_across_items_or_batches")
        rows = request["rows"]
        if (
            not isinstance(rows, list)
            or len(rows) != len(selected)
            or {r["display_id"] for r in rows} != {v["display_id"] for _, v in selected}
        ):
            raise ValueError("incomplete_batch")
        start, end = self.time(request["session"], now, earliest=released)
        self.category_minutes[name] = (
            self.category_minutes.get(name, 0) + request["session"]["active_minutes"]
        )
        by_alias = {r["display_id"]: r for r in rows}
        for key, item in selected:
            row = by_alias[item["display_id"]]
            self.validate(name, row, item, now)
            completed = timestamp(row["completed_at"], now)
            if not start <= completed <= end:
                raise ValueError("completion_outside_session")
            # With an estimated time, use the least favorable boundaries of the human-confirmed session.
            earliest = start if row["time_basis"] == "estimated" else completed
            if name.endswith("_repeat") and earliest - self.latest_completion[
                name.removesuffix("_repeat"), key
            ] < timedelta(hours=48):
                raise ValueError("repeat_before_48h")
            self.latest_completion[name, key] = (
                end if row["time_basis"] == "estimated" else completed
            )
            self.received[name, key] = deepcopy(row)
        self.open_batch = None
        self.used_pages.update(page_ids)
        return {
            "status": "received",
            "count": len(rows),
            "actual_minutes": self.minutes,
        }

    @staticmethod
    def validate(phase, row, item, now):
        if phase.startswith("context"):
            validate_context_label(row, item, now)
        else:
            validate_answer(row, item, now)

    def resolve(self, request, now):
        exact_fields(
            request,
            ("phase", "display_id", "row", "reason", "source_snapshot", "session"),
        )
        name = request["phase"]
        if (
            name not in ("context", "answer")
            or self.phase(name) != name
            or not self.complete(name + "_repeat")
        ):
            raise ValueError("resolution_requires_all_repeats")
        nonempty(request["reason"], "human_resolution_reason")
        nonempty(request["source_snapshot"], "raw_resolution")
        from .evaluator_v24 import unique_object

        raw = json.loads(request["source_snapshot"], object_pairs_hook=unique_object)
        required = ("phase", "display_id", "row", "reason", "session")
        if (
            not isinstance(raw, dict)
            or any(raw.get(k) != request[k] for k in required)
            or raw.get("human_attestation") is not True
            or raw.get("exposed") is not False
        ):
            raise ValueError("resolution_source_mismatch_or_exposure")
        nonempty(raw.get("original_confirmation"), "raw_resolution_confirmation")
        matches = [
            (k, v)
            for k, v in self.decks[name]
            if v["display_id"] == request["display_id"]
        ]
        if len(matches) != 1:
            raise ValueError("unknown_correction_item")
        key, item = matches[0]
        prior = [self.received[name, key]["completed_at"]]
        if (name + "_repeat", key) in self.received:
            prior.append(self.received[name + "_repeat", key]["completed_at"])
        if (name, key) in self.resolved:
            prior.append(self.resolved[name, key]["completed_at"])
        start, end = self.time(
            request["session"], now, earliest=max(timestamp(t, now) for t in prior)
        )
        self.validate(name, request["row"], item, now)
        if not start <= timestamp(request["row"]["completed_at"], now) <= end:
            raise ValueError("correction_outside_session")
        self.resolved[name, key] = request["row"]
        self.category_minutes["resolution"] = (
            self.category_minutes.get("resolution", 0)
            + request["session"]["active_minutes"]
        )
        return {"status": "resolution_recorded"}

    def freeze(self, request, now):
        exact_fields(
            request,
            (
                "phase",
                "remaining_minutes",
                "renewed_human_confirmation",
                "human_attestation",
                "exposed",
            ),
        )
        name = request["phase"]
        if name not in ("context", "answer") or self.phase(name) != name:
            raise ValueError("invalid_freeze_phase")
        self.capacity(request)
        if request["human_attestation"] is not True or request["exposed"] is not False:
            raise ValueError("freeze_attestation_or_exposure")
        if (
            self.open_batch
            or not self.complete(name)
            or not self.complete(name + "_repeat")
        ):
            raise ValueError("incomplete_stage")
        matrix = {}
        for key, _ in self.decks[name + "_repeat"]:
            before, after = (
                self.received[p, key]["label"] for p in (name, name + "_repeat")
            )
            matrix.setdefault(before, {})[after] = (
                matrix.setdefault(before, {}).get(after, 0) + 1
            )
            if before != after and (name, key) not in self.resolved:
                raise ValueError("unresolved_repeat_disagreement")
        final = {
            k: self.resolved.get((name, k), self.received[name, k])
            for k, _ in self.decks[name]
        }
        out = {
            "gate_id": "G5b-v24" if name == "context" else "G5c-v24",
            "protocol_id": PROTOCOL,
            "guide_version": GUIDE,
            "g5a_sha256": self.g5a_sha,
            "frozen_at": now.isoformat(),
            "rows": final,
            "first_repeat_counts": matrix,
            "active_minutes": self.minutes,
        }
        if name == "answer":
            out.update(
                g6_sha256=self.g6_sha, g5b_digest=fingerprint(self.frozen["context"])
            )
        self.frozen[name] = out
        # Never send private rows, identities or outcomes to the reviewer in the CLI response.
        return {
            "gate_id": out["gate_id"],
            "digest": fingerprint(out),
            "count": len(final),
        }

    def apply(self, action, payload, now, event_id):
        if action == "release":
            return self.release(payload, now, event_id)
        if action == "receive":
            return self.receive(payload, now)
        if action == "resolve":
            return self.resolve(payload, now)
        if action == "freeze":
            return self.freeze(payload, now)
        if action == "time":
            exact_fields(payload, ("kind", "session", "source_snapshot"))
            if payload["kind"] not in ("guidance", "results") or (
                payload["kind"] == "results" and "answer" not in self.frozen
            ):
                raise ValueError("invalid_time_category")
            nonempty(payload["source_snapshot"], "time_confirmation")
            self.time(payload["session"], now)
            self.category_minutes[payload["kind"]] = (
                self.category_minutes.get(payload["kind"], 0)
                + payload["session"]["active_minutes"]
            )
            return {"active_minutes": self.minutes}
        raise ValueError("unknown_review_action")
