"""Opt-in, event-replayed 24-hour review amendment; old review code stays frozen."""
from copy import deepcopy
from datetime import timedelta
import json
from .review_v24 import exact_fields, fingerprint
from .audit_v24 import timestamp, PROTOCOL, GUIDE
from .evaluation_contracts import nonempty

AMEND_ACTION = "amend_repeat_interval"

class IntervalAmendmentMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.repeat_hours = 48
        self.interval_amendment = None

    def apply(self, action, payload, now, event_id):
        if action != AMEND_ACTION:
            return super().apply(action, payload, now, event_id)
        exact_fields(payload, ("old_hours", "new_hours", "phases", "reason", "user_confirmation", "source", "parent_method_sha", "scores_unseen"))
        if (type(payload["old_hours"]) is not int or payload["old_hours"] != 48
                or type(payload["new_hours"]) is not int or payload["new_hours"] != 24
                or payload["phases"] != ["context", "answer"]
                or payload["scores_unseen"] is not True
                or payload["parent_method_sha"] != self.g5a_sha):
            raise ValueError("interval_amendment_contract")
        for k in ("reason", "source", "user_confirmation"):
            nonempty(payload[k], k)
        if (self.interval_amendment is not None or self.repeat_hours != 48
                or self.open_batch is not None or self.frozen
                or not self.complete("context") or len(self.received) != 60
                or any(phase != "context" for phase, _ in self.received)
                or any(v[0] != "context" for v in self.releases.values())):
            raise ValueError("amend_only_before_repeat_and_answer")
        self.interval_amendment = {**deepcopy(payload), "at": now.isoformat(), "event_id": event_id}
        self.repeat_hours = 24
        return {"status": "interval_amended", "repeat_minimum_hours": 24, "human_rows_changed": False}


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
                if name.endswith("_repeat") and now - self.latest_completion[parent, key] < timedelta(hours=self.repeat_hours):
                    continue
                questions.add(qid)
                selected.append((key, item))
            if not selected:
                raise ValueError(f"not_yet_{self.repeat_hours}_hours")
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
                ] < timedelta(hours=self.repeat_hours):
                    raise ValueError(f"repeat_before_{self.repeat_hours}h")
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

    def freeze(self, request, now):
        result = super().freeze(request, now)
        if self.interval_amendment is not None:
            record = self.frozen[request["phase"]]
            record["repeat_minimum_hours"] = self.repeat_hours
            record["interval_amendment_sha256"] = fingerprint(self.interval_amendment)
            result["digest"] = fingerprint(record)
        return result

from .review_v24 import Review as OriginalReview

class Review(IntervalAmendmentMixin, OriginalReview):
    pass
