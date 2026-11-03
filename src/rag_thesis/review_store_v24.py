"""비공개 검수 원장을 새 사건만 추가하는 SQLite 트랜잭션으로 관리한다."""

from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3

from .artifacts import file_sha256
from .audit_v24 import timestamp
from .evaluator_v24 import unique_object
from .protocol_v23 import contained_path
from .review_v24 import Review, fingerprint


# A local editable form that added material or lost its blinded identity needs review.
LOCAL_SURFACE_WARNINGS = {
    "local_review_item_order_or_identity_changed", "local_review_session_surface_changed",
    "notion_question_document_or_answer_changed", "notion_review_surface_changed",
    "notion_review_field_label_changed", "hidden_markup_in_review_field",
    "possible_unblinding_in_review_note",
}


def parse(raw):
    def invalid(value):
        raise ValueError("nonfinite_json")

    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=invalid)


def read_inputs(root, g5a, g6=None):
    from .execution_v24 import load_g5a, load_g6

    gate_path = contained_path(Path(root), g5a)
    g6_path = contained_path(Path(root), g6) if g6 is not None else None
    root = Path(root).resolve(strict=True)
    a = load_g5a(root, gate_path)
    sha = file_sha256(gate_path)

    def data(key):
        path = contained_path(root, a[key + "_path"])
        if file_sha256(path) != a[key + "_sha256"]:
            raise ValueError("review_input_digest_changed")
        return parse(path.read_bytes())

    answers = None
    g6_sha = None
    if g6 is not None:
        path = g6_path
        gate = load_g6(root, path)
        if gate["g5a_sha256"] != sha:
            raise ValueError("G6_references_other_method")
        g6_sha = file_sha256(path)
        pred_path = contained_path(root, gate["predictions_path"])
        if file_sha256(pred_path) != gate["predictions_sha256"]:
            raise ValueError("G6_prediction_digest_changed")
        answers = [parse(line) for line in pred_path.read_bytes().splitlines()]
    return Review(data("audit_plan"), data("items"), sha, answers, g6_sha), a


def ledger_path(root):
    path = contained_path(
        root, Path("data/annotations/final-v24-v1/private/review-live/ledger.sqlite3")
    )
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.stat().st_mode & 0o077:
        raise ValueError("review_directory_must_be_private")
    return path


def connect(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    os.close(fd)
    if path.stat().st_mode & 0o077:
        raise ValueError("review_ledger_must_be_private")
    db = sqlite3.connect(path, isolation_level=None, timeout=15)
    db.execute(
        "CREATE TABLE IF NOT EXISTS binding (singleton INTEGER PRIMARY KEY CHECK(singleton=1), g5a TEXT NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, uid TEXT UNIQUE NOT NULL, at TEXT NOT NULL, action TEXT NOT NULL, payload TEXT NOT NULL, g6 TEXT, digest TEXT NOT NULL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS rejected (uid TEXT PRIMARY KEY, at TEXT, action TEXT, payload TEXT, reason TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS exposure (uid TEXT PRIMARY KEY REFERENCES rejected(uid))"
    )
    return db


def event_digest(previous, uid, at, action, payload, g6):
    return fingerprint([previous, uid, at, action, payload, g6])


def replay(db, review, now, retry_id=None):
    if db.execute("SELECT 1 FROM exposure LIMIT 1").fetchone():
        raise ValueError("recorded_exposure_requires_protocol_review")
    binding = db.execute("SELECT g5a FROM binding WHERE singleton=1").fetchone()
    if binding is None or binding[0] != review.g5a_sha:
        raise ValueError("wrong_G5a_for_review_ledger")
    prev = review.g5a_sha
    last = None
    retry = None
    for uid, at, action, raw, linked_g6, digest in db.execute(
        "SELECT uid,at,action,payload,g6,digest FROM events ORDER BY seq"
    ):
        event_time = timestamp(at, now)
        if last and event_time < last or linked_g6 and linked_g6 != review.g6_sha:
            raise ValueError("event_clock_or_G6_mismatch")
        payload = parse(raw)
        if digest != event_digest(prev, uid, at, action, payload, linked_g6):
            raise ValueError("review_event_chain_mismatch")
        result = review.apply(action, payload, event_time, uid)
        if uid == retry_id:
            retry = action, payload, result
        prev, last = digest, event_time
    return prev, retry


def freeze_snapshot(root, review, phase):
    from .execution_v24 import publish

    record = review.frozen[phase]
    path = ledger_path(root).parent / (record["gate_id"] + ".json")
    try:
        publish(path, record)
    except FileExistsError:
        if parse(path.read_bytes()) != record:
            raise ValueError("frozen_snapshot_differs_from_ledger")


def transact(root, g5a, g6, uid, action, raw, now=None):
    now = now or datetime.now(timezone.utc)
    if not isinstance(uid, str) or not uid.strip() or len(uid) > 100:
        raise ValueError("invalid_event_id")
    review, _ = read_inputs(root, g5a, g6)
    with closing(connect(ledger_path(root))) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT OR IGNORE INTO binding VALUES (1,?)", (review.g5a_sha,))
        last_digest, retry = replay(db, review, now, uid)
        if retry:
            if (action, parse(raw)) != retry[:2]:
                raise ValueError("event_id_reused_with_other_content")
            db.commit()
            if action == "freeze":
                freeze_snapshot(root, review, retry[1]["phase"])
            return retry[2]
        if db.execute("SELECT 1 FROM rejected WHERE uid=?", (uid,)).fetchone():
            raise ValueError("rejected_input_preserved_choose_new_id")
        payload = None
        try:
            payload = parse(raw)
            if not isinstance(payload, dict):
                raise ValueError("review_request_object_required")
            result = review.apply(action, payload, now, uid)
        except (ValueError, TypeError, KeyError) as exc:
            # Preserve the operator's submitted rows even if human input fails validation.
            db.execute(
                "INSERT INTO rejected VALUES (?,?,?,?,?)",
                (uid, now.isoformat(), action, raw, str(exc)),
            )
            if isinstance(payload, dict):
                local_surface_warning = None
                marked = [payload, payload.get("row")]
                if isinstance(payload.get("rows"), list):
                    marked.extend(payload["rows"])
                if isinstance(payload.get("source_snapshot"), str):
                    try:
                        source = parse(payload["source_snapshot"])
                    except ValueError:
                        source = None
                    if isinstance(source, dict):
                        marked.extend((source, source.get("confirmation")))
                        local_surface_warning = source.get("local_surface_warning")
                suspect_surface = action == "receive" and str(exc) in {
                    "blinded_page_reused_across_items_or_batches",
                    "unrecognized_or_unblinded_ancestor",
                    "notion_review_surface_changed",
                    "notion_review_field_label_changed",
                    "hidden_markup_in_review_field",
                    "possible_unblinding_in_review_note",
                    "opaque_review_page_title_required",
                    "unexpected_legacy_review_surface",
                }
                if suspect_surface or (isinstance(local_surface_warning, str) and local_surface_warning in LOCAL_SURFACE_WARNINGS) or any(
                    isinstance(row, dict) and row.get("exposed") is True
                    for row in marked
                ):
                    db.execute("INSERT INTO exposure VALUES (?)", (uid,))
            db.commit()
            raise
        gated = bool(
            payload.get("phase", "").startswith("answer")
            or action == "time"
            and payload.get("kind") == "results"
        )
        if action == "receive":
            gated = review.releases[payload["batch_id"]][0].startswith("answer")
        link = review.g6_sha if gated else None
        digest = event_digest(last_digest, uid, now.isoformat(), action, payload, link)
        db.execute(
            "INSERT INTO events(uid,at,action,payload,g6,digest) VALUES(?,?,?,?,?,?)",
            (uid, now.isoformat(), action, raw, link, digest),
        )
        db.commit()
        if action == "freeze":
            freeze_snapshot(root, review, payload["phase"])
        return result


def reviewed_state(root, g5a, g6):
    review, gate = read_inputs(root, g5a, g6)
    path = ledger_path(root)
    if not path.is_file():
        raise ValueError("missing_human_review_ledger")
    with closing(connect(path)) as db:
        db.execute("BEGIN")
        digest, _ = replay(db, review, datetime.now(timezone.utc))
    for record in review.frozen.values():
        snapshot = path.parent / (record["gate_id"] + ".json")
        if not snapshot.is_file() or parse(snapshot.read_bytes()) != record:
            raise ValueError("frozen_snapshot_missing_or_modified")
    return review, gate, digest
