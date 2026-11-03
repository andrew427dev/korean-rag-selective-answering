"""운영 원장에 실제로 열린 한 묶음만 단일 로컬 Markdown 양식으로 전달한다."""
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from .audit_v24 import GUIDE
from .notion_review_v24 import FENCE, blank_page, field_map, notion_receipt, release_packet
from .protocol_v23 import contained_path
from .review_store_v24 import LOCAL_SURFACE_WARNINGS, connect, ledger_path, parse, reviewed_state, transact
from .review_v24 import fingerprint

PROJECT = Path("/Volumes/HUFS-Thesis/Project")
TITLE = "# 직접 검수"
BLOCK = re.compile(r"^# (V-[0-9]{6})$", re.MULTILINE)
SESSION = (
    "작업 시작(한국시간 YYYY-MM-DD HH:MM)",
    "작업 종료(한국시간 YYYY-MM-DD HH:MM)",
    "휴식을 제외한 실제 작업 분",
    "본인이 직접 판정했습니까(예 / 아니오)",
    "전략·추천 판정·이전 판정이 보였습니까(예 / 아니오)",
)
LOCATION = Path("검수함/현재 묶음.md")


def render(envelope):
    packet = release_packet(envelope)
    sections = [TITLE, "## 묶음 확인\n" + "\n".join(f"- {k}: 미입력" for k in SESSION)]
    for item in packet["items"]:
        sections.append("# " + item["display_id"] + "\n\n" + blank_page(item, packet["phase"]))
    return "\n\n".join(sections) + "\n"


def unpack(envelope, sheet):
    packet = release_packet(envelope)
    # Same-sized masking ensures headings inside the supplied question or documents remain literal.
    mask = FENCE.sub(lambda m: " " * len(m.group()), sheet)
    headers = list(BLOCK.finditer(mask))
    if [h[1] for h in headers] != [i["display_id"] for i in packet["items"]]:
        raise ValueError("local_review_item_order_or_identity_changed")
    session_text = sheet[:headers[0].start()].strip()
    lines = session_text.splitlines()
    if lines[:3] != [TITLE, "", "## 묶음 확인"] or len(lines) != 3 + len(SESSION):
        raise ValueError("local_review_session_surface_changed")
    values = []
    for label, line in zip(SESSION, lines[3:]):
        prefix = "- " + label + ": "
        if not line.startswith(prefix):
            raise ValueError("local_review_session_surface_changed")
        values.append(line[len(prefix):].strip())
    pages = []
    for n, (item, header) in enumerate(zip(packet["items"], headers)):
        end = headers[n+1].start() if n+1 < len(headers) else len(sheet)
        alias = header[1]
        page = {"id": "local-md-" + alias, "title": alias, "text": sheet[header.end():end].strip()}
        field_map(item, page, packet["phase"])
        pages.append(page)
    return session_text, values, pages


def session_stamp(text):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}", text):
        raise ValueError("local_review_session_KST_clock_required")
    return datetime.fromisoformat(text).replace(tzinfo=timezone(timedelta(hours=9))).isoformat()


def make_receipt(envelope, sheet):
    session_text, values, pages = unpack(envelope, sheet)
    start, end, active, human, exposed = values
    if human not in ("예", "아니오") or exposed not in ("예", "아니오"):
        raise ValueError("explicit_human_and_exposure_answers_required")
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", active):
        raise ValueError("actual_active_minutes_required")
    session = {"start": session_stamp(start), "end": session_stamp(end), "active_minutes": float(active)}
    confirmation = {"batch_id": envelope["packet"]["batch_id"], "guide_version": GUIDE,
                    "human_attestation": human == "예", "exposed": exposed == "예",
                    "original_confirmation": session_text}
    return notion_receipt(envelope, pages, session, confirmation)


@contextmanager
def sheet_lock(root):
    private = ledger_path(root).parent
    lock = contained_path(root, private / "local-sheet.lock")
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def review_folder(path):
    if path.parent.stat().st_mode & 0o077:
        raise ValueError("local_review_inbox_must_be_private")
    if any(p.name not in {path.name, ".DS_Store"} for p in path.parent.iterdir()):
        raise ValueError("previous_or_unknown_material_in_review_inbox")
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("regular_local_review_sheet_required")


def publish_blank(path, envelope):
    path.parent.mkdir(mode=0o700, exist_ok=True)
    review_folder(path)
    if path.exists():
        unpack(envelope, path.read_text(encoding="utf-8"))
        return
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as f:
        f.write(render(envelope))
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def local_action(root, g5a, g6, action, release_id, event_id=None):
    # Never initialize a study ledger or expose staged items to get a preview.
    root = Path(root).absolute()
    if not root.is_relative_to(PROJECT) or root == PROJECT or ".." in root.parts:
        raise ValueError("ssd_project_subdirectory_required")
    current = PROJECT
    for name in root.relative_to(PROJECT).parts:
        current = current / name
        if current.is_symlink():
            raise ValueError("local_review_root_symlink")
    root = contained_path(PROJECT, root)
    db_file = contained_path(root, Path("data/annotations/final-v24-v1/private/review-live/ledger.sqlite3"))
    if not db_file.is_file():
        raise ValueError("verified_released_batch_required")
    path = contained_path(root, LOCATION)
    with sheet_lock(root):
        review, _, _ = reviewed_state(root, g5a, g6)
        if release_id not in review.packets:
            raise ValueError("verified_released_batch_required")
        packet = review.packets[release_id]
        envelope = {"packet": packet, "packet_sha256": fingerprint(packet)}
        if action == "forms":
            if release_id != review.open_batch:
                raise ValueError("only_current_open_batch_can_be_displayed")
            publish_blank(path, envelope)
            return {"sheet": str(LOCATION), "items": len(packet["items"])}
        if action != "receive" or not event_id:
            raise ValueError("receive_event_id_required")
        with closing(connect(ledger_path(root))) as db:
            accepted = db.execute("SELECT payload FROM events WHERE uid=? AND action='receive'",
                                  (event_id,)).fetchone()
        if accepted and parse(accepted[0])["batch_id"] != release_id:
            raise ValueError("event_id_reused_with_other_batch")
        if release_id != review.open_batch and accepted is None:
            raise ValueError("only_current_open_batch_can_be_received")
        # If a later packet is already open, an old retry must never touch its sheet.
        if accepted and (not path.exists() or review.open_batch not in (None, release_id)):
            return transact(root, g5a, g6, event_id, "receive", accepted[0])
        review_folder(path)
        original = path.read_bytes()
        text = original.decode("utf-8")
        archive = contained_path(root, ledger_path(root).parent / "local-originals")
        archive.mkdir(mode=0o700, exist_ok=True)
        accepted_copy = contained_path(root, archive / (fingerprint([release_id, event_id, text]) + ".md"))
        if archive.stat().st_mode & 0o077:
            raise ValueError("local_review_archive_must_be_private")
        if not accepted_copy.exists():
            with tempfile.NamedTemporaryFile(dir=archive) as temp:
                temp.write(original)
                temp.flush()
                os.fsync(temp.fileno())
                os.link(temp.name, accepted_copy)
        if accepted_copy.read_bytes() != original:
            raise ValueError("private_raw_sheet_changed")
        try:
            receipt = make_receipt(envelope, text)
        except ValueError as exc:
            # A malformed or partly filled sheet may still report an exposure.
            # Preserve the raw source; let the shared store retain the rejection.
            warning = str(exc)
            explicit_exposure = ("- " + SESSION[-1] + ": 예") in text.splitlines()
            if not explicit_exposure and warning not in LOCAL_SURFACE_WARNINGS:
                raise
            receipt = {"batch_id": release_id, "packet_sha256": envelope["packet_sha256"],
                       "rows": [], "session": {}, "source_snapshot": json.dumps(
                           {"pages": [], "confirmation": {"exposed": explicit_exposure},
                            "session": {}, "local_surface_warning": warning,
                            "private_original": accepted_copy.name})}
        raw = json.dumps(receipt, ensure_ascii=False, allow_nan=False)
        result = transact(root, g5a, g6, event_id, "receive", raw)
        # Rename rather than delete so even concurrent edits remain recoverable.
        retired = archive / ("received-" + uuid4().hex + ".md")
        path.rename(retired)
        if retired.read_bytes() != original:
            raise ValueError("received_sheet_changed_after_submission_preserved")
        return result
