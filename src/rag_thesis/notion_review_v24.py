"""노션 조회본을 명시적 사람 입력만 사용해 수신 요청으로 변환한다."""

from datetime import datetime, timezone, timedelta
import json
import re

from .audit_v24 import GUIDE
from .review_v24 import fingerprint


LABELS = {
    "충분": "S",
    "불충분": "I",
    "판단 유보": "U",
    "지지됨": "G",
    "근거 없음/모순": "H",
}
REASONS = {
    "직접 근거": "direct",
    "여러 지문 연결": "multiple",
    "필요한 정보 없음": "missing",
    "대상·관계 다름": "entity_relation",
    "시점 다름": "time",
    "해결되지 않는 충돌": "conflict",
    "해석 곤란": "unclear",
    "기타": "other",
}
SUBTYPES = {
    "해당 없음": "none",
    "근거 없음": "unsupported",
    "모순": "contradiction",
    "둘 다": "both",
    "불명확": "unclear",
    "사실 주장 없음": "no_substantive_answer",
}
BASES = {
    "실제": "actual",
    "확인": "actual",
    "확인된 값": "actual",
    "사후 확인": "user_confirmed_retrospective",
    "추정": "estimated",
}


TITLE = re.compile(r"(?:[0-9]{2} · )?(V-[0-9]{6})")
FENCE = re.compile(r"^```(?:text|txt)\n(.*?)\n```(?=\n|\Z)", re.MULTILINE | re.DOTALL)
PHASES = {"context", "context_repeat", "answer", "answer_repeat"}
CONTEXT_FIELDS = (
    "판정(충분 / 불충분 / 판단 유보)",
    "이유(직접 근거 / 여러 지문 연결 / 필요한 정보 없음 / 대상·관계 다름 / 시점 다름 / 해결되지 않는 충돌 / 해석 곤란 / 기타)",
)
ANSWER_FIELDS = (
    "판정(지지됨 / 근거 없음/모순 / 판단 유보)",
    "유형(해당 없음 / 근거 없음 / 모순 / 둘 다 / 불명확 / 사실 주장 없음)",
    "문제 답변 구절",
)
COMMON_FIELDS = (
    "근거 지문 번호와 원문 구절(예 1 | 원문, 추가 근거는 공백 || 공백으로 구분)",
    "짧은 설명",
    "실제 완료 시각(한국시간 YYYY-MM-DD HH:MM)",
    "시각이 확인된 값인지 추정인지(실제 / 사후 확인 / 추정)",
    "정정 시 이전 값·변경 이유·시각",
)
LEGACY_FIELDS = CONTEXT_FIELDS + (
    "근거 지문 번호와 원문 구절(충분이면 필수)",
    "짧은 설명(판단 유보 또는 기타이면 필수, 나머지는 필요한 경우)",
    "실제 완료 시각(한국시간)",
    "시각이 확인된 값인지 추정인지",
    "정정 시 이전 값·변경 이유·시각",
)
LEGACY_INTRO = f"지침 {GUIDE} · 준비본 · 판정은 시작 안내 후 입력합니다."
LEGACY_FOOTER = (
    "문항별 시간 합산은 필요하지 않습니다. 묶음 페이지에 실제 작업시간만 기록합니다."
)
ANCESTORS = {"", "My Page", "졸업 논문", "검수 안내 v2.4 · 충분성 60건과 C·D 답변 평가"}
BATCH_TITLE = re.compile(
    r"검수 묶음 [0-9]{2}(?: · (?:첫 )?[0-9]{1,2}건)?(?: · (?:준비본|검수 중))?"
)
NOTION_URL = r"https://(?:app\.notion\.com/p/|(?:www\.)?notion\.so/)[0-9a-f]{32}"
HINT = re.compile(
    r"(?:[ABCD]\s*전략|전략(?:명)?\s*[:：=]?\s*[ABCD](?=\s|[은는이가의·,:：=]|$)|"
    r"(?:AI|모델)\s*(?:추천|추정|예측)\s*(?:판정|정답|라벨)|"
    r"(?:정답|원래\s*유형|검색\s*점수|추천\s*판정)\s*[:：=])",
    re.IGNORECASE,
)


def item_texts(item, phase):
    if phase not in PHASES:
        raise ValueError("unknown_review_phase")
    wants_answer = phase in {"answer", "answer_repeat"}
    keys = {"display_id", "documents", "question"}
    if wants_answer:
        keys.add("answer")
    if (
        not isinstance(item, dict)
        or set(item) != keys
        or not re.fullmatch(r"V-[0-9]{6}", str(item["display_id"]))
    ):
        raise ValueError("unexpected_phase_specific_review_fields")
    docs = item["documents"]
    if not isinstance(docs, list) or len(docs) != 3:
        raise ValueError("three_blinded_documents_required")
    texts = [item["question"]]
    for n, doc in enumerate(docs, 1):
        if (
            not isinstance(doc, dict)
            or set(doc) != {"number", "text"}
            or type(doc["number"]) is not int
            or doc["number"] != n
        ):
            raise ValueError("unexpected_blinded_document_fields")
        texts.append(doc["text"])
    if wants_answer:
        texts.append(item["answer"])
    if any(not isinstance(t, str) or not t.strip() or "```" in t for t in texts):
        raise ValueError("invalid_or_ambiguous_fenced_review_material")
    return texts


def release_packet(envelope):
    packet = envelope["packet"]
    if (
        fingerprint(packet) != envelope["packet_sha256"]
        or packet.get("protocol_id") != "korean-rag-v2.4"
        or packet.get("guide_version") != GUIDE
        or packet.get("phase") not in PHASES
        or set(packet)
        != {"protocol_id", "guide_version", "phase", "batch_id", "time_budget", "items"}
    ):
        raise ValueError("invalid_release_envelope")
    if not isinstance(packet["items"], list) or not packet["items"]:
        raise ValueError("expected_released_items")
    for item in packet["items"]:
        item_texts(item, packet["phase"])
    if len({item["display_id"] for item in packet["items"]}) != len(packet["items"]):
        raise ValueError("duplicate_display_id")
    return packet


def page_body(page):
    """Accept plain form text or the known Notion fetch envelope, not arbitrary preambles."""
    text = page["text"]
    if not isinstance(text, str):
        raise ValueError("expected_notion_page_text")
    content_open, content_close = "<content>\n", "\n</content>"
    if text.startswith(content_open) and text.rstrip("\n").endswith(content_close):
        return text.rstrip("\n")[len(content_open) : -len(content_close)]
    if not text.startswith('Here is the result of "fetch"'):
        return text
    prefix, sep, tail = text.partition("\n<content>\n")
    suffix = "\n</content>\n</page>"
    if not sep or not tail.rstrip("\n").endswith(suffix):
        raise ValueError("unrecognized_notion_fetch_envelope")
    pattern = (
        r'Here is the result of "fetch" for the Page with URL ('
        + NOTION_URL
        + r') as of [0-9TZ:.+\-]+:\n<page url="\1">\n<ancestor-path>\n(.*?)\n</ancestor-path>\n'
        r"<properties>\n([^\n]+)\n</properties>\n<iconMetadata>null</iconMetadata>"
    )
    match = re.fullmatch(pattern, prefix, re.DOTALL)
    if not match or match[1].rsplit("/", 1)[1] != page["id"].replace("-", "").lower():
        raise ValueError("unrecognized_notion_fetch_metadata")
    props = json.loads(match[3], object_pairs_hook=list)
    if props != [("title", page["title"])]:
        raise ValueError("notion_fetch_title_mismatch")
    for line in match[2].splitlines():
        ancestor = re.fullmatch(
            r'<(?:parent|ancestor-[0-9]+)-page url="'
            + NOTION_URL
            + r'" title="([^"<>]*)"/>',
            line,
        )
        if not ancestor or (
            ancestor[1] not in ANCESTORS and not BATCH_TITLE.fullmatch(ancestor[1])
        ):
            raise ValueError("unrecognized_or_unblinded_ancestor")
    return tail.rstrip("\n")[: -len(suffix)]


def field_map(item, page, phase):
    body = page_body(page)
    expected = item_texts(item, phase)
    blocks = list(FENCE.finditer(body))
    if [b[1] for b in blocks] != expected:
        raise ValueError("notion_question_document_or_answer_changed")
    # Once literal data blocks match, verify every remaining authored line.
    marker = "\0"
    if marker in body:
        raise ValueError("unexpected_review_control_character")
    lines = [s for s in FENCE.sub(marker, body).split("\n") if s.strip(" \t")]
    legacy = lines[:1] == [LEGACY_INTRO]
    wants_answer = phase in {"answer", "answer_repeat"}
    if legacy and (phase != "context" or not lines or lines[-1] != LEGACY_FOOTER):
        raise ValueError("unexpected_legacy_review_surface")
    if legacy:
        lines = lines[1:-1]
    headings = ["질문", "지문 1", "지문 2", "지문 3"] + (
        ["검수할 답변"] if wants_answer else []
    )
    prefix = [
        s for h in headings for s in (("## " if legacy else "### ") + h, marker)
    ] + ["## 직접 판정"]
    labels = (
        LEGACY_FIELDS
        if legacy
        else (ANSWER_FIELDS if wants_answer else CONTEXT_FIELDS) + COMMON_FIELDS
    )
    if lines[: len(prefix)] != prefix or len(lines) != len(prefix) + len(labels):
        raise ValueError("notion_review_surface_changed")
    fields = {}
    for label, line in zip(labels, lines[len(prefix) :]):
        prefix = "- " + label + ":"
        if not line.startswith(prefix):
            raise ValueError("notion_review_field_label_changed")
        value = line[len(prefix) :].strip()
        if re.search(
            r"<!--|-->|</?[A-Za-z][^>]*>|[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069]",
            value,
        ):
            raise ValueError("hidden_markup_in_review_field")
        short_key = label.split("(")[0]
        # Exact material from the supplied text can legitimately mention an AI or
        # a strategy. Other explicit unblinding notes require manual clarification.
        if (
            short_key == "짧은 설명"
            and HINT.search(value)
            and not any(value in t for t in expected)
        ):
            raise ValueError("possible_unblinding_in_review_note")
        fields[short_key] = value
    return fields


def choice(fields, key, codes):
    value = fields.get(key)
    if value not in codes:
        raise ValueError(f"explicit_choice_required:{key}")
    return codes[value]


def optional(fields, key):
    value = fields.get(key, "")
    return "" if value in ("", "미입력", "미작성", "해당 없음") else value


def quotes(value):
    if not value:
        return []
    spans = []
    for part in value.split(" || "):
        m = re.fullmatch(r"(?:지문\s*)?([123])\s*(?:\||:)\s*(.+)", part)
        if not m:
            raise ValueError("quote_format_example_1_pipe_exact_text")
        spans.append({"doc": int(m[1]), "quote": m[2]})
    return spans


def page_row(item, page, phase, attestation):
    alias = item["display_id"]
    title = TITLE.fullmatch(page["title"])
    if not title or title[1] != alias:
        raise ValueError("notion_page_identity")
    fields = field_map(item, page, phase)
    labels = {
        k: v
        for k, v in LABELS.items()
        if v in ("SIU" if phase.startswith("context") else "GHU")
    }
    raw_stamp = fields.get("실제 완료 시각", "")
    try:
        stamp = datetime.fromisoformat(raw_stamp)
    except ValueError as exc:
        raise ValueError("completion_date_and_time_required") from exc
    if "T" not in raw_stamp and " " not in raw_stamp:
        raise ValueError("completion_clock_required")
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone(timedelta(hours=9)))
    row = {
        "display_id": alias,
        "guide_version": GUIDE,
        "completed_at": stamp.isoformat(),
        "label": choice(fields, "판정", labels),
        "time_basis": choice(fields, "시각이 확인된 값인지 추정인지", BASES),
        "exposed": attestation["exposed"],
        "human_attestation": attestation["human_attestation"],
        "evidence": quotes(optional(fields, "근거 지문 번호와 원문 구절")),
        "note": optional(fields, "짧은 설명"),
    }
    if optional(fields, "정정 시 이전 값·변경 이유·시각"):
        raise ValueError("preserve_prior_input_and_import_correction_as_resolution")
    if phase.startswith("context"):
        row["reason_code"] = choice(fields, "이유", REASONS)
    else:
        row["subtype"] = choice(fields, "유형", SUBTYPES)
        row["problematic_claim"] = optional(fields, "문제 답변 구절")
    return row


def notion_receipt(envelope, pages, session, attestation):
    packet = release_packet(envelope)
    if (
        attestation.get("guide_version") != GUIDE
        or attestation.get("batch_id") != packet["batch_id"]
        or not isinstance(attestation.get("original_confirmation"), str)
        or not attestation["original_confirmation"].strip()
        or type(attestation.get("exposed")) is not bool
        or type(attestation.get("human_attestation")) is not bool
    ):
        raise ValueError("explicit_human_batch_confirmation_required")
    if not isinstance(pages, list) or len(pages) != len(packet["items"]):
        raise ValueError("unique_complete_notion_pages_required")
    if any(
        not isinstance(p, dict)
        or any(
            not isinstance(p.get(k), str) or not p[k] for k in ("id", "title", "text")
        )
        or p.get("cover")
        or p.get("icon")
        for p in pages
    ):
        raise ValueError("expected_blinded_notion_page")
    if len({p["id"] for p in pages}) != len(pages):
        raise ValueError("unique_complete_notion_pages_required")
    by_alias = {}
    for page in pages:
        title = TITLE.fullmatch(page["title"])
        if not title or title[1] in by_alias:
            raise ValueError("opaque_review_page_title_required")
        by_alias[title[1]] = page
    if set(by_alias) != {i["display_id"] for i in packet["items"]}:
        raise ValueError("wrong_notion_batch")
    rows = [
        page_row(item, by_alias[item["display_id"]], packet["phase"], attestation)
        for item in packet["items"]
    ]
    return {
        "batch_id": packet["batch_id"],
        "packet_sha256": envelope["packet_sha256"],
        "rows": rows,
        "session": session,
        "source_snapshot": json.dumps(
            {"pages": pages, "confirmation": attestation, "session": session},
            ensure_ascii=False,
            allow_nan=False,
        ),
    }


def blank_page(item, phase=None):
    # The optional phase keeps the original standalone renderer API. Every
    # packet-driven path passes its actual phase explicitly.
    phase = ("answer" if "answer" in item else "context") if phase is None else phase
    texts = item_texts(item, phase)
    is_answer = phase in {"answer", "answer_repeat"}
    headings = ["질문", "지문 1", "지문 2", "지문 3"] + (
        ["검수할 답변"] if is_answer else []
    )
    lines = []
    for heading, text in zip(headings, texts):
        lines.extend([f"### {heading}", "```text\n" + text + "\n```"])
    lines.append("## 직접 판정")
    fields = (ANSWER_FIELDS if is_answer else CONTEXT_FIELDS) + COMMON_FIELDS
    lines.append("\n".join(f"- {key}: 미입력" for key in fields))
    return "\n\n".join(lines)
