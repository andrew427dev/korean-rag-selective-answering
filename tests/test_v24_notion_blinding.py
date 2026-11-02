"""회귀 검사는 합성 문항만 사용합니다. 실제 사람 판정을 생성하지 않습니다."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json
import re
import unittest

from rag_thesis.audit_v24 import GUIDE
from rag_thesis.notion_review_v24 import blank_page, notion_receipt
from rag_thesis.review_v24 import fingerprint


class NotionBlindingTests(unittest.TestCase):
    def setUp(self):
        self.item = {
            "display_id": "V-123456",
            "question": "합성 질문에 답할 수 있는가?",
            "documents": [
                {"number": i, "text": f"합성 지문 {i}."} for i in range(1, 4)
            ],
        }
        self.session = {
            "start": "2020-01-01T09:01:00+09:00",
            "end": "2020-01-01T09:03:00+09:00",
            "active_minutes": 1,
        }
        self.att = {
            "batch_id": "synthetic",
            "guide_version": GUIDE,
            "original_confirmation": "합성 시험",
            "exposed": False,
            "human_attestation": True,
        }

    def envelope(self, phase="context", item=None):
        packet = {
            "protocol_id": "korean-rag-v2.4",
            "guide_version": GUIDE,
            "batch_id": "synthetic",
            "phase": phase,
            "time_budget": {},
            "items": [self.item if item is None else item],
        }
        return {"packet": packet, "packet_sha256": fingerprint(packet)}

    def filled(self, phase="context", item=None):
        item = self.item if item is None else item
        text = blank_page(item, phase)
        fields = {
            "판정": "충분" if phase.startswith("context") else "지지됨",
            "이유": "직접 근거",
            "유형": "해당 없음",
            "근거 지문 번호와 원문 구절": "1 | 합성 지문 1.",
            "실제 완료 시각": "2020-01-01 09:02",
            "시각이 확인된 값인지 추정인지": "실제",
        }
        for k, v in fields.items():
            text = re.sub(
                r"^(- " + re.escape(k) + r"(?:\([^\n]*\))?: )미입력$",
                lambda m: m[1] + v,
                text,
                flags=re.MULTILINE,
            )
        return {
            "id": "123456789abcdef0123456789abcdef0",
            "title": item["display_id"],
            "text": text,
        }

    def receipt(self, page, phase="context", item=None):
        return notion_receipt(
            self.envelope(phase, item), [page], self.session, self.att
        )

    def test_legacy_complete_fetch_and_new_context_snapshot(self):
        modern = self.filled()
        receipt = self.receipt(modern)
        self.assertEqual(
            json.loads(receipt["source_snapshot"]),
            {"pages": [modern], "confirmation": self.att, "session": self.session},
        )
        self.assertEqual(receipt["rows"][0]["label"], "S")
        legacy = deepcopy(modern)
        legacy["title"] = "01 · V-123456"
        body = legacy["text"].replace("### ", "## ").replace("```text\n", "```txt\n")
        body = (
            body.replace(
                "예 1 | 원문, 추가 근거는 공백 || 공백으로 구분", "충분이면 필수"
            )
            .replace(
                "- 짧은 설명:",
                "- 짧은 설명(판단 유보 또는 기타이면 필수, 나머지는 필요한 경우):",
            )
            .replace("한국시간 YYYY-MM-DD HH:MM", "한국시간")
            .replace(
                "시각이 확인된 값인지 추정인지(실제 / 사후 확인 / 추정)",
                "시각이 확인된 값인지 추정인지",
            )
        )
        url = "https://app.notion.com/p/" + legacy["id"]
        legacy["text"] = (
            f'Here is the result of "fetch" for the Page with URL {url} as of 2026-10-27T15:09:10.952Z:\n'
            f'<page url="{url}">\n<ancestor-path>\n<parent-page url="{url}" title="검수 묶음 01 · 첫 10건 · 준비본"/>\n'
            '</ancestor-path>\n<properties>\n{"title":"01 · V-123456"}\n</properties>\n<iconMetadata>null</iconMetadata>\n<content>\n'
            f"지침 {GUIDE} · 준비본 · 판정은 시작 안내 후 입력합니다.\n\n"
            + body
            + "\n\n문항별 시간 합산은 필요하지 않습니다. 묶음 페이지에 실제 작업시간만 기록합니다.\n</content>\n</page>"
        )
        self.assertEqual(self.receipt(legacy)["rows"], receipt["rows"])
        for before, after in [
            ('준비본"/>', '전략 D"/>'),
            ("첫 10건 · 준비본", "<!-- 정답 -->"),
            ("</page>", "</page>\nAI 힌트"),
            ('{"title":"01 · V-123456"}', '{"title":"D · V-123456"}'),
            ("실제 작업시간만 기록합니다.", "실제 작업시간만 기록합니다. 정답은 충분"),
        ]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                self.receipt({**legacy, "text": legacy["text"].replace(before, after)})

    def test_every_visible_heading_label_intro_and_footer_is_checked(self):
        page = self.filled()
        for change in (
            lambda s: "정답은 충분\n\n" + s,
            lambda s: s + "\n<!-- hidden answer -->",
            lambda s: s.replace("### 질문", "### 질문 D 전략"),
            lambda s: s.replace("### 지문 2", "### 지문 3"),
            lambda s: s.replace(
                "판정(충분 / 불충분 / 판단 유보)", "판정(AI 추천 충분)"
            ),
            lambda s: s.replace("- 짧은 설명: 미입력", "- 짧은 설명: <!-- 추천 -->"),
            lambda s: s.replace(
                "- 짧은 설명: 미입력", "- 짧은 설명: D 전략이므로 충분"
            ),
            lambda s: s.replace("## 직접 판정", "검색 점수: 0.9\n## 직접 판정"),
            lambda s: s.replace("합성 지문 1.\n```", "다른 지문\n```"),
            lambda s: s + "\n- AI 정답: 충분",
        ):
            with (
                self.subTest(edited=change(page["text"])),
                self.assertRaises(ValueError),
            ):
                self.receipt({**page, "text": change(page["text"])})
        for title in (
            "전략 D V-123456",
            "01 · 정답 · V-123456",
            "V-123456\n",
            "01 · V-123456 <!-- C -->",
        ):
            with self.subTest(title=title), self.assertRaises(ValueError):
                self.receipt({**page, "title": title})

    def test_phase_specific_item_and_document_schema(self):
        answer = {**self.item, "answer": "합성 지문 1."}
        for phase in ("context", "context_repeat"):
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                blank_page(answer, phase)
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                self.receipt(self.filled(), phase, answer)
        for phase in ("answer", "answer_repeat"):
            row = self.receipt(self.filled(phase, answer), phase, answer)["rows"][0]
            self.assertEqual((row["label"], row["subtype"]), ("G", "none"))
            with self.assertRaises(ValueError):
                blank_page(self.item, phase)
        for extra in ({"score": 0.8}, {"strategy": "D"}, {"original_type": False}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                blank_page({**self.item, **extra}, "context")
        bad = deepcopy(self.item)
        bad["documents"][0]["score"] = 1.0
        with self.assertRaises(ValueError):
            blank_page(bad, "context")

    def test_forms_cli_refuses_context_answer_before_creating_output(self):
        path = Path(__file__).resolve().parents[1] / "scripts/notion_review_v24.py"
        spec = importlib.util.spec_from_file_location("notion_forms_cli_test", path)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with TemporaryDirectory() as d:
            root = Path(d)
            packet = root / "packet.json"
            out = root / "forms.json"
            packet.write_text(
                json.dumps(self.envelope("context", {**self.item, "answer": "누출"}))
            )
            with self.assertRaises(ValueError):
                cli.main(["forms", "--packet", str(packet), "--destination", str(out)])
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
