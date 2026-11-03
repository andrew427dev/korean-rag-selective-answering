"""Locally generated material only. The existing fixture mocks school gates and model output."""
import json
import unittest
from unittest.mock import patch

from rag_thesis.local_review_v24 import LOCATION, SESSION, local_action, make_receipt, render
from rag_thesis.notion_review_v24 import release_packet
import test_v24_review_report as support


class LocalReviewTests(unittest.TestCase):
    def setUp(self):
        self.fx = support.ReviewReportTests()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        project = patch("rag_thesis.local_review_v24.PROJECT", self.fx.root.parent)
        project.start()
        self.addCleanup(project.stop)

    def action(self, name, packet, uid=None):
        fx = self.fx
        batch = packet["packet"]["batch_id"]
        with patch("rag_thesis.review_store_v24.datetime") as clock:
            clock.now.return_value = fx.now
            return local_action(fx.root, fx.a, fx.b if packet["packet"]["phase"].startswith("answer") else None,
                                name, batch, uid)

    def fill(self, packet):
        fx = self.fx
        payload = fx.received_payload(packet)
        source = json.loads(payload["source_snapshot"])
        session = payload["session"]
        from datetime import datetime, timezone, timedelta

        kst = timezone(timedelta(hours=9))
        stamps = [datetime.fromisoformat(session[k]).astimezone(kst).strftime("%Y-%m-%d %H:%M")
                  for k in ("start", "end")]
        lines = ["# 직접 검수", "", "## 묶음 확인"]
        lines.extend("- " + k + ": " + v for k, v in zip(SESSION, stamps + ["1", "예", "아니오"]))
        for page in source["pages"]:
            lines += ["", "# " + page["title"], "", page["text"]]
        text = "\n".join(lines) + "\n"
        (fx.root / LOCATION).write_text(text, encoding="utf-8")
        return text

    def test_no_release_or_fake_preview_can_start_a_real_ledger(self):
        fx = self.fx
        with self.assertRaisesRegex(ValueError, "ssd_project_subdirectory"):
            local_action(fx.root.parent.parent, fx.a, None, "forms", "no-release")
        with self.assertRaisesRegex(ValueError, "released_batch"):
            local_action(fx.root, fx.a, None, "forms", "no-release")
        self.assertFalse((fx.root / LOCATION).exists())
        packet = fx.release("context")
        self.assertEqual(len(release_packet(packet)["items"]), 10)
        with self.assertRaisesRegex(ValueError, "item_order"):
            make_receipt(packet, render(packet).replace("# V-", "# 연습-"))

    def test_markdown_only_shows_current_packet_resumes_without_clobber_and_receives_once(self):
        fx = self.fx
        packet = fx.release("context")
        self.assertEqual(self.action("forms", packet)["items"], 10)
        path = fx.root / LOCATION
        text = path.read_text()
        self.assertEqual(text.count("## 직접 판정"), 10)
        self.assertEqual(text.count("### 지문 "), 30)
        self.assertNotIn("검수할 답변", text)
        for secret in ("query_id", "packet_sha256", "batch_id", "scores", "strategy", "original_types", "g5a_sha256"):
            self.assertNotIn(secret, text)
        with self.assertRaisesRegex(ValueError, "explicit_human"):
            self.action("receive", packet, "blank-id")
        original = self.fill(packet)
        self.action("forms", packet)
        self.assertEqual(path.read_text(), original)
        result = self.action("receive", packet, "human-batch-1")
        self.assertEqual(result["count"], 10)
        self.assertFalse(path.exists())
        archive = fx.root / "data/annotations/final-v24-v1/private/review-live/local-originals"
        self.assertTrue(any(p.read_text() == original for p in archive.iterdir()))
        self.assertEqual(self.action("receive", packet, "human-batch-1"), result)
        with self.assertRaisesRegex(ValueError, "only_current"):
            self.action("forms", packet)
        nxt = fx.release("context")
        self.action("forms", nxt)
        second = path.read_bytes()
        self.assertEqual(self.action("receive", packet, "human-batch-1"), result)
        self.assertEqual(path.read_bytes(), second)
        self.assertNotIn(packet["packet"]["items"][0]["display_id"].encode(), second)

    def test_separate_answer_phase_never_opens_before_context_freeze(self):
        fx = self.fx
        with self.assertRaisesRegex(ValueError, "previous_stage"):
            fx.release("answer", with_g6=True)
        for _ in range(6):
            fx.batch("context")
        from datetime import timedelta
        with self.assertRaisesRegex(ValueError, "48_hours"):
            fx.release("context_repeat")
        fx.now += timedelta(hours=48)
        repeat = fx.release("context_repeat")
        self.assertEqual(self.action("forms", repeat)["items"], 6)
        self.fill(repeat)
        self.action("receive", repeat, "ctx-repeat")
        fx.freeze("context")
        ans = fx.release("answer", with_g6=True)
        self.action("forms", ans)
        text = (fx.root / LOCATION).read_text()
        self.assertEqual(text.count("### 검수할 답변"), 10)
        self.assertNotIn("strategy", text)
        self.fill(ans)
        self.assertEqual(self.action("receive", ans, "answers-batch-1")["count"], 10)
        for _ in range(5):
            fx.batch("answer")
        with self.assertRaisesRegex(ValueError, "48_hours"):
            fx.release("answer_repeat", with_g6=True)
        fx.now += timedelta(hours=48)
        repeat = fx.release("answer_repeat", with_g6=True)
        self.assertEqual(self.action("forms", repeat)["items"], 6)
        self.fill(repeat)
        self.action("receive", repeat, "answer-repeat")
        self.assertEqual(fx.freeze("answer")["count"],60)

    def test_markdown_heading_inside_literal_document_is_not_a_question_boundary(self):
        from rag_thesis.review_v24 import fingerprint
        from rag_thesis.local_review_v24 import unpack
        packet = self.fx.release("context")
        packet["packet"]["items"][0]["documents"][0]["text"] += "\n# V-123456"
        packet["packet_sha256"] = fingerprint(packet["packet"])
        _, _, pages = unpack(packet, render(packet))
        self.assertEqual(len(pages),10)

    def test_incomplete_sheet_with_reported_exposure_stops_even_if_reedited(self):
        fx = self.fx
        packet = fx.release("context")
        self.action("forms", packet)
        path = fx.root / LOCATION
        initial = path.read_text()
        exposed = initial.replace(SESSION[-1] + ": 미입력", SESSION[-1] + ": 예")
        path.write_text(exposed)
        with self.assertRaises(ValueError):
            self.action("receive", packet, "exposure-case")
        path.write_text(initial)
        with self.assertRaisesRegex(ValueError, "recorded_exposure"):
            self.action("forms", packet)
        saved = fx.root / "data/annotations/final-v24-v1/private/review-live/local-originals"
        self.assertIn(exposed,[p.read_text() for p in saved.iterdir()])

    def test_changed_blind_document_never_becomes_a_normal_submission(self):
        fx = self.fx
        packet = fx.release("context")
        self.action("forms", packet)
        path = fx.root / LOCATION
        path.write_text(path.read_text().replace("합성 원문 1", "바꾼 지문", 1))
        with self.assertRaises(ValueError):
            self.action("receive", packet, "altered")
        with self.assertRaisesRegex(ValueError, "recorded_exposure"):
            self.action("forms", packet)

    def test_entrypoint_uses_gated_batched_sheet_only(self):
        from contextlib import redirect_stdout
        from io import StringIO
        fx = self.fx
        cli = support.script("local_review_v24")
        envelope = fx.release("context")
        args = ["--root",str(fx.root),"--g5a",str(fx.a),"--release-id",envelope["packet"]["batch_id"]]
        with redirect_stdout(StringIO()) as buf:
            cli.main(["forms",*args])
        self.assertEqual(json.loads(buf.getvalue())["items"],10)
        self.fill(envelope)
        with redirect_stdout(StringIO()) as buf:
            cli.main(["receive",*args,"--event-id","cli-test"])
        self.assertEqual(json.loads(buf.getvalue())["count"],10)

