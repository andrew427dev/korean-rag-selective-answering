"""합성 데이터의 실제 검수·보고 진입점 검사. 학교 게이트 발급·GPU 실행은 모의 경계다."""

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from rag_thesis.artifacts import file_sha256, write_bundle, write_json_new
from rag_thesis.audit_v24 import derive_plan, GUIDE
from rag_thesis.final_sampling import plan_final
from rag_thesis.review_store_v24 import ledger_path, reviewed_state
from rag_thesis.review_v24 import validate_answer
from rag_thesis.report_v24 import human_summary
from test_v23_audit import synthetic_inputs


def script(name):
    file = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ReviewReportTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        qs, labels, eligible = synthetic_inputs()
        self.parent = plan_final(qs, labels, eligible)
        write_bundle(
            self.root / "data/prepared/v1", {"queries": qs, "labels": labels}, {}
        )
        parent, plan, items = [
            self.root / p for p in ("parent.json", "audit.json", "items.json")
        ]
        write_json_new(parent, self.parent)
        self.plan = derive_plan(self.parent, file_sha256(parent))
        write_json_new(plan, self.plan)
        self.items = [
            {
                "display_id": self.plan["display_ids"][q],
                "question": "합성 질문?",
                "documents": [
                    {"number": i, "text": f"합성 원문 {i}"} for i in (1, 2, 3)
                ],
            }
            for q in self.plan["display_order"]
        ]
        write_json_new(items, self.items)
        self.a = self.root / "g5a.json"
        self.b = self.root / "g6.json"
        gate = {}
        for key, path in [
            ("parent_plan", parent),
            ("audit_plan", plan),
            ("items", items),
        ]:
            gate[key + "_path"] = path.name
            gate[key + "_sha256"] = file_sha256(path)
        write_json_new(self.a, gate)
        self.gate = gate
        preds = self.root / "prediction-fixture.jsonl"
        with preds.open("w") as out:
            for q in self.parent["query_ids"]:
                for s in "ABCD":
                    status = "answer" if s in "BCD" else "abstain"
                    p = {
                        "query_id": q,
                        "strategy": s,
                        "status": status,
                        "answer_text": "합성 원문 1" if status == "answer" else "",
                        "run_config_id": "fixture",
                        "raw_output": "",
                        "raw_gate_output": "",
                        "gate_result": None,
                        "timing_ms": dict.fromkeys(
                            ["retrieval", "gate", "judge", "answer"], 1.0
                        ),
                        "finish_reason": {"judge": "not_called", "answer": "eos"},
                        "input_tokens": {"judge": 0, "answer": 1},
                        "output_tokens": {"judge": 0, "answer": 1},
                        "error_type": None,
                    }
                    out.write(json.dumps(p) + "\n")
        self.g6 = {
            "g5a_sha256": file_sha256(self.a),
            "predictions_path": preds.name,
            "predictions_sha256": file_sha256(preds),
            "run_config_id": "fixture",
        }
        write_json_new(self.b, self.g6)
        for name, ret in [("load_g5a", gate), ("load_g6", self.g6)]:
            mock = patch("rag_thesis.execution_v24." + name, return_value=ret)
            mock.start()
            self.addCleanup(mock.stop)
        self.now = datetime(2020, 1, 1, tzinfo=timezone.utc)
        self.review = script("review_v24")
        self.serial = 0

    def call(self, action, payload, uid=None, with_g6=False):
        self.serial += 1
        uid = uid or f"batch-{self.serial}"
        req = self.root / "request.json"
        req.write_text(json.dumps(payload, ensure_ascii=False))
        args = [
            action,
            "--root",
            str(self.root),
            "--g5a",
            str(self.a),
            "--event-id",
            uid,
            "--request",
            str(req),
        ]
        if with_g6:
            args += ["--g6", str(self.b)]
        output = StringIO()
        with (
            patch("rag_thesis.review_store_v24.datetime") as clock,
            redirect_stdout(output),
        ):
            clock.now.return_value = self.now
            self.review.main(args)
        return json.loads(output.getvalue())

    def release(self, phase, **kw):
        return self.call(
            "release",
            {
                "phase": phase,
                "remaining_minutes": 60,
                "renewed_human_confirmation": False,
            },
            **kw,
        )

    def received_payload(self, packet):
        self.now += timedelta(minutes=2)
        phase = packet["packet"]["phase"]
        rows = []
        for item in packet["packet"]["items"]:
            row = {
                "display_id": item["display_id"],
                "completed_at": self.now.isoformat(),
                "guide_version": GUIDE,
                "time_basis": "actual",
                "exposed": False,
                "human_attestation": True,
                "note": "",
                "evidence": [{"doc": 1, "quote": "합성 원문 1"}],
            }
            row.update(
                {"label": "S", "reason_code": "direct"}
                if phase.startswith("context")
                else {"label": "G", "subtype": "none", "problematic_claim": ""}
            )
            rows.append(row)
        payload = {
            "batch_id": packet["packet"]["batch_id"],
            "packet_sha256": packet["packet_sha256"],
            "rows": rows,
            "session": {
                "start": (self.now - timedelta(minutes=1)).isoformat(),
                "end": self.now.isoformat(),
                "active_minutes": 1,
            },
        }
        self.bind_source(packet, payload)
        return payload

    def bind_source(self, packet, payload):
        from rag_thesis.notion_review_v24 import blank_page

        labels = {"S": "충분", "I": "불충분", "G": "지지됨"}
        pages = []
        for row, item in zip(payload["rows"], packet["packet"]["items"]):
            fields = {
                "판정": labels[row["label"]],
                "실제 완료 시각": row["completed_at"],
                "시각이 확인된 값인지 추정인지": "추정"
                if row["time_basis"] == "estimated"
                else "실제",
                "근거 지문 번호와 원문 구절": " || ".join(
                    str(e["doc"]) + " | " + e["quote"] for e in row["evidence"]
                ),
            }
            if "reason_code" in row:
                fields["이유"] = {"direct": "직접 근거", "missing": "필요한 정보 없음"}[
                    row["reason_code"]
                ]
            else:
                fields["유형"] = "해당 없음"
            lines = []
            for line in blank_page(item).split("\n"):
                field = (
                    line[2:].split("(")[0].split(":")[0]
                    if line.startswith("- ")
                    else None
                )
                if field in fields:
                    line = line.replace(": 미입력", ": " + fields[field])
                lines.append(line)
            pages.append(
                {
                    "id": "synthetic-" + item["display_id"],
                    "title": item["display_id"],
                    "text": "\n".join(lines),
                }
            )
        confirm = {
            "guide_version": GUIDE,
            "batch_id": payload["batch_id"],
            "exposed": False,
            "human_attestation": True,
            "original_confirmation": "synthetic; never an actual human judgment",
        }
        payload["source_snapshot"] = json.dumps(
            {"pages": pages, "confirmation": confirm, "session": payload["session"]},
            ensure_ascii=False,
        )

    def batch(self, phase):
        with_g6 = phase.startswith("answer")
        packet = self.release(phase, with_g6=with_g6)
        for item in packet["packet"]["items"]:
            self.assertEqual(
                set(item),
                {"display_id", "question", "documents"}
                | ({"answer"} if with_g6 else set()),
            )
        return self.call("receive", self.received_payload(packet), with_g6=with_g6)

    def freeze(self, phase):
        return self.call(
            "freeze",
            {
                "phase": phase,
                "remaining_minutes": 40,
                "renewed_human_confirmation": False,
                "human_attestation": True,
                "exposed": False,
            },
            with_g6=phase == "answer",
        )

    def test_normal_cli_end_to_end_and_two_separate_48_hour_clocks(self):
        for _ in range(6):
            self.assertEqual(self.batch("context")["count"], 10)
        with self.assertRaisesRegex(ValueError, "48_hours"):
            self.release("context_repeat")
        self.now += timedelta(hours=48)
        self.assertEqual(self.batch("context_repeat")["count"], 6)
        self.assertEqual(self.freeze("context")["count"], 60)
        for group in range(6):
            self.assertEqual(self.batch("answer")["count"], 10)
            if group == 0:
                # 같은 답을 합쳐 10문항을 1분 만에 읽은 합성 자료에도 최소 예약을 유지한다.
                state, _, _ = reviewed_state(self.root, self.a, self.b)
                self.assertEqual(state.reserved_minutes(), 50 * 0.5 + 6 * 5 / 6 + 95)
        with self.assertRaisesRegex(ValueError, "48_hours"):
            self.release("answer_repeat", with_g6=True)
        self.now += timedelta(hours=48)
        self.assertEqual(self.batch("answer_repeat")["count"], 6)
        self.assertEqual(self.freeze("answer")["count"], 60)
        # Full 1,200 x 4 linkage; reduce bootstrap draws only inside the synthetic test.
        from rag_thesis.evaluation_statistics import paired_bootstrap

        with (
            patch("rag_thesis.report_v24.require_school_job"),
            patch(
                "rag_thesis.report_v24.paired_bootstrap",
                side_effect=lambda rows: paired_bootstrap(rows, repetitions=2),
            ),
            patch(
                "rag_thesis.report_v24.human_summary",
                side_effect=lambda rows: human_summary(rows, repetitions=12),
            ),
            redirect_stdout(StringIO()),
        ):
            script("report_v24").main(
                [
                    "--root",
                    str(self.root),
                    "--g5a",
                    str(self.a),
                    "--g6",
                    str(self.b),
                    "--destination",
                    "report",
                ]
            )
        dest = self.root / "report"
        manifest = json.loads((dest / "manifest.json").read_text())
        self.assertEqual((manifest["questions"], manifest["predictions"]), (1200, 4800))
        self.assertTrue(
            all(file_sha256(dest / p) == h for p, h in manifest["files_sha256"].items())
        )
        out = json.loads((dest / "human.json").read_text())
        self.assertEqual(out["unique_answers"], 60)
        self.assertEqual(
            out["strategy_metrics"]["D"]["H_per_question"]["denominator"], 60
        )
        self.assertEqual(out["repeat"]["context"]["count"], 6)
        self.assertEqual(out["repeat"]["answer"]["agree"], 6)
        self.assertEqual(
            out["strong_reduction_decision"],
            "not_evaluable_without_automatic_answer_judge",
        )

    def test_rejected_input_retained_retry_idempotent_and_tamper_detected(self):
        p = self.release("context", uid="same")
        self.assertEqual(p, self.release("context", uid="same"))
        payload = self.received_payload(p)
        payload["rows"][0]["evidence"][0]["quote"] = "지문에 없음"
        with self.assertRaisesRegex(
            ValueError, "source_rows_do_not_match|annotation_quote"
        ):
            self.call("receive", payload, uid="rejected")
        with sqlite3.connect(ledger_path(self.root)) as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM rejected").fetchone()[0], 1
            )
        payload["rows"][0]["evidence"][0]["quote"] = "합성 원문 1"
        ok = self.call("receive", payload, uid="fixed")
        self.assertEqual(ok, self.call("receive", payload, uid="fixed"))
        with sqlite3.connect(ledger_path(self.root)) as db:
            db.execute("UPDATE events SET payload='{}' WHERE uid='fixed'")
        with self.assertRaisesRegex(ValueError, "chain_mismatch"):
            reviewed_state(self.root, self.a, None)

    def test_no_answers_and_mixed_original_types_have_correct_denominators(self):
        rows = [
            {
                "qid": f"q{i}",
                "source": f"s{i // 3}",
                "kind": bool(i % 2),
                "context": "U",
                "C": ("abstain", None),
                "D": ("answer", "H" if i < 3 else "U"),
            }
            for i in range(60)
        ]
        r = human_summary(rows, repetitions=20)
        self.assertIsNone(r["strategy_metrics"]["C"]["H_per_answer"]["value"])
        self.assertEqual(r["strategy_metrics"]["D"]["H_per_answer"]["value"], 0.05)
        self.assertEqual(
            r["paired_D_minus_C"]["H_per_question_conservative_high"]["point"], 1.0
        )
        self.assertEqual(r["paired_D_minus_C"]["H_per_answer"]["valid_repetitions"], 0)

    def test_budgets_and_exposure_prevent_release_or_freeze(self):
        with self.assertRaisesRegex(ValueError, "budget_stop"):
            self.call(
                "release",
                {
                    "phase": "context",
                    "remaining_minutes": 721,
                    "renewed_human_confirmation": True,
                },
            )
        with self.assertRaisesRegex(ValueError, "previous_stage"):
            self.release("answer", with_g6=True)
        with self.assertRaisesRegex(ValueError, "incomplete_stage"):
            self.freeze("context")

    def test_exposure_persists_even_if_a_later_submission_clears_its_flag(self):
        packet = self.release("context")
        data = self.received_payload(packet)
        data["rows"][0]["exposed"] = True
        with self.assertRaisesRegex(ValueError, "source_rows_do_not_match|blinding"):
            self.call("receive", data)
        data["rows"][0]["exposed"] = False
        with self.assertRaisesRegex(ValueError, "recorded_exposure"):
            self.call("receive", data)

    def test_notion_adapter_preserves_a_realistic_bound_source_and_blanks_stay_blank(
        self,
    ):
        from rag_thesis.notion_review_v24 import blank_page, notion_receipt

        packet = self.release("context")
        session = self.received_payload(packet)["session"]
        pages = []
        for item in packet["packet"]["items"]:
            form = blank_page(item)
            for k, value in [
                ("판정", "충분"),
                ("이유", "직접 근거"),
                ("근거 지문 번호와 원문 구절", "1 | 합성 원문 1"),
                ("실제 완료 시각", "2020-01-01 09:02"),
                ("시각이 확인된 값인지 추정인지", "실제"),
            ]:
                form = "\n".join(
                    line.replace(": 미입력", ": " + value)
                    if line.startswith("- " + k + "(")
                    else line
                    for line in form.split("\n")
                )
            pages.append(
                {
                    "title": item["display_id"],
                    "id": item["display_id"] + "-test-page",
                    "text": form,
                }
            )
        att = {
            "batch_id": packet["packet"]["batch_id"],
            "guide_version": GUIDE,
            "original_confirmation": "synthetic",
            "human_attestation": True,
            "exposed": False,
        }
        receipt = notion_receipt(packet, pages, session, att)
        self.assertEqual(self.call("receive", receipt)["count"], 10)
        pages[0]["text"] = pages[0]["text"].replace(": 충분\n", ": 미입력\n")
        with self.assertRaisesRegex(ValueError, "explicit_choice"):
            notion_receipt(packet, pages, session, att)
        pages[0]["text"] = pages[0]["text"].replace("합성 질문?", "다른 질문?")
        with self.assertRaisesRegex(ValueError, "changed"):
            notion_receipt(packet, pages, session, att)

    def test_repeat_disagreement_requires_human_resolution_and_freeze_is_immutable(
        self,
    ):
        for _ in range(6):
            self.batch("context")
        self.now += timedelta(hours=48)
        pack = self.release("context_repeat")
        data = self.received_payload(pack)
        data["rows"][0].update(label="I", reason_code="missing", evidence=[])
        self.bind_source(pack, data)
        self.call("receive", data)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            self.freeze("context")
        rid = data["rows"][0]["display_id"]
        q = next(k for k, v in self.plan["repeat_display_ids"].items() if v == rid)
        fid = self.plan["display_ids"][q]
        self.now += timedelta(minutes=2)
        correction = {
            **data["rows"][0],
            "display_id": fid,
            "completed_at": self.now.isoformat(),
        }
        resolution = {
            "phase": "context",
            "display_id": fid,
            "row": correction,
            "reason": "합성 정정 사유",
            "session": {
                "start": (self.now - timedelta(minutes=1)).isoformat(),
                "end": self.now.isoformat(),
                "active_minutes": 1,
            },
        }
        resolution["source_snapshot"] = json.dumps(
            {
                **resolution,
                "human_attestation": True,
                "exposed": False,
                "original_confirmation": "synthetic source",
            },
            ensure_ascii=False,
        )
        self.call("resolve", resolution)
        self.freeze("context")
        state, _, _ = reviewed_state(self.root, self.a, None)
        self.assertEqual(state.frozen["context"]["rows"][q]["label"], "I")
        self.assertEqual(state.received["context", q]["label"], "S")
        with self.assertRaisesRegex(ValueError, "phase_frozen"):
            self.release("context")

    def test_source_rejects_contradictory_exposure_even_when_transcribed_rows_look_valid(
        self,
    ):
        packet = self.release("context")
        request = self.received_payload(packet)
        source = json.loads(request["source_snapshot"])
        source["confirmation"]["exposed"] = True
        source["confirmation"]["human_attestation"] = False
        request["source_snapshot"] = json.dumps(source)
        with self.assertRaises(ValueError):
            self.call("receive", request)
        request = self.received_payload(packet)
        with self.assertRaisesRegex(ValueError, "recorded_exposure"):
            self.call("receive", request)

    def test_remaining_zero_cannot_release_ten_questions_after_719_minutes(self):
        self.now += timedelta(days=1)
        self.call(
            "time",
            {
                "kind": "guidance",
                "source_snapshot": "synthetic actual-time confirmation",
                "session": {
                    "start": (self.now - timedelta(minutes=719)).isoformat(),
                    "end": self.now.isoformat(),
                    "active_minutes": 719,
                },
            },
        )
        with self.assertRaisesRegex(ValueError, "budget_stop"):
            self.call(
                "release",
                {
                    "phase": "context",
                    "remaining_minutes": 0,
                    "renewed_human_confirmation": True,
                },
            )

    def test_answer_session_forecast_uses_unique_questions_and_reserves_repeats(self):
        # 60문항이 각각 서로 다른 두 답변을 제공하되 검수 소요의 단위는 질문이다.
        preds = self.root / self.g6["predictions_path"]
        rows = [json.loads(line) for line in preds.read_text().splitlines()]
        for row in rows:
            if row["strategy"] == "D":
                row["answer_text"] = "다른 합성 답변"
        preds.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.g6["predictions_sha256"] = file_sha256(preds)
        for _ in range(6):
            self.batch("context")
        self.now += timedelta(hours=48)
        self.batch("context_repeat")
        self.freeze("context")
        first = self.release("answer", with_g6=True)
        self.assertEqual(len(first["packet"]["items"]), 20)
        self.now += timedelta(minutes=80)
        response = self.received_payload(first)
        response["session"].update(start=(self.now - timedelta(minutes=80)).isoformat(),
                                   active_minutes=80)
        self.bind_source(first, response)
        self.call("receive", response, with_g6=True)
        second = self.release("answer", with_g6=True)
        budget = second["packet"]["time_budget"]
        self.assertEqual(budget["reserved_minutes"], (50 + 6) * 8 + 20 + 15 + 60)
        self.assertTrue(budget["notify_over_8h"])
        # 다시 10문항이 오래 걸리면, 낮은 수동 전망으로 다음 묶음을 열지 않는다.
        self.now += timedelta(minutes=200)
        response = self.received_payload(second)
        response["session"].update(start=(self.now - timedelta(minutes=200)).isoformat(),
                                   active_minutes=200)
        self.bind_source(second, response)
        self.call("receive", response, with_g6=True)
        with self.assertRaisesRegex(ValueError, "budget_stop_or_reconsult"):
            self.call("release", {"phase": "answer", "remaining_minutes": 0,
                                  "renewed_human_confirmation": True}, with_g6=True)

    def test_repeat_warning_accounts_for_questions_and_labels_separately(self):
        from types import SimpleNamespace
        from rag_thesis.report_v24 import repeat_summary

        ids = [f"a{i}" for i in range(12)]
        received = {}
        cd = {}
        for i, aid in enumerate(ids):
            received["answer", aid] = {"label": "G"}
            received["answer_repeat", aid] = {"label": "G" if i < 5 else "H"}
            cd[f"q{i // 2}", "CD"[i % 2]] = ("answer", aid)
        review = SimpleNamespace(
            frozen={"answer": {"first_repeat_counts": {"G": {"G": 5, "H": 7}}}},
            cd=cd,
            decks={"answer_repeat": [(a, {}) for a in ids]},
            received=received,
        )
        out = repeat_summary(review, "answer")
        self.assertEqual((out["questions"], out["count"], out["agree"]), (6, 12, 5))
        self.assertTrue(out["warning"])

    def test_second_batch_cannot_reuse_a_first_batch_page_with_renamed_title(self):
        a = self.release("context")
        first = self.received_payload(a)
        self.call("receive", first)
        b = self.release("context")
        second = self.received_payload(b)
        old = json.loads(first["source_snapshot"])["pages"][0]["id"]
        snapshot = json.loads(second["source_snapshot"])
        snapshot["pages"][0]["id"] = old
        second["source_snapshot"] = json.dumps(snapshot)
        with self.assertRaisesRegex(ValueError, "page_reused"):
            self.call("receive", second)
        with self.assertRaisesRegex(ValueError, "recorded_exposure"):
            self.call("receive", self.received_payload(b))

    def test_claim_quotes_and_contradiction_without_evidence_rejected(self):
        item = {
            "display_id": "V-1",
            "answer": "부산입니다.",
            "documents": [{"text": "서울"}] * 3,
        }
        row = {
            "display_id": "V-1",
            "guide_version": GUIDE,
            "time_basis": "actual",
            "human_attestation": True,
            "exposed": False,
            "label": "H",
            "note": "모순",
            "subtype": "contradiction",
            "problematic_claim": "부산",
            "evidence": [],
            "completed_at": self.now.isoformat(),
        }
        with self.assertRaisesRegex(ValueError, "quote_required"):
            validate_answer(row, item, self.now)
        with self.assertRaisesRegex(ValueError, "match_answer"):
            validate_answer({**row, "problematic_claim": "없는 말"}, item, self.now)
