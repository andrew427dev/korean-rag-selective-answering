"""별도 root의 새 예비 → 방법 동결 → 4,800 종료 → 검수 입력을 합성 자료로 검증한다."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import shutil
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from rag_thesis import (
    execution_v24 as ex,
    fresh_basis_v24 as basis,
    fresh_runtime_v24 as runtime,
)
from rag_thesis.artifacts import file_sha256, write_json_new
from rag_thesis.review_store_v24 import read_inputs
from test_v24_execution import SyntheticExecution


SOURCE = Path(__file__).resolve().parents[1]


class FreshFinal:
    def __init__(self, case):
        from rag_thesis import fresh_pilot_v24 as pilot
        from test_v23_audit import synthetic_inputs
        from test_v24_fresh_pilot import FreshPilotFixture

        self.fx = fx = SyntheticExecution(case)
        historical = fx.root
        self.root = fx.root = root = historical.with_name(
            "korean-rag-thesis-fresh-fixture"
        )
        root.mkdir()
        self.pilot_file = pilot.FRESH_PILOT
        self.pilot_dir = pilot.PILOT_DIR
        # 기존 공개 코드와 연구 기준만 별도 실행으로 전송하는 과정을 재현한다.
        # 실제 실험 게이트·비공개 자료 없이 선별 Git 사본에서도 실행해야 한다.
        tested_file = "src/rag_thesis/strategies.py"
        candidates = sorted(
            str(p.relative_to(SOURCE))
            for p in (SOURCE / "src/rag_thesis").glob("*.py")
            if str(p.relative_to(SOURCE)) != tested_file
        )
        fixed_code = set([tested_file] + candidates[:32])
        for p in ex.REQUIRED_METHOD_FILES | basis.REQUIRED_NEW | fixed_code:
            dest = root / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / p, dest)
        for p in (
            "recovery-history/design-v24.md",
            "recovery-history/annotation-guide-v24.md",
            "runs/evaluator-pilot-v24-r2/report.json",
            ex.THRESHOLD,
        ):
            dest = root / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(historical / p, dest)
        calibration_evidence = {
            p: file_sha256(root / p) for p in fixed_code | {ex.THRESHOLD}
        }
        fx.save(
            basis.G4B_RECORD,
            {
                "gate_id": "G4b",
                "status": "passed",
                "evidence_sha256": calibration_evidence,
            },
        )
        fx.stack.enter_context(
            patch.dict(
                basis.FIXED, {basis.G4B_RECORD: file_sha256(root / basis.G4B_RECORD)}
            )
        )
        upstream = FreshPilotFixture(root, validation=synthetic_inputs())
        fx.stack.enter_context(upstream.pin())
        self.proof = upstream.publish()
        fx.inputs = runtime.load_runtime_inputs(root)
        fx.stack.enter_context(
            patch.object(ex, "school_checks", side_effect=self.checks)
        )
        self.real_measure, self.real_generator = (
            runtime.measure_retrieval,
            runtime.make_generator,
        )
        fx.stack.enter_context(
            patch.object(runtime, "measure_retrieval", side_effect=fx.measure)
        )
        fx.stack.enter_context(patch.object(runtime, "make_generator", return_value=fx))

    def checks(self, root, directory, *, fresh):
        assert fresh
        result = self.fx.checks(root, directory)
        modules, minimum = ex._regression_requirements(True)
        log = directory / "tests.log"
        log.write_text(
            "test_v24_fresh_pilot\ntest_v24_fresh_execution\n"
            + log.read_text().replace("Ran 271 tests", f"Ran {minimum} tests")
        )
        result.update(test_count=minimum, required_case_modules=modules)
        return result


def finish_synthetic_review(root):
    from rag_thesis.report_v24 import write_report, human_summary
    from rag_thesis.evaluation_statistics import paired_bootstrap
    from test_v24_review_report import ReviewReportTests, script

    form = ReviewReportTests()
    form.root, form.a, form.b = root, root / ex.G5A, root / ex.G6
    form.serial, form.now, form.review = (
        0,
        datetime.now(timezone.utc),
        script("review_v24"),
    )
    before = read_inputs(root, form.a)
    after = read_inputs(root, form.a, form.b)

    def scenario_payload(packet):
        payload = ReviewReportTests.received_payload(form, packet)
        for row, item in zip(payload["rows"], packet["packet"]["items"], strict=True):
            row["evidence"][0]["quote"] = item["documents"][0]["text"]
        form.bind_source(packet, payload)
        return payload

    form.received_payload = scenario_payload
    # 입력은 진짜 두 게이트로 한 번 읽었다. 합성 검수의 수십 차례 저장에서만 4,800파일 재읽기를 생략한다.
    with patch(
        "rag_thesis.review_store_v24.read_inputs",
        side_effect=lambda root, g5a, g6: deepcopy(after if g6 is not None else before),
    ):
        for phase in ("context", "answer"):
            for _ in range(6):
                form.batch(phase)
            form.now += timedelta(hours=48)
            form.batch(phase + "_repeat")
            form.freeze(phase)
    # 보고서 진입점은 여기서 실제 G5a/G6/원시 저널과 전체 원장 및 두 동결 사본을 독립 재검증한다.
    # 합성표의 통계 반복 횟수만 줄인다. 실험 분모·대응·원장/게이트 재조회와 표 출력은 동일하다.
    with (
        patch("rag_thesis.review_store_v24.datetime") as clock,
        patch(
            "rag_thesis.report_v24.paired_bootstrap",
            side_effect=lambda rows: paired_bootstrap(rows, repetitions=2),
        ),
        patch(
            "rag_thesis.report_v24.human_summary",
            side_effect=lambda rows: human_summary(rows, repetitions=12),
        ),
    ):
        clock.now.return_value = form.now
        return write_report(root, form.a, form.b, root / "synthetic-report")


class FreshExecutionTests(unittest.TestCase):
    def test_current_pilot_freezes_current_private_files_runs_and_opens_review(self):
        f = FreshFinal(self)
        root, fx = f.root, f.fx
        self.assertEqual(fx.command("freeze-fresh")["gate"], "G5a")
        gate = ex.load_g5a(root, ex.G5A)
        self.assertEqual(gate["execution_mode"], "independent_fresh_v24")
        self.assertNotEqual(gate["parent_plan_sha256"], ex.PINS[ex.PARENT])
        self.assertNotEqual(gate["audit_plan_sha256"], ex.PINS[ex.SAMPLE])
        self.assertEqual(gate["items_sha256"], ex.PINS[ex.ITEMS])
        self.assertEqual(gate["fresh_pilot_sha256"], file_sha256(root / f.pilot_file))
        self.assertFalse((root / "runs/pilot-v2").exists())
        stage = (root / ex.ITEMS).read_bytes()
        review, _ = read_inputs(root, ex.G5A)
        self.assertEqual(len(review.plan["audit_query_ids"]), 60)
        self.assertEqual(len(review.plan["repeat_query_ids"]), 6)
        self.assertEqual(fx.command("run")["terminal_count"], 4800)
        self.assertEqual(fx.command("verify")["gate"], "G6")
        self.assertEqual((root / ex.ITEMS).read_bytes(), stage)
        self.assertEqual(fx.command("freeze-fresh")["gate"], "G5a")
        with self.assertRaisesRegex(ValueError, "other_mode"):
            fx.command("freeze")
        summary = finish_synthetic_review(root)
        self.assertEqual(
            (summary["questions"], summary["audited"], summary["predictions"]),
            (1200, 60, 4800),
        )
        self.assertEqual(summary["gate_id"], "G7-results")
        self.assertEqual(summary["basis"]["g6_sha256"], file_sha256(root / ex.G6))
        self.assertEqual(
            summary["basis"]["run_config_id"],
            json.loads((root / ex.G6).read_text())["run_config_id"],
        )
        for report_file, expected in summary["files_sha256"].items():
            self.assertEqual(
                file_sha256(root / "synthetic-report" / report_file), expected
            )
        original = (root / f.pilot_file).read_bytes()
        (root / f.pilot_file).write_bytes(original + b"\n")
        with self.assertRaises(ValueError):
            fx.command("verify")

    def test_gpu_boundary_uses_current_pilot_warmups_and_resumes_only_its_measurements(
        self,
    ):
        f = FreshFinal(self)
        inputs = f.fx.inputs
        ids = inputs["warmup_ids"]
        destination = f.root / "measurement-fixture"
        torch = MagicMock()
        torch.cuda.memory_allocated.return_value = 0
        torch.cuda.max_memory_allocated.return_value = 10
        torch.cuda.max_memory_reserved.return_value = 11
        bge = MagicMock()
        bge.encode.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
        cos = np.array([0.8, 0.7, 0.6], dtype=np.float32)
        vectors = np.stack([cos, np.sqrt(1.0 - cos * cos)], axis=1).astype(np.float32)
        with (
            patch.object(runtime, "_frozen_vectors", return_value=vectors),
            patch.object(runtime, "_load_bge", return_value=(torch, bge)) as load_model,
        ):
            measured = f.real_measure(f.root, ids, ids, destination)
            self.assertEqual(bge.encode.call_count, 2 * len(ids))
            cached = f.real_measure(f.root, ids, ids, destination)
            self.assertEqual(cached, measured)
            self.assertEqual(load_model.call_count, 1)
        worker = f.real_generator(
            f.root, {q: inputs["queries"][q] for q in ids}, cached, f.root / "events"
        )
        self.assertIsNone(worker.process)
        self.assertEqual(len(worker.factory.warmups), 15)
        self.assertEqual({r["query_id"] for r in worker.factory.warmups}, set(ids))
        changed = json.loads((destination / (ids[0] + ".json")).read_text())
        changed["scores"][0] = 0.1
        (destination / (ids[0] + ".json")).write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "measurement_changed"):
            f.real_measure(f.root, ids, ids, destination)

    def test_current_manifest_bindings_or_changed_60_text_rejected_before_freeze(self):
        f = FreshFinal(self)
        # 60개 지문이 달라져도 파일 내부 체크섬이 맞는 경우 고정 원문의 별도 핀이 거부한다.
        with patch.dict(ex.PINS, {ex.ITEMS: "0" * 64}):
            with self.assertRaisesRegex(ValueError, "ranked_documents_changed"):
                f.fx.command("freeze-fresh")
        self.assertFalse((f.root / ex.PARENT).exists())
        with patch.dict(ex.PINS, {ex.PARENT: "f" * 64}):
            with self.assertRaisesRegex(ValueError, "fixed_1200_parent"):
                f.fx.command("freeze-fresh")
        self.assertFalse((f.root / ex.G5A).exists())
        self.assertFalse((f.root / ex.RUN).exists())

    def test_mixed_partial_package_and_changed_calibration_code_cannot_be_promoted(
        self,
    ):
        f = FreshFinal(self)
        wrong = f.root / ex.SAMPLE
        wrong.parent.mkdir(parents=True)
        write_json_new(wrong, {"not": "the fixed 60"})
        with self.assertRaisesRegex(ValueError, "evidence_hash_mismatch"):
            f.fx.command("freeze-fresh")
        self.assertEqual(json.loads(wrong.read_text()), {"not": "the fixed 60"})
        self.assertFalse((f.root / ex.G5A).exists())
        wrong.unlink()
        f.fx.command("freeze-fresh")
        fixed = f.root / "src/rag_thesis/strategies.py"
        fixed.write_bytes(fixed.read_bytes() + b"# injected")
        with self.assertRaisesRegex(ValueError, "evidence_hash_mismatch"):
            f.fx.command("run")
        self.assertFalse((f.root / ex.RUN).exists())


if __name__ == "__main__":
    unittest.main()
