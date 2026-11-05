from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
import unittest
from unittest.mock import Mock
import test_review_interval_v24 as fixtures
from rag_thesis.colab_analysis import assemble_colab_analysis, require_finished_review
from rag_thesis.contracts import Query, Prediction
from rag_thesis.evaluation_contracts import EvaluationRow, OriginalLabel
from rag_thesis.review_v24 import fingerprint


class ColabAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.fx = fixtures.IntervalTests()
        self.fx.setUp()
        self.fx.initial()
        self.fx.amend()
        self.fx.now += timedelta(hours=24)
        self.fx.receive(self.fx.release("context_repeat"))
        self.freeze("context")
        self.fx.initial("answer")
        self.fx.now += timedelta(hours=24)
        self.fx.receive(self.fx.release("answer_repeat"))
        self.freeze("answer")
        self.r = self.fx.r
        keys = self.r.plan["audit_query_ids"] + [f"other{i}" for i in range(1140)]
        self.parent = {"query_ids":keys, "original_types":{q:bool(i%2) for i,q in enumerate(keys)},
                       "source_mapping":{q:f"source{i//2}" for i,q in enumerate(keys)}}
        self.rows=[]
        for q in keys:
            imp=self.parent["original_types"][q]
            preds={s:Prediction(q,s,"synthetic-run","answer","합성 원문 1","","",None,
                   dict(retrieval=0.,judge=0.,gate=2.,answer=10.),
                   dict(judge=0,answer=1),dict(judge=0,answer=1),
                   dict(judge="not_called",answer="eos"),None) for s in "ABCD"}
            self.rows.append(EvaluationRow(Query(q,"합성 질문?",self.parent["source_mapping"][q]),
                             OriginalLabel("validation",imp,() if imp else ("합성 원문 1",)),preds,None))
        self.basis={"g5a_sha256":self.r.g5a_sha,"g6_sha256":self.r.g6_sha,
                    "G5b_digest":fingerprint(self.r.frozen["context"]),
                    "G5c_digest":fingerprint(self.r.frozen["answer"]),
                    "ledger_digest":"synthetic-ledger","run_config_id":"synthetic-run"}
    def freeze(self,p):
        self.fx.r.apply("freeze",{**self.fx.request(p),"human_attestation":True,"exposed":False},self.fx.now,"freeze-"+p)
    def run_analysis(self):
        return assemble_colab_analysis(self.r,self.parent,lambda:self.rows,self.basis,repetitions=2)
    def test_synthetic_4800_join_and_scope(self):
        out=self.run_analysis()
        self.assertEqual(out["counts"],dict(questions=1200,predictions=4800,audited_questions=60))
        self.assertEqual(out["automatic"]["point_reports"]["A"]["metrics"]["latency.mean_ms"]["value"],12)
        self.assertEqual(out["human"]["strategy_metrics"]["C"]["H_per_question"]["denominator"],60)
        self.assertEqual(out["human"]["unique_answers"],60)
        self.assertEqual(out["human"]["repeat"]["context"]["count"],6)
        self.assertEqual(out["human"]["strong_reduction_decision"],"not_evaluable_without_automatic_answer_judge")
    def test_pending_review_never_reads_results(self):
        del self.r.frozen["answer"];loader=Mock()
        with self.assertRaisesRegex(ValueError,"both_frozen"):
            assemble_colab_analysis(self.r,self.parent,loader,self.basis)
        loader.assert_not_called()
    def test_open_batch_blocks_results(self):
        self.r.open_batch="pending";loader=Mock()
        with self.assertRaisesRegex(ValueError,"open_review"):assemble_colab_analysis(self.r,self.parent,loader,self.basis)
        loader.assert_not_called()
    def test_changed_frozen_label_blocks_results(self):
        q=self.r.plan["audit_query_ids"][0];self.r.frozen["context"]["rows"][q]=dict(self.r.frozen["context"]["rows"][q],label="I")
        with self.assertRaisesRegex(ValueError,"frozen_"):require_finished_review(self.r,self.basis)
    def test_changed_amendment_cannot_pass(self):
        self.r.interval_amendment["new_hours"]=12
        with self.assertRaisesRegex(ValueError,"interval_amendment"):require_finished_review(self.r,self.basis)
    def test_changed_run_rejected(self):
        self.basis["run_config_id"]="another"
        with self.assertRaisesRegex(ValueError,"mixed_run"):self.run_analysis()
    def test_duplicate_and_missing_rows_rejected(self):
        self.rows[-1]=self.rows[0]
        with self.assertRaisesRegex(ValueError,"identity"):self.run_analysis()
    def test_changed_original_source_rejected(self):
        q=self.rows[0].query.query_id;self.parent["source_mapping"][q]="another"
        with self.assertRaisesRegex(ValueError,"cluster"):self.run_analysis()
    def test_changed_reviewed_answer_rejected(self):
        row=self.rows[0];p=dict(row.predictions);p["C"]=replace(p["C"],answer_text="different")
        self.rows[0]=replace(row,predictions=p)
        with self.assertRaisesRegex(ValueError,"reviewed_answers"):self.run_analysis()
    def test_incomplete_pair_rejected(self):
        r=self.rows[0];self.rows[0]=replace(r,predictions={"A":r.predictions["A"]})
        with self.assertRaisesRegex(ValueError,"four_strategy"):self.run_analysis()
    def test_time_budget_blocks_result_loading(self):
        self.r.minutes=720;loader=Mock()
        with self.assertRaisesRegex(ValueError,"time_cap"):assemble_colab_analysis(self.r,self.parent,loader,self.basis)
        loader.assert_not_called()
    def test_context_answer_link_rejected(self):
        self.r.frozen["answer"]["g5b_digest"]="another"
        self.basis["G5c_digest"]=fingerprint(self.r.frozen["answer"])
        with self.assertRaisesRegex(ValueError,"answer_context"):require_finished_review(self.r,self.basis)
