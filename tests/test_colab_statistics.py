from dataclasses import replace
import unittest
from test_v23_statistics import paired_rows
from rag_thesis.colab_statistics import post_retrieval_statistics
from rag_thesis.report_v24 import derived_rates,risk_contrasts,human_summary

def fixture():
    return [replace(r,predictions={s:replace(p,timing_ms={'retrieval':0.,'judge':500.,'gate':2.,'answer':1000.}) for s,p in r.predictions.items()}) for r in paired_rows()]
class ColabTests(unittest.TestCase):
    def test_scope_and_gate_overhead(self):
        r=post_retrieval_statistics(fixture(),repetitions=6)
        for p in r['point_reports'].values():
            self.assertEqual(p['metadata']['latency_kind'],'post_retrieval_decision_and_generation')
            self.assertFalse(p['metadata']['retrieval_measured'])
            self.assertEqual(p['metrics']['latency.mean_ms']['value'],1502.)
            self.assertFalse(any(k.startswith('evidence.') for k in p['metrics']))
        self.assertEqual(r['primary_comparison'],'original.char_f1:D-C')
        self.assertNotIn('resamples',r)
    def test_real_retrieval_cannot_be_silently_mixed(self):
        rows=paired_rows()
        with self.assertRaisesRegex(ValueError,'frozen_retrieval'):post_retrieval_statistics(rows,repetitions=2)
    def test_order_invariance(self):
        rows=fixture();self.assertEqual(post_retrieval_statistics(rows,repetitions=12),post_retrieval_statistics(rows[::-1],repetitions=12))
    def test_incomplete_pairs_rejected(self):
        rows=fixture();rows[0]=replace(rows[0],predictions={'A':rows[0].predictions['A']})
        with self.assertRaisesRegex(ValueError,'four_strategy'):post_retrieval_statistics(rows,repetitions=2)
    def test_no_answers_is_na_not_zero(self):
        rows=[{'context':'I','C':('abstain',None),'D':('error',None)}]
        c=derived_rates(rows,'C',[1]);d=derived_rates(rows,'D',[1])
        self.assertIsNone(c['H_per_answer']['value']);self.assertEqual(d['error_rate']['value'],1)
        self.assertIsNone(risk_contrasts(c,d)['H_per_answer'])
    def test_uncertain_bounds_and_d_minus_c_direction(self):
        rows=[{'context':'I','C':('answer','H'),'D':('abstain',None)},{'context':'U','C':('answer','U'),'D':('answer','G')}]
        c=derived_rates(rows,'C',[1,1]);d=derived_rates(rows,'D',[1,1]);diff=risk_contrasts(c,d)
        self.assertEqual(c['H_per_question']['value'],.5);self.assertEqual(c['upper_H_per_question']['value'],1)
        self.assertEqual(diff['H_per_question'],-.5);self.assertEqual(diff['H_per_question_conservative_low'],-1)
    def test_full_2000_synthetic_draws(self):
        r=post_retrieval_statistics(fixture())
        self.assertEqual(r['metrics']['original.char_f1']['valid_repetitions'],2000)
        self.assertEqual(r['metrics']['original.char_f1']['delta_d_minus_c'],.5)
    def test_human60_separate_from_1200(self):
        rows=[{'qid':str(i),'source':'s'+str(i//2),'kind':bool(i%2),'context':['S','I','U'][i%3],'C':('answer','G'),'D':('abstain',None)} for i in range(60)]
        h=human_summary(rows,repetitions=2000)
        self.assertEqual(h['strategy_metrics']['C']['coverage']['denominator'],60)
        self.assertIsNone(h['strategy_metrics']['D']['H_per_answer']['value'])
        self.assertEqual(h['strong_reduction_decision'],'not_evaluable_without_automatic_answer_judge')
