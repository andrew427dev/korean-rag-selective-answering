import unittest
from rag_thesis.judge_tasks_v24 import tasks_for


class JudgeTasksTests(unittest.TestCase):
    def setUp(self):
        self.q={'q':{'question':'도시는?'}}
        self.r={'q':{'document_ids':['1','2','3']}}
        self.d={str(i):{'text':str(i)} for i in range(1,4)}
        self.p=[{'query_id':'q','strategy':s,'status':'answer','answer_text':'부산'} for s in 'ABCD']
    def call(self,p):return tasks_for(['q'],self.q,self.r,self.d,p)
    def test_exact_shared_answers_evaluated_once(self):
        ts,mp=self.call(self.p);self.assertEqual(len(ts),2)
        self.assertEqual(len({m['judge_key'] for m in mp}),1)
        self.assertNotIn('strategy',ts[1]);self.assertNotIn('gate_result',ts[1])
    def test_near_duplicate_not_merged(self):
        self.p[0]['answer_text']='부산 ';self.assertEqual(len(self.call(self.p)[0]),3)
    def test_abstain_and_error_do_not_become_judged_uncertainty(self):
        self.p[0]['status']='abstain';self.p[1]['status']='error'
        ts,mp=self.call(self.p);self.assertEqual(len(ts),2)
        self.assertEqual([m['judge_key'] for m in mp[:2]],[None,None])
    def test_missing_duplicate_or_blank_answer_rejected(self):
        for p in [self.p[:-1],self.p+[self.p[0]],[{**self.p[0],'answer_text':''}]+self.p[1:]]:
            with self.assertRaises(ValueError):self.call(p)
