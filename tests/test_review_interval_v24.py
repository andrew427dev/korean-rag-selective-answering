from copy import deepcopy
from datetime import datetime,timezone,timedelta
import unittest
import test_v24_review_report as fixture_module
from rag_thesis.review_interval_v24 import Review,AMEND_ACTION
from rag_thesis.review_v24 import fingerprint

class IntervalTests(unittest.TestCase):
    def setUp(self):
        keys=[f'q{i:02d}' for i in range(60)]
        self.plan={'audit_query_ids':keys,'display_order':keys,'display_ids':{k:f'V-{i+100000}' for i,k in enumerate(keys)},'repeat_display_order':keys[:6],'repeat_display_ids':{k:f'V-{i+200000}' for i,k in enumerate(keys[:6])}}
        self.items=[{'display_id':self.plan['display_ids'][k],'question':'합성 질문?','documents':[{'number':n,'text':f'합성 원문 {n}'} for n in (1,2,3)]} for k in keys]
        pred=[{'query_id':k,'strategy':s,'status':'answer','answer_text':'합성 원문 1'} for k in keys for s in 'CD']
        self.r=Review(self.plan,self.items,'synthetic-method',pred,'synthetic-g6')
        self.fx=fixture_module.ReviewReportTests();self.now=datetime(2020,1,1,tzinfo=timezone.utc)
        self.payload={'old_hours':48,'new_hours':24,'phases':['context','answer'],'reason':'synthetic scheduling decision','user_confirmation':'synthetic approval','source':'synthetic test','parent_method_sha':'synthetic-method','scores_unseen':True}
        self.seq=0
    def request(self,phase):return {'phase':phase,'remaining_minutes':200,'renewed_human_confirmation':False}
    def release(self,phase):
        self.seq+=1
        return self.r.apply('release',self.request(phase),self.now,f'release-{self.seq}')
    def receive(self,packet):
        self.fx.now=self.now
        payload=self.fx.received_payload({'packet':packet,'packet_sha256':fingerprint(packet)})
        self.now=self.fx.now
        return self.r.apply('receive',payload,self.now,f'received-{self.seq}')
    def initial(self,phase='context'):
        for i in range(6):
            self.now+=timedelta(minutes=3);self.receive(self.release(phase))
    def amend(self):return self.r.apply(AMEND_ACTION,self.payload,self.now,'interval-amendment')
    def test_default_48_preserved(self):
        self.initial();self.now+=timedelta(hours=24)
        with self.assertRaisesRegex(ValueError,'48'):self.release('context_repeat')
    def test_exact_24_boundary_and_rows_preserved(self):
        self.initial();before=deepcopy(self.r.received);self.amend()
        edge=max(self.r.latest_completion['context',k] for k in self.plan['repeat_display_order'])+timedelta(hours=24)
        # All selected first six share one completion time in this fixture.
        self.now=edge-timedelta(microseconds=1)
        with self.assertRaisesRegex(ValueError,'24'):self.release('context_repeat')
        self.now=edge;p=self.release('context_repeat');self.assertEqual(len(p['items']),6)
        self.assertEqual(self.r.received,before);self.receive(p)
    def test_no_early_or_repeat_amendment(self):
        with self.assertRaisesRegex(ValueError,'before_repeat'):self.amend()
        self.initial();self.amend()
        with self.assertRaisesRegex(ValueError,'before_repeat'):self.amend()
    def test_changed_scope_or_missing_approval_rejected(self):
        self.initial()
        for key,value in [('new_hours',12),('scores_unseen',False),('parent_method_sha','other'),('phases',['context']),('user_confirmation','')]:
            p=deepcopy(self.payload);p[key]=value
            with self.assertRaises(ValueError):self.r.apply(AMEND_ACTION,p,self.now,'bad')
        self.assertEqual(self.r.repeat_hours,48)
    def test_amendment_after_repeat_release_rejected(self):
        self.initial();self.now+=timedelta(hours=48);self.release('context_repeat')
        with self.assertRaisesRegex(ValueError,'before_repeat'):self.amend()
    def test_answer_has_independent_24_hour_clock(self):
        self.initial();self.amend();self.now+=timedelta(hours=24);self.receive(self.release('context_repeat'))
        req={**self.request('context'),'human_attestation':True,'exposed':False}
        self.r.apply('freeze',req,self.now,'freeze-context')
        self.assertEqual(self.r.frozen['context']['repeat_minimum_hours'],24)
        self.initial('answer');self.now+=timedelta(hours=1)
        with self.assertRaisesRegex(ValueError,'24'):self.release('answer_repeat')
        self.now+=timedelta(hours=23);self.receive(self.release('answer_repeat'))
    def test_amendment_replay_equivalence(self):
        self.initial();other=deepcopy(self.r);self.amend()
        other.apply(AMEND_ACTION,self.payload,self.now,'interval-amendment')
        self.assertEqual(other.interval_amendment,self.r.interval_amendment)
        self.assertEqual(other.received,self.r.received)
    def test_received_repeat_time_checked_again(self):
        self.initial();self.amend();self.now+=timedelta(hours=24);p=self.release('context_repeat')
        # A corrupted release record cannot authorize earlier human timestamps.
        batch=p['batch_id'];phase,_,selected,digest=self.r.releases[batch]
        earlier=max(self.r.latest_completion['context',k] for k,_ in selected)+timedelta(hours=23)
        self.r.releases[batch]=(phase,earlier,selected,digest)
        self.fx.now=earlier
        receipt=self.fx.received_payload({'packet':p,'packet_sha256':fingerprint(p)})
        with self.assertRaisesRegex(ValueError,'repeat_before_24h'):deepcopy(self.r).apply('receive',receipt,self.now,'bad-time')
