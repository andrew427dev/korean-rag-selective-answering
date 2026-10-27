from copy import deepcopy
from datetime import datetime,timezone,timedelta
import json
import tempfile
from pathlib import Path
import unittest

from rag_thesis.audit_v24 import (derive_plan,validate_plan,make_items,validate_context_label,
    repeat_ready,budget,answer_key,export_staged,GUIDE)
from rag_thesis.final_sampling import plan_final
from test_v23_audit import synthetic_inputs


class AuditV24Tests(unittest.TestCase):
    def setUp(self):
        self.parent=plan_final(*synthetic_inputs())
        self.plan=derive_plan(self.parent,'a'*64)
        self.item={'display_id':'V-123456','question':'어디?','documents':[
            {'number':1,'text':'민수는 부산에서 태어났다.'},{'number':2,'text':'서울'},
            {'number':3,'text':'대전'}]}
        self.now=datetime(2026,10,27,12,tzinfo=timezone.utc)
        self.row={'display_id':'V-123456','label':'S','reason_code':'direct',
            'evidence':[{'doc':1,'quote':'부산'}],'note':'','completed_at':'2026-10-25T12:00:00+00:00',
            'time_basis':'actual','guide_version':GUIDE,'human_attestation':True,'exposed':False}

    def test_balanced_nested_reproducible_and_display_blind(self):
        validate_plan(self.plan,self.parent,'a'*64)
        for key,n in [('audit_query_ids',60),('repeat_query_ids',6)]:
            ids=self.plan[key];self.assertEqual(len(set(ids)),n)
            self.assertEqual(sum(self.parent['original_types'][x] for x in ids),n//2)
        self.assertLessEqual(set(self.plan['audit_query_ids']),set(self.parent['audit_query_ids']))
        self.assertTrue(set(self.plan['display_ids'].values()).isdisjoint(self.plan['repeat_display_ids'].values()))

    def test_mutated_seed_order_parent_or_membership_rejected(self):
        for mutate in [lambda p:p['seeds'].update(sample=50),lambda p:p['display_order'].reverse(),
                       lambda p:p.update(parent_plan_sha256='b'*64),
                       lambda p:p['audit_query_ids'].__setitem__(0,p['audit_query_ids'][1])]:
            p=deepcopy(self.plan);mutate(p)
            with self.assertRaises(ValueError):validate_plan(p,self.parent,'a'*64)

    def test_export_is_allowlist_and_preserves_full_text_order(self):
        queries={q:{'query_id':q,'question':'어디?','source_doc_id':'secret'} for q in self.plan['audit_query_ids']}
        hits={q:{'query_id':q,'document_ids':['d2','d0','d1'],'scores':[.9,.8,.7]} for q in queries}
        docs={f'd{i}':{'text':f'원문 {i}\n전체 문단'} for i in range(3)}
        items=make_items(self.plan,queries,hits,docs)
        self.assertEqual(set(items[0]),{'display_id','question','documents'})
        self.assertEqual([d['text'] for d in items[0]['documents']],[docs[x]['text'] for x in ['d2','d0','d1']])
        text=json.dumps(items)
        for forbidden in ['secret','source_doc_id','scores','query_id','synthetic-']:self.assertNotIn(forbidden,text)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'out';m=export_staged(p,items,self.plan,'a'*64,{'prepared':'b'*64})
            self.assertEqual(m['status'],'staged_not_released')
            self.assertEqual(len(json.loads((p/'review/first10.json').read_text())),10)
            with self.assertRaises(FileExistsError):export_staged(p,items,self.plan,'a'*64,{})

    def test_empty_fake_wrong_version_exposed_or_future_label_rejected(self):
        validate_context_label(self.row,self.item,self.now)
        changes=[{'evidence':[]},{'evidence':[{'doc':1,'quote':'인천'}]},
                 {'guide_version':'v2.3'},{'exposed':True},{'human_attestation':False},
                 {'completed_at':'2099-01-01T00:00:00+00:00'}]
        for delta in changes:
            with self.subTest(delta=delta),self.assertRaises(ValueError):
                validate_context_label({**self.row,**delta},self.item,self.now)

    def test_exact_48h_and_distinct_stage_clock(self):
        self.assertTrue(repeat_ready(self.row['completed_at'],self.now))
        self.assertFalse(repeat_ready((self.now-timedelta(hours=47,minutes=59)).isoformat(),self.now))
        self.assertFalse(repeat_ready((self.now-timedelta(hours=1)).isoformat(),self.now))

    def test_other_reason_needs_human_note_and_bad_types_are_rejected(self):
        row={**self.row,'reason_code':'other'}
        with self.assertRaises(ValueError):validate_context_label(row,self.item,self.now)
        validate_context_label({**row,'note':'기타로 선택한 실제 이유'},self.item,self.now)
        with self.assertRaises(ValueError):validate_context_label({**row,'label':[]},self.item,self.now)

    def test_budget_reconsult_and_hard_stop_and_invalid_time(self):
        self.assertTrue(budget(601,10)['reconsult']);self.assertFalse(budget(601,10)['hard_stop'])
        self.assertTrue(budget(700,21)['hard_stop']);self.assertTrue(budget(720,0)['hard_stop'])
        for value in [-1,float('nan'),True]:
            with self.assertRaises(ValueError):budget(value,20)

    def test_dedup_exact_only_and_document_order_and_question_sensitive(self):
        a=answer_key('q',['문서1','문서2'],'부산')
        self.assertEqual(a,answer_key('q',['문서1','문서2'],'부산'))
        for q,ds,ans in [('q',['문서1','문서2'],'부산 '),('other',['문서1','문서2'],'부산'),
                         ('q',['문서2','문서1'],'부산'),('q',['문서1','문서2'],'부산입니다')]:
            self.assertNotEqual(a,answer_key(q,ds,ans))


if __name__=='__main__':unittest.main()
