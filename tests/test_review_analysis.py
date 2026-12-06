"""Invented records only; no study questions or human ratings are loaded."""
import copy
import unittest
from rag_thesis import review_analysis as mod

SUBJECTS="abcdefgh"
def rows_for(keys,phase,reviewer,values):
    return [{'phase':phase,'key':k,'reviewer':reviewer,'label':label,'evidence':'합성 검증용 근거'} for k,label in zip(keys,values,strict=True)]
def body(role,payload):
    return {'role':role,'data_kind':'synthetic','state':'frozen','origin_ref':'SYNTHETIC-FIXTURE-ONLY/'+role,**payload}
def fixture():
    actions=[('answer','abstain','answer'),('answer','abstain','answer'),('abstain','abstain','error'),('error','answer','abstain'),
             ('answer','answer','abstain'),('abstain','error','answer'),('abstain','abstain','abstain'),('error','error','error')]
    maps=[('x',None,'x'),('y',None,'z'),(None,None,None),(None,'w',None),('u','u',None),(None,None,'v'),(None,None,None),(None,None,None)]
    questions=[{'key':q,'wave':'first' if j<4 else 'new','stratum':j%4+1,'actions':{'A':'answer',**dict(zip('BCD',actions[j]))}} for j,q in enumerate(SUBJECTS)]
    scopes=[]
    for name,ids in [('first_BCD',SUBJECTS[:4]),('new_BCD',SUBJECTS[4:])]:
        scopes.append({'name':name,'parents':list(ids),'strategies':list('BCD'),'answer_keys':{q:dict(zip('BCD',maps[SUBJECTS.index(q)])) for q in ids}})
    basis=body('basis',{'questions':questions,'answer_scopes':scopes,'independent_targets':{'context':list('abcef'),'answer':list('xyzu')}})
    author=body('author',{'rows':rows_for(SUBJECTS,'context','synthetic-author','SIUSISUI')+rows_for('xyzwuv','answer','synthetic-author','HUGGHU')})
    other=body('independent',{'rows':rows_for('abcef','context','synthetic-peer','SS IIS'.replace(' ',''))+rows_for('xyzu','answer','synthetic-peer','HGHH')})
    # context c author U, independent I. answer y author U, independent G. answer z author G, independent H.
    agreement=body('agreement',{'rows':[
        {'phase':'context','key':'b','state':'unresolved','label':None,'reason':'합성 미합의'},
        {'phase':'context','key':'c','state':'agreed','label':'I','reason':'합성 합의'},
        {'phase':'answer','key':'y','state':'unresolved','label':None,'reason':'합성 미합의'},
        {'phase':'answer','key':'z','state':'agreed','label':'H','reason':'합성 합의'}]})
    return [basis,author,other,agreement]

class ReviewAnalysisTests(unittest.TestCase):
    def calculate(self, objects=None):
        return mod.aggregate_reviews('synthetic',fixture() if objects is None else objects)

    def test_units_consensus_and_two_denominators(self):
        r=self.calculate()
        self.assertEqual((r['context_questions'],r['unique_answer_units']),(8,6))
        self.assertEqual((r['unresolved_context'],r['unresolved_answer']),(1,1))
        author=r['views']['author']['answer_by_scope_and_stratum']['first_BCD']['all']
        final=r['views']['author_with_common_agreement']['answer_by_scope_and_stratum']['first_BCD']['all']
        d=next(x for x in author['strategies'] if x['strategy']=='D')
        self.assertEqual((d['parent_questions'],d['answered_parents'],d['errors']),(4,2,1))
        self.assertEqual((d['unsupported_per_question'],d['unsupported_per_answer']),(.25,.5))
        self.assertEqual(next(x for x in final['strategies'] if x['strategy']=='D')['unsupported_per_answer'],1)
        self.assertEqual(author['unique_cards'],4)

    def test_initial_agreement_is_not_consensus_agreement(self):
        r=self.calculate()['first_ratings_agreement']
        self.assertEqual(r['context']['all']['agree_n'],3)
        self.assertAlmostEqual(r['context']['all']['nominal_kappa'],1/3)
        self.assertEqual(r['answer']['all']['common_units'],4)
        self.assertEqual(r['answer']['all']['distinct_parent_questions'],3)
        self.assertEqual(r['answer']['all']['agree_n'],2)

    def test_zero_denominator_and_unreviewed_peer_scope(self):
        r=self.calculate()['views']
        a=next(x for x in r['author']['answer_by_scope_and_stratum']['first_BCD']['1']['strategies'] if x['strategy']=='C')
        self.assertIsNone(a['unsupported_per_answer'])
        self.assertEqual(a['unsupported_per_question'],0)
        peer=next(x for x in r['independent']['answer_by_scope_and_stratum']['first_BCD']['all']['strategies'] if x['strategy']=='C')
        self.assertIsNone(peer['unsupported_per_question'])

    def test_reject_invalid_human_records(self):
        for case in ('duplicate','missing','same_person','missing_consensus','invalid_label','wrong_card','false_consensus','not_planned','not_frozen','mixed_kind','extra_basis'):
            with self.subTest(case=case):
                a=fixture();basis,author,peer,agreement=a
                if case=='duplicate':author['rows'].append(author['rows'][0])
                if case=='missing':author['rows'].pop()
                if case=='same_person':
                    for row in peer['rows']:row['reviewer']='synthetic-author'
                if case=='missing_consensus':agreement['rows'].pop()
                if case=='invalid_label':peer['rows'][0]['label']='H'
                if case=='wrong_card':basis['answer_scopes'][0]['answer_keys']['b']['D']='x'
                if case=='false_consensus':agreement['rows'].append({'phase':'context','key':'a','state':'agreed','label':'S','reason':'invented'})
                if case=='not_planned':basis['independent_targets']['context'].remove('a')
                if case=='not_frozen':author['state']='draft'
                if case=='mixed_kind':author['data_kind']='observed'
                if case=='extra_basis':a.append(copy.deepcopy(basis))
                with self.assertRaises((ValueError,KeyError)):self.calculate(a)

    def test_single_reviewer_and_degenerate_kappa(self):
        data=fixture()[:2];data[0]['independent_targets']={'context':[],'answer':[]}
        r=self.calculate(data)
        self.assertEqual(set(r['views']),{'author'})
        self.assertIsNone(r['first_ratings_agreement']['context']['all']['nominal_kappa'])
        same={'author':{'context':{'a':'S'}},'independent':{'context':{'a':'S'}}}
        v=mod.agreement_for('context',['a'],same,{}, {'a':'a'})
        self.assertEqual(v['agree_fraction'],1)
        self.assertIsNone(v['nominal_kappa'])

    def test_observed_mode_requires_attestation(self):
        data=fixture()
        for o in data:o['data_kind']='observed'
        with self.assertRaisesRegex(ValueError,'attestation'):mod.aggregate_reviews('observed',data)

if __name__=='__main__':unittest.main()
