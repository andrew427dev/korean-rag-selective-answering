"""Synthetic records for the frozen study-shaped resampling design."""
import unittest
import numpy as np
from rag_thesis import post_feedback_statistics as mod

class PostFeedbackStatisticsTests(unittest.TestCase):
    def make(self,n):
        keys=[f'q{i:03d}' for i in range(n)]
        labels={q:{'source_doc_id':f's{i:03d}','is_impossible':i%2==1} for i,q in enumerate(keys)}
        cells={q:i%4+1 for i,q in enumerate(keys)}
        return keys,labels,cells

    def test_initial_type_weights_preserve_half_each(self):
        keys,labels,cells=self.make(60)
        weights=mod.weights(keys,labels,cells,True)
        mask=np.array([labels[q]['is_impossible'] for q in keys])
        np.testing.assert_allclose(weights[:,mask].sum(axis=1),.5)
        np.testing.assert_allclose(weights[:,~mask].sum(axis=1),.5)

    def test_extension_draws_preserve_six_per_search_group(self):
        keys,labels,cells=self.make(24)
        weights=mod.weights(keys,labels,cells,False)
        for g in range(1,5):
            np.testing.assert_array_equal(weights[:,[cells[q]==g for q in keys]].sum(axis=1),6)

    def test_paired_identical_strategies_have_zero_difference(self):
        keys,labels,cells=self.make(24)
        mapping={q:('H' if i%3==0 else 'G') for i,q in enumerate(keys)}
        scope={'parents':keys,'strategies':list('BCD'),'answer_keys':{q:{s:q for s in 'BCD'} for q in keys}}
        result=mod.bootstrap(scope,mapping,labels,cells,'extension')
        self.assertEqual(len(result),4)
        for r in result:
            self.assertEqual((r['point'],r['lower'],r['upper']),(0,0,0))
            self.assertEqual((r['valid'],r['zero_denominator']),(2000,0))

    def test_sparse_responses_exclude_zero_denominator_draws(self):
        keys,labels,cells=self.make(24)
        mapping={q:'G' for q in keys}
        scope={'parents':keys,'strategies':list('BCD'),'answer_keys':{q:{s:(q if s!='C' or i==0 else None) for s in 'BCD'} for i,q in enumerate(keys)}}
        result=mod.bootstrap(scope,mapping,labels,cells,'extension')
        sparse=next(x for x in result if x['pair']=='D-C' and x['denominator']=='answered')
        self.assertGreater(sparse['zero_denominator'],0)
        self.assertEqual(sparse['valid']+sparse['zero_denominator'],2000)
        self.assertEqual(sparse['point'],0)

if __name__=='__main__':unittest.main()
