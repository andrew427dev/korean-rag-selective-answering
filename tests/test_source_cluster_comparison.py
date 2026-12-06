"""Invented paired outcomes with shared source clusters."""
from types import SimpleNamespace
import unittest
from rag_thesis import source_cluster_comparison as mod

class SourceClusterTests(unittest.TestCase):
    def fixture(self):
        keys=['q1','q2','q3','q4']
        labels={q:{'source_doc_id':src} for q,src in zip(keys,['s1','s1','s2','s3'])}
        states=[('answer','answer'),('answer','abstain'),('error','error'),('abstain','abstain')]
        rows={q:SimpleNamespace(predictions={s:SimpleNamespace(status=st) for s,st in zip('BD',states[i])}) for i,q in enumerate(keys)}
        scores={(q,s):{'em':0.,'char_f1':0.} for q in keys for s in 'BD'}
        return keys,labels,rows,scores
    def test_shared_source_clusters_and_zero_difference(self):
        keys,labels,rows,scores=self.fixture()
        out=mod.boot(keys,labels,rows,scores)
        self.assertEqual((out['questions'],out['clusters'],out['draws']),(4,3,10000))
        self.assertEqual(out['metrics']['em'],{'point':0.,'lower':0.,'upper':0.})
        self.assertEqual(out['metrics']['answer_rate']['point'],.25)
    def test_exact_difference_decomposition(self):
        keys,labels,rows,scores=self.fixture()
        scores['q1','B']={'em':1.,'char_f1':1.}
        scores['q2','B']={'em':1.,'char_f1':1.}
        cross=mod.paired(keys,rows,scores)
        self.assertEqual(sum(r['n'] for r in cross),4)
        self.assertEqual(sum(r['exact_B_minus_D'] for r in cross),2)
        self.assertEqual(next(r for r in cross if r['B']=='answer' and r['D']=='answer')['only_B_exact'],1)

if __name__=='__main__':unittest.main()
