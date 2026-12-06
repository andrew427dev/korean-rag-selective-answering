"""Frozen B-minus-D source-cluster comparison used for the 447-question subset.

Pure extraction; no data or key loading. Callers provide verified question IDs,
labels[q]['source_doc_id'], rows[q].predictions[s].status, and original-reference
scores[q,s]['em'/'char_f1']. Input records are intentionally not distributed.
No 50:50 label reweighting is used in this originally-answerable subset.
"""
from collections import Counter, defaultdict
import itertools
import math
import numpy as np
DRAWS=10000
SEED=45
STATES=('answer','abstain','error')
def ordered_grid():
    return itertools.product(STATES,repeat=2)

def paired(qs,rows,scores):
    parts=defaultdict(list)
    for q in qs:
        parts[tuple(rows[q].predictions[s].status for s in 'BD')].append(q)
    out=[]
    for b,d in ordered_grid():
        items=parts[b,d];n=len(items)
        ems={s:sum(int(scores[q,s]['em']) for q in items) for s in 'BD'}
        concordance=Counter((int(scores[q,'B']['em']),int(scores[q,'D']['em'])) for q in items)
        fs={s:math.fsum(scores[q,s]['char_f1'] for q in items) for s in 'BD'}
        out.append({'B':b,'D':d,'n':n,'B_exact':ems['B'],'D_exact':ems['D'],'exact_B_minus_D':ems['B']-ems['D'],'B_char_F1':fs['B']/n if n else None,'D_char_F1':fs['D']/n if n else None,'both_exact':concordance[1,1],'only_B_exact':concordance[1,0],'only_D_exact':concordance[0,1],'neither_exact':concordance[0,0]})
    assert sum(c['n'] for c in out)==len(qs)
    return out

def boot(qs,labels,rows,scores):
    groups=sorted({labels[q]['source_doc_id'] for q in qs})
    group_id={v:i for i,v in enumerate(groups)}
    gids=np.array([group_id[labels[q]['source_doc_id']] for q in qs])
    names=('em','char_f1','answer_rate')
    x=np.asarray([[scores[q,'B']['em']-scores[q,'D']['em'],scores[q,'B']['char_f1']-scores[q,'D']['char_f1'],int(rows[q].predictions['B'].status=='answer')-int(rows[q].predictions['D'].status=='answer')] for q in qs])
    n=np.bincount(gids); xx=np.column_stack([np.bincount(gids,weights=y) for y in x.T])
    rng=np.random.Generator(np.random.PCG64(SEED)); draws=[]
    for _ in range(DRAWS//100):
        # Repeated source documents retain all questions and the B/D pairing.
        picks=rng.integers(0,len(groups),size=(100,len(groups)))
        draws.append(xx[picks].sum(axis=1)/n[picks].sum(axis=1)[:,None])
    vals=np.concatenate(draws);assert len(vals)==DRAWS
    ci=np.percentile(vals,[2.5,97.5],axis=0)
    return {'estimand':'B_minus_D','stratum':'answerable_and_source_hit','questions':len(qs),'clusters':len(groups),'seed':SEED,'draws':DRAWS,'rng':'NumPy PCG64','numpy':np.__version__,'interval':'linear percentile 2.5/97.5; paired source-document cluster resampling; no 50:50 reweighting','metrics':{name:{'point':float(x[:,i].mean()),'lower':float(ci[0,i]),'upper':float(ci[1,i])} for i,name in enumerate(names)}}

