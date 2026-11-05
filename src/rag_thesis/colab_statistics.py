"""Pure Colab statistics adapter; callers must verify/freeze reviews before unsealing.

No file reads, GPU calls, keys, or ledger writes. This is NOT an authorization gate.
It preserves frozen metric definitions and labels the actual latency scope.
"""
from rag_thesis.evaluation_statistics import paired_bootstrap

def post_retrieval_statistics(rows, *, repetitions=2000):
    if not rows:
        raise ValueError('paired_four_strategy_rows_required')
    for row in rows:
        if set(row.predictions)!=set('ABCD'):
            raise ValueError('paired_four_strategy_rows_required')
        for p in row.predictions.values():
            if p.timing_ms.get('retrieval') != 0 or isinstance(p.timing_ms.get('retrieval'),bool):
                raise ValueError('frozen_retrieval_unmeasured_zero_required')
    result=paired_bootstrap(rows,seed=45,repetitions=repetitions)
    result.pop('resamples')
    for report in result['point_reports'].values():
        report['metadata']['latency_kind']='post_retrieval_decision_and_generation'
        report['metadata']['retrieval_measured']=False
        report['metadata']['latency_components']=['judge','gate','answer']
        report['metrics']={k:v for k,v in report['metrics'].items() if not k.startswith('evidence.')}
    for obj in [result['metrics'],*result['strategies'].values()]:
        for k in list(obj):
            if k.startswith('evidence.'):del obj[k]
    result['measurement_scope']='free_colab_T4_frozen_top3'
    result['retrieval_zero_interpretation']='not_measured; not zero retrieval cost'
    return result
