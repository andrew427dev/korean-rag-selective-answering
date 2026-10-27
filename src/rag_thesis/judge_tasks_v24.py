"""평가 호출 목록: 원래 정답과 전략 내부 판정을 평가 입력으로 전달하지 않는다."""
from .audit_v24 import answer_key


def tasks_for(ids,queries,retrievals,documents,predictions):
    if len(ids)!=len(set(ids)):
        raise ValueError('duplicate_question')
    expected={(q,s) for q in ids for s in 'ABCD'}
    observed=[(p['query_id'],p['strategy']) for p in predictions]
    if len(set(observed))!=len(observed) or set(observed)!=expected:
        raise ValueError('missing_or_duplicate_prediction_key')
    tasks=[];mapping=[];answers={}
    for qid in sorted(ids):
        ds=retrievals[qid]['document_ids']
        if len(ds)!=3 or len(set(ds))!=3:raise ValueError('invalid_retrieval')
        texts=[documents[d]['text'] for d in ds]
        tasks.append({'key':'context:'+qid,'task':'context','query_id':qid,
                      'question':queries[qid]['question'],'documents':texts,'answer':None})
        for row in sorted((p for p in predictions if p['query_id']==qid),key=lambda p:p['strategy']):
            status=row['status']
            if status not in {'answer','abstain','error'}:raise ValueError('unknown_status')
            key=None
            if status=='answer':
                answer=row['answer_text'];key='faithfulness:'+answer_key(qid,texts,answer)
                if key not in answers:
                    task={'key':key,'task':'faithfulness','query_id':qid,
                        'question':queries[qid]['question'],'documents':texts,'answer':answer}
                    answers[key]=task;tasks.append(task)
            mapping.append({'query_id':qid,'strategy':row['strategy'],'status':status,'judge_key':key})
    return tasks,mapping
