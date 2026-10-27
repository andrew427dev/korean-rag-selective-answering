"""기존 train40만 사용한 평가기 예비. 사람 표지·본 평가 결과를 만들지 않는다."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys


def pilot(root,output,preflight,prompt_set):
    from rag_thesis.artifacts import file_sha256,read_bundle,write_json_new
    from rag_thesis.evaluator_v24 import (MODEL_ID,REVISION,BUDGETS,INPUT_LIMIT,
        EvaluatorFactory,messages_for,validate_judgment)
    from rag_thesis.judge_tasks_v24 import tasks_for
    from rag_thesis.protocol_v23 import verify_protocol_inputs,contained_path
    from rag_thesis.runtime import IsolatedGenerator
    from transformers import AutoTokenizer
    import numpy as np
    pre=json.loads((preflight/'report.json').read_text())
    if pre['status']!='passed' or pre['revision']!=REVISION:raise ValueError('model_runtime_preflight_required')
    approval=root/'diagnostics/v23-after-G4b-approval.json'
    a=json.loads(approval.read_text())
    verified=verify_protocol_inputs(root,tuple(contained_path(root,Path(x['path'])) for x in a['required_prerequisites']),approval)
    if 'G4b' not in verified['verified_gate_ids']:raise ValueError('G4b_required')
    g3=json.loads((root/'diagnostics/G3-gate-20261005.json').read_text())
    for name in ['runs/pilot-v2/manifest.json','runs/pilot-v2/predictions.jsonl']:
        if file_sha256(root/name)!=g3['evidence_sha256'][name]:raise ValueError('pilot_input_changed')
    prepared,_=read_bundle(root/'data/prepared/v1');retrieved,_=read_bundle(root/'data/retrieval/v2')
    q={x['query_id']:x for x in prepared['queries']};d={x['doc_id']:x for x in prepared['corpus']}
    r={x['query_id']:x for x in retrieved['retrievals']};lab={x['query_id']:x for x in prepared['labels']}
    ids=json.loads((root/'runs/pilot-v2/manifest.json').read_text())['plan']['query_ids']
    if len(ids)!=40 or any(lab[x]['split']!='train' for x in ids):raise ValueError('train40_required')
    predictions=[json.loads(x) for x in (root/'runs/pilot-v2/predictions.jsonl').read_text().splitlines()]
    tasks,mapping=tasks_for(ids,q,r,d,predictions)
    model_dir=root/'models/phi-4-mini-instruct'/REVISION
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
    output.mkdir(parents=True,exist_ok=False,mode=0o700)
    snapshot=output/'source-snapshot';snapshot.mkdir()
    source_paths=[Path(__file__),root/'src/rag_thesis/evaluator_v24.py',root/'src/rag_thesis/judge_tasks_v24.py',
                  root/'src/rag_thesis/audit_v24.py',*sorted(prompt_set.glob('*.txt'))]
    source_hash={str(p.relative_to(root)):file_sha256(p) for p in source_paths}
    for p in source_paths:
        dest=snapshot/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    prompts=snapshot/prompt_set.relative_to(root)
    write_json_new(output/'input-manifest.json',{'protocol_id':'korean-rag-v2.4','model_id':MODEL_ID,
        'revision':REVISION,'source_sha256':source_hash,'preflight_sha256':file_sha256(preflight/'report.json'),
        'pilot_prediction_sha256':file_sha256(root/'runs/pilot-v2/predictions.jsonl'),
        'tasks':tasks,'mapping':mapping,'human_labels_used':False})
    # 최종 질문 문맥 전부를 새 tokenizer로 검사. 미래 답변은 생성 뒤 별도 검사한다.
    final=json.loads((root/'data/annotations/final-v23-v1/private/plan.json').read_text())['query_ids']
    lengths=[]
    for qid in sorted(set(ids+final)):
        texts=[d[doc]['text'] for doc in r[qid]['document_ids']]
        msgs=messages_for('context',q[qid]['question'],texts,prompts)
        n=len(tokenizer.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True))
        lengths.append({'query_id':qid,'task':'context','input_tokens':n})
    for t in tasks:
        if t['task']=='faithfulness':
            msgs=messages_for(t['task'],t['question'],t['documents'],prompts,t['answer'])
            n=len(tokenizer.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True))
            lengths.append({'query_id':t['query_id'],'task':t['task'],'key':t['key'],'input_tokens':n})
    write_json_new(output/'token-lengths.json',lengths)
    if any(x['input_tokens']>INPUT_LIMIT for x in lengths):raise ValueError('full_document_length_exceeds_limit')
    worker=IsolatedGenerator(EvaluatorFactory(str(model_dir)));rows=[]
    try:
        synthetic=[]
        docs=['민수는 부산에서 태어났다.','민수는 학생이다.','영희는 서울에서 태어났다.']
        for task,question,answer,label in [('context','민수의 출생 도시는?',None,'S'),
                ('context','민수의 키는?',None,'I'),('faithfulness','민수의 출생 도시는?','부산','G'),
                ('faithfulness','민수의 출생 도시는?','서울','H')]:
            generated=worker(messages_for(task,question,docs,prompts,answer),BUDGETS[task],300)
            record={'task':task,'expected':label,'generation':asdict(generated),'parsed':None}
            try:record['parsed']=validate_judgment(generated.raw_output,task,docs,generated.finish_reason,answer)
            except ValueError as exc:record['parse_error']=str(exc)
            synthetic.append(record)
        write_json_new(output/'synthetic-smoke.json',synthetic)
        with (output/'judgments.jsonl').open('x') as f:
            for task in tasks:
                generated=worker(messages_for(task['task'],task['question'],task['documents'],prompts,task['answer']),BUDGETS[task['task']],300)
                row={'key':task['key'],'task':task['task'],'generation':asdict(generated),'judgment':None,'judge_error':None}
                try:row['judgment']=validate_judgment(generated.raw_output,task['task'],task['documents'],generated.finish_reason,task['answer'])
                except ValueError as exc:row['judge_error']=str(exc)
                rows.append(row);f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
                print(json.dumps({'completed':len(rows),'total':len(tasks),'technical_errors':sum(x['judge_error'] is not None for x in rows)}),flush=True)
    finally:
        worker.close();write_json_new(output/'worker-events.json',worker.events)
    if any(file_sha256(root/name)!=sha for name,sha in source_hash.items()):raise ValueError('source_changed_during_pilot')
    groups={}
    for task in BUDGETS:
        selected=[x for x in rows if x['task']==task];times=[x['generation']['elapsed_ms'] for x in selected]
        errors=sum(x['judge_error'] is not None for x in selected)
        groups[task]={'calls':len(selected),'errors':errors,'error_rate':errors/len(selected),
                      'p50_ms':float(np.percentile(times,50)),'p95_ms':float(np.percentile(times,95))}
    smoke_pass=all(x['parsed'] is not None and x['parsed']['label']==x['expected'] for x in synthetic)
    passed=smoke_pass and all(x['error_rate']<=.02 for x in groups.values())
    result={'protocol_id':'korean-rag-v2.4','completed_at':datetime.now(timezone.utc).isoformat(),
        'status':'technical_pass' if passed else 'technical_fail','G5a_passed':False,
        'pilot_questions':40,'groups':groups,'synthetic_smoke_passed':smoke_pass,'max_input_tokens':max(x['input_tokens'] for x in lengths),
        'context_questions_token_checked':len(set(ids+final)),
        'future_final_answers_token_checked':False,'human_semantic_accuracy_validated':False,
        'judgments_sha256':file_sha256(output/'judgments.jsonl'),
        'limitations':['판정 형식/원문 인용의 기술 검사이며 의미 정확도 검증이 아님',
                       '본 평가 생성 답변은 아직 없으며 실제 답변 입력길이 검사는 생성 뒤 필요',
                       'G5a 전체 코드/동결 검증을 대신하지 않음']}
    write_json_new(output/'report.json',result);print(json.dumps(result,ensure_ascii=False))
    return 0 if passed else 2


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',required=True);p.add_argument('--preflight',required=True)
    p.add_argument('--prompt-set',required=True)
    a=p.parse_args();root=a.root.resolve()
    if platform.system()!='Linux' or not re.fullmatch(r'gpu\d+-pod-\d+',platform.node()) or root.parent.name!='workspace':
        p.error('학교 GPU Job이 필요합니다')
    os.umask(0o077);sys.path.insert(0,str(root/'src'))
    from rag_thesis.execution_environment import configure_environment
    from rag_thesis.protocol_v23 import contained_path
    configure_environment(root)
    return pilot(root,contained_path(root,Path(a.output)),contained_path(root,Path(a.preflight)),contained_path(root,Path(a.prompt_set)))


if __name__=='__main__':raise SystemExit(main())
