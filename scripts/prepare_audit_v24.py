"""학교 Job: 원본 동결 증거와 표집 재현 후 60건/첫10건을 준비한다. 배포는 별도다."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import sys


def prepare(root, output):
    from rag_thesis.artifacts import read_bundle,file_sha256,write_json_new
    from rag_thesis.audit_v24 import derive_plan,validate_plan,make_items,export_staged
    from rag_thesis.final_sampling import plan_final
    from rag_thesis.protocol_v23 import verify_protocol_inputs,contained_path
    approval_path=root/'diagnostics/v23-after-G4b-approval.json'
    approval=json.loads(approval_path.read_text())
    verified=verify_protocol_inputs(root,tuple(contained_path(root,Path(x['path']))
        for x in approval['required_prerequisites']),approval_path)
    if 'G4b' not in verified['verified_gate_ids']:
        raise ValueError('existing_G4b_required')
    auth=json.loads((root/'diagnostics/v24-implementation-approval.json').read_text())
    if (auth.get('protocol_id')!='korean-rag-v2.4' or auth.get('implementation_approved') is not True
            or not auth.get('user_statement')):
        raise ValueError('v24_authorization_required')
    parent_path=root/'data/annotations/final-v23-v1/private/plan.json'
    parent=json.loads(parent_path.read_text())
    locations={'prepared':root/'data/prepared/v1','retrieved':root/'data/retrieval/v2'}
    hashes={k:file_sha256(p/'manifest.json') for k,p in locations.items()}
    if hashes!=parent['input_sha256']:
        raise ValueError('parent_input_hash_changed')
    g2=json.loads((root/'diagnostics/G2-gate-v2-20261005.json').read_text())
    if any(g2['evidence_sha256'].get(str((p/'manifest.json').relative_to(root)))!=hashes[k]
           for k,p in locations.items()):raise ValueError('G2_manifest_mismatch')
    prepared,_=read_bundle(locations['prepared']); retrieved,_=read_bundle(locations['retrieved'])
    labels={x['query_id']:x for x in prepared['labels']}
    eligible=[x for x in retrieved['eligible_ids'] if labels[x['query_id']]['split']=='validation']
    replay=plan_final(prepared['queries'],prepared['labels'],eligible)
    if any(parent.get(k)!=v for k,v in replay.items()):
        raise ValueError('parent_1200_100_rng_replay_changed')
    parent_hash=file_sha256(parent_path)
    plan=derive_plan(parent,parent_hash);validate_plan(plan,parent,parent_hash)
    qmap={x['query_id']:x for x in prepared['queries']}
    rmap={x['query_id']:x for x in retrieved['retrievals']}
    dmap={x['doc_id']:x for x in prepared['corpus']}
    if any(len(a)!=len(b) for a,b in [(qmap,prepared['queries']),
            (rmap,retrieved['retrievals']),(dmap,prepared['corpus'])]):
        raise ValueError('duplicate_input_identity')
    items=make_items(plan,qmap,rmap,dmap)
    result=export_staged(output,items,plan,parent_hash,hashes)
    # 두 번째 경로로 60질문/180지문/순위를 원문과 대조한다.
    checked=json.loads((output/'review/items.json').read_text())
    for qid,item in zip(plan['display_order'],checked):
        assert item['question']==qmap[qid]['question']
        assert [d['text'] for d in item['documents']]==[dmap[d]['text'] for d in rmap[qid]['document_ids']]
    evidence={'completed_at':datetime.now(timezone.utc).isoformat(),
        'protocol_id':'korean-rag-v2.4','status':'staged_not_released','human_labels':0,
        'parent_rng_replay':True,'questions_verified':60,'documents_verified':180,
        'sample_type_counts':[30,30],'repeat_type_counts':[3,3],
        'verified_old_gates':verified['verified_gate_ids'],
        'manifest_sha256':file_sha256(output/'manifest.json'),
        'source_sha256':{str(p.relative_to(root)):file_sha256(p) for p in [Path(__file__),
             root/'src/rag_thesis/audit_v24.py',root/'diagnostics/v24-implementation-approval.json']}}
    write_json_new(output/'verification.json',evidence)
    return evidence


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',required=True);a=p.parse_args();root=a.root.resolve()
    if platform.system()!='Linux' or not re.fullmatch(r'gpu\d+-pod-\d+',platform.node()) or root.parent.name!='workspace':
        p.error('학교 GPU Job과 workspace 안의 경로가 필요합니다')
    os.umask(0o077)
    sys.path.insert(0,str(root/'src'))
    from rag_thesis.protocol_v23 import contained_path
    from rag_thesis.execution_environment import configure_environment
    configure_environment(root)
    print(json.dumps(prepare(root,contained_path(root,Path(a.output))),ensure_ascii=False))


if __name__=='__main__':main()
