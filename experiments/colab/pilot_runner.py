"""Public train-only FP16 comparison. Run in a new process for each phase."""
import argparse
import base64
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import platform
import signal
import sys
import time
import uuid

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from rag_thesis.contracts import Document, GenerationResult, Query, Retrieval, ScoredDocument
from rag_thesis.strategies import build_messages, run_strategy

ROOT = Path(__file__).resolve().parent
BUNDLE = Path('/content/pilot_bundle.zip')
fingerprint = lambda b: hashlib.sha256(b).hexdigest()
def packed(obj):
    return gzip.compress(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',',':'),allow_nan=False).encode(),mtime=0)

class T4Generator:
    def __init__(self, model_path):
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,trust_remote_code=False,device_map={'':'cuda:0'},dtype=torch.float16,use_safetensors=True,attn_implementation='sdpa').eval()
        eos=self.model.generation_config.eos_token_id
        self.eos={eos} if isinstance(eos,int) else set(eos)
        assert next(self.model.parameters()).dtype==torch.float16
    @torch.inference_mode()
    def __call__(self,messages,max_new_tokens,timeout_s=300):
        torch.cuda.synchronize()
        t=time.perf_counter()
        def alarm(*_): raise TimeoutError('model-call')
        previous=signal.signal(signal.SIGALRM,alarm)
        signal.setitimer(signal.ITIMER_REAL,timeout_s)
        try:
            ids=self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=False,truncation=False)['input_ids'].to('cuda')
            n=ids.shape[1]
            assert 0<n<=16384 and n+max_new_tokens<=self.model.config.max_position_embeddings
            mask=torch.ones((1,n+max_new_tokens),device='cuda',dtype=torch.long)
            positions=torch.arange(n+max_new_tokens,device='cuda').unsqueeze(0)
            cache=None
            for start in range(0,n,512):
                stop=min(n,start+512)
                out=self.model(input_ids=ids[:,start:stop],attention_mask=mask[:,:stop],position_ids=positions[:,start:stop],past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=out.past_key_values
            assert int(cache.get_seq_length())==n
            generated=[]
            for i in range(max_new_tokens):
                logits=out.logits[:,-1,:]
                if not torch.isfinite(logits).all().item(): raise ArithmeticError('nonfinite_logits')
                token=logits.argmax(dim=-1,keepdim=True)
                generated.append(int(token.item()))
                if generated[-1] in self.eos or len(generated)==max_new_tokens: break
                pos=n+i
                out=self.model(input_ids=token,attention_mask=mask[:,:pos+1],position_ids=positions[:,pos:pos+1],past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=out.past_key_values
            raw=self.tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            reason='eos' if generated[-1] in self.eos else 'max_tokens'
            torch.cuda.synchronize()
            return GenerationResult(raw,reason,n,len(generated),(time.perf_counter()-t)*1000,None if reason=='eos' else reason)
        except (TimeoutError,ArithmeticError,torch.OutOfMemoryError) as exc:
            kind='timeout' if isinstance(exc,TimeoutError) else 'runtime_error'
            print('CALL_FAILURE',type(exc).__name__,flush=True)
            return GenerationResult('',kind,None,None,(time.perf_counter()-t)*1000,kind)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,previous)

def execute(args):
    assert 'T4' in torch.cuda.get_device_name(0)
    torch.set_num_threads(3); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.manual_seed(42)
    source=json.loads((ROOT/'inputs.json').read_text())
    tasks=source['tasks']
    cfg=fingerprint(BUNDLE.read_bytes())
    version={'gpu':torch.cuda.get_device_name(0),'python':platform.python_version(),'torch':str(torch.__version__),'transformers':transformers.__version__,'cuda':torch.version.cuda,'dtype':'float16','chunk':512}
    records=[]; history=[]
    if args.resume:
        previous=Path(args.resume).read_bytes()
        assert fingerprint(previous)==args.resume_sha
        state=json.loads(gzip.decompress(previous))
        assert state['bundle']==cfg and state['environment']==version
        records,history=state['rows'],state['sessions']
    before=len(records)
    assert before<args.stop<=len(tasks)==160 and args.stop%20==0
    assert [(r['query_id'],r['strategy']) for r in records]==[(x['query_id'],x['strategy']) for x in tasks[:before]]
    assert all(r['run_config_id']==cfg for r in records)
    queries={}; retrievals={}
    for row in source['questions']:
        qid=row['query']['query_id']; queries[qid]=Query(**row['query'])
        retrievals[qid]=Retrieval(qid,tuple(ScoredDocument(Document(d['id'],d['text']),d['score']) for d in row['docs']),0.0)
    bid=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    run={'process':uuid.uuid4().hex,'vm_boot_hash':fingerprint(bid.encode())[:20],'from':before,'resume_sha':args.resume_sha,'warmups':0}
    history.append(run)
    print('PILOT_START',before,args.stop,run['vm_boot_hash'],flush=True)
    generator=T4Generator('/content/thesis_public_train_pilot/qwen')
    for qid in source['warmup']:
        for stage in ('answer','abstain','sufficiency'):
            out=generator(build_messages(queries[qid],retrievals[qid],stage),32 if stage=='sufficiency' else 64)
            if out.finish_reason in ('runtime_error','timeout'): raise ValueError('warmup failed')
            run['warmups']+=1
    print('PILOT_WARM',run['warmups'],flush=True)
    for task in tasks[before:args.stop]:
        qid,strategy=task['query_id'],task['strategy']
        result=run_strategy(queries[qid],retrievals[qid],strategy,source['tau'],generator,run_config_id=cfg)
        expected=source['token_counts'][qid]
        for slot,stage in [('answer','B' if strategy=='B' else 'A'),('judge','D_gate')]:
            observed=result.input_tokens[slot]
            if observed: assert observed==expected[stage],(qid,slot,observed,expected[stage])
        records.append(asdict(result))
        count=len(records)
        if count%20==0:
            run['through']=count
            run['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
            state={'bundle':cfg,'environment':version,'rows':records,'sessions':history}
            data=packed(state)
            path=Path('/content')/f't4-public-{count:03d}.json.gz'
            path.write_bytes(data)
            print('PILOT_CHECKPOINT',count,fingerprint(data),len(data),flush=True)
    print('PILOT_STOP',len(records),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stop',type=int,required=True);p.add_argument('--resume');p.add_argument('--resume-sha')
    execute(p.parse_args())
