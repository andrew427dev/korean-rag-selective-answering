"""Generate in memory. Persist and export only signed, recipient-encrypted groups."""
import argparse,base64,hashlib,json,os,secrets,signal,sys,time,uuid
from dataclasses import asdict
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from envelope import *
from pilot_runner import T4Generator,torch,transformers
from rag_thesis.contracts import Query,Retrieval,Document,ScoredDocument
from rag_thesis.strategies import run_strategy,build_messages

def main():
 root=Path(__file__).parent; inst=json.loads((root/'intent.json').read_text()); material=(root/'inputs.json').read_bytes()
 assert sha(material)==inst['input_sha'] and sha((root/'recipient-public.pem').read_bytes())==inst['recipient']
 for name,digest in inst['code'].items():assert sha((root/name).read_bytes())==digest
 assert sha((root/'threshold.lock.json').read_bytes())==inst['threshold_sha']
 threshold=json.loads((root/'threshold.lock.json').read_bytes())['selection']['tau']
 assert threshold==inst['tau'] and torch.cuda.get_device_name(0)=='Tesla T4' and str(torch.__version__)==inst['torch'] and transformers.__version__==inst['transformers']
 data=json.loads(material);tasks=data['tasks'];assert len(tasks)==inst['count'] and len({(x['query_id'],x['strategy']) for x in tasks})==len(tasks)
 pub=serialization.load_pem_public_key((root/'recipient-public.pem').read_bytes()); secret=Ed25519PrivateKey.generate()
 vk=secret.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw).hex()
 cfg=sha((root/'intent.json').read_bytes()); start=int(sys.argv[1]);last=sys.argv[2];end=int(sys.argv[3])
 assert start%20==end%20==0 and 0<=start<end<=len(tasks)
 print('SESSION_PIN',cfg,start,last,vk,flush=True)
 torch.set_num_threads(3);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(42)
 gen=T4Generator('/content/thesis_public_train_pilot/qwen'); qs={}; rs={}
 for row in data['questions']:
  q=Query(**row['query']);qs[q.query_id]=q;rs[q.query_id]=Retrieval(q.query_id,tuple(ScoredDocument(Document(d['id'],d['text']),d['score']) for d in row['docs']),0)
 for qid in data['warmup']:
  for stage in ('answer','abstain','sufficiency'):
   w=gen(build_messages(qs[qid],rs[qid],stage),32 if stage=='sufficiency' else 64)
   if w.finish_reason in ('runtime_error','timeout'):raise RuntimeError('preflight warmup failed')
 rows=[]
 for i in range(start,end):
  t=tasks[i]; qid=t['query_id']; strategy=t['strategy'];r=run_strategy(qs[qid],rs[qid],strategy,threshold,gen,run_config_id=cfg)
  for k,ref in [('judge','D_gate'),('answer','B' if strategy=='B' else 'A')]:
   if r.input_tokens[k]:assert r.input_tokens[k]==data['token_counts'][qid][ref]
  rows.append(asdict(r))
  if len(rows)==20:
   meta=dict(config=cfg,first=i-18,last=i+1,parent=last,signer=vk);cipher=seal(pub,meta,rows)
   raw=pack(dict(cipher=base64.b64encode(cipher).decode(),sig=secret.sign(cipher).hex()))
   last=sha(raw);cp=Path('/content')/('sealed-'+cfg[:12]+'-'+str(i+1)+'.json')
   with cp.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
   print('SEALED_GROUP',i+1,last,base64.b64encode(raw).decode(),flush=True)
   rows=[]
 print('SEALED_DONE',end,flush=True)
if __name__=='__main__':main()
