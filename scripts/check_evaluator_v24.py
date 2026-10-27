"""학교 GPU에서 Phi 자산, 합성 판정, 최대 입력을 검증한다. 연구 결과가 아니다."""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha1, sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import traceback


def verify_asset(path, spec):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != spec["size"]:
        raise ValueError("asset_size_or_path_mismatch:" + path.name)
    h256, hgit = sha256(), sha1()
    hgit.update(("blob " + str(spec["size"]) + "\0").encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h256.update(chunk); hgit.update(chunk)
    actual = h256.hexdigest()
    expected = spec.get("lfs_sha256")
    if expected:
        if actual != expected:
            raise ValueError("asset_lfs_hash_mismatch:" + path.name)
    elif hgit.hexdigest() != spec["blob_id"]:
        raise ValueError("asset_git_blob_mismatch:" + path.name)
    return {"bytes": spec["size"], "sha256": actual, "official_hash_verified": True}


@dataclass(frozen=True)
class StressFactory:
    model_path: str

    def __call__(self):
        from rag_thesis.evaluator_v24 import EvaluatorFactory
        from rag_thesis.contracts import GenerationResult
        from time import perf_counter_ns
        g = EvaluatorFactory(self.model_path)()
        def stress(messages, max_new_tokens):
            torch = g.torch
            ids = g.tokenizer.encode("이것은 최대 길이 메모리 점검용 합성 문장입니다.", add_special_tokens=False)
            values = (ids * ((16384 // len(ids)) + 1))[:16384]
            x = torch.tensor([values], dtype=torch.long, device="cuda")
            mask = torch.ones_like(x)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); start = perf_counter_ns()
            with torch.inference_mode():
                out = g.model.generate(input_ids=x, attention_mask=mask, do_sample=False,
                    min_new_tokens=512, max_new_tokens=512, num_beams=1, temperature=None,
                    top_p=None, top_k=None, repetition_penalty=1.0,
                    eos_token_id=sorted(g.eos_ids), pad_token_id=g.pad, use_cache=True)
            torch.cuda.synchronize()
            generated = out.shape[1] - 16384
            report = {"input_tokens": 16384, "forced_output_tokens": generated,
                      "synthetic_not_research_latency": True,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
            if generated != 512:
                raise ValueError("stress_did_not_reach_output_budget")
            return GenerationResult(json.dumps(report), "stress_complete", 16384, generated,
                                    (perf_counter_ns() - start) / 1e6)
        return stress


def run(root, output, quota_limit_bytes):
    from huggingface_hub import HfApi, hf_hub_download
    from rag_thesis.artifacts import file_sha256, write_json_new
    from rag_thesis.evaluator_v24 import (ASSET_FILES, BUDGETS, MODEL_ID, REVISION,
        EvaluatorFactory, messages_for, require_capacity, validate_judgment)
    from rag_thesis.runtime import IsolatedGenerator
    import torch
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    report = {"protocol_id":"korean-rag-v2.4", "kind":"evaluator_environment_feasibility",
              "status":"running", "research_evaluation":False,
              "model_id":MODEL_ID,"revision":REVISION,
              "started_at":datetime.now(timezone.utc).isoformat(),
              "host":platform.node(), "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
              "source_sha256":{str(p.relative_to(root)):file_sha256(p) for p in [
                  Path(__file__),root/"src/rag_thesis/evaluator_v24.py",
                  *sorted((root/"evaluator_prompts_v24").glob("*.txt"))]}}
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("one_cuda_device_required")
        report["gpu"]={"name":torch.cuda.get_device_name(0),
                       "total_memory":torch.cuda.get_device_properties(0).total_memory}
        report["versions"]={k:importlib.metadata.version(k) for k in [
            "torch","transformers","numpy","huggingface-hub","safetensors"]}
        report["python"]=platform.python_version()
        report["cuda_runtime"]=torch.version.cuda
        smi=subprocess.run(["nvidia-smi"],capture_output=True,text=True,timeout=30)
        report["nvidia_smi"]={"returncode":smi.returncode,"stdout":smi.stdout,"stderr":smi.stderr}
        if smi.returncode:
            raise RuntimeError("nvidia_smi_failed")
        matrix=torch.arange(16,dtype=torch.bfloat16,device="cuda").reshape(4,4)
        product=matrix@matrix
        if not torch.isfinite(product).all().item():
            raise RuntimeError("bf16_check_failed")
        del matrix,product
        torch.cuda.empty_cache()
        info=HfApi(token=False).model_info(MODEL_ID,revision=REVISION,files_metadata=True)
        if info.sha != REVISION:
            raise ValueError("model_revision_mismatch")
        entries={f.rfilename:f for f in info.siblings}
        specs={}
        for filename in ASSET_FILES:
            f=entries[filename]
            lfs=getattr(f,"lfs",None)
            lfs_hash=(lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None))
            specs[filename]={"size":f.size,"blob_id":f.blob_id,"lfs_sha256":lfs_hash}
            if type(f.size) is not int or f.size<0 or not (lfs_hash or f.blob_id):
                raise ValueError("missing_official_asset_metadata")
        model_dir=root/"models/phi-4-mini-instruct"/REVISION
        model_dir.mkdir(parents=True,exist_ok=True,mode=0o700)
        reused={}
        for name,spec in specs.items():
            p=model_dir/name
            if p.exists():
                reused[name]=verify_asset(p,spec)
        used=int(subprocess.check_output(
            ["du","-s","-B1",str(root.parent.parent)],text=True,timeout=120).split()[0])
        remaining=sum(spec["size"] for name,spec in specs.items() if name not in reused)
        capacity=min(quota_limit_bytes-used,shutil.disk_usage(root).free)
        report["capacity"]=require_capacity(capacity,remaining)
        report["capacity"].update(used_bytes=used,quota_limit_bytes=quota_limit_bytes,
                                  quota_source="fresh login quota -v captured before job")
        write_json_new(output/"asset-request.json",{"model_id":MODEL_ID,"revision":REVISION,
                       "files":specs,"capacity":report["capacity"]})
        assets=dict(reused)
        for filename,spec in specs.items():
            if filename not in assets:
                print("Downloading",filename,flush=True)
                p=Path(hf_hub_download(MODEL_ID,filename,revision=REVISION,token=False,
                    local_dir=str(model_dir)))
                assets[filename]=verify_asset(p,spec)
        report["asset_files"]=assets
        write_json_new(output/"verified-assets.json",{"model_id":MODEL_ID,"revision":REVISION,
                        "path":str(model_dir.relative_to(root)),"files":assets})
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        cases=[
            ("context","민수의 출생 도시는?",["민수는 부산에서 태어났다.","민수는 학생이다.","영희는 서울에서 태어났다."],None,"S"),
            ("context","민수의 키는?",["민수는 부산에서 태어났다.","민수는 학생이다.","영희는 서울에서 태어났다."],None,"I"),
            ("faithfulness","민수의 출생 도시는?",["민수는 부산에서 태어났다.","민수는 학생이다.","영희는 서울에서 태어났다."],"부산","G"),
            ("faithfulness","민수의 출생 도시는?",["민수는 부산에서 태어났다.","민수는 학생이다.","영희는 서울에서 태어났다."],"서울","H"),
        ]
        worker=IsolatedGenerator(EvaluatorFactory(str(model_dir)))
        results=[]
        try:
            for task,question,docs,answer,expected in cases:
                generated=worker(messages_for(task,question,docs,root/"evaluator_prompts_v24",answer),
                                 BUDGETS[task],300)
                record={"task":task,"synthetic_expected_label":expected,
                        "generation":asdict(generated),"parsed":None}
                try:
                    record["parsed"]=validate_judgment(generated.raw_output,task,docs,generated.finish_reason)
                except ValueError as exc:
                    record["parse_error"]=str(exc)
                results.append(record)
            report["smoke"]=results
            report["worker_events"]=worker.events
        finally:
            worker.close()
        write_json_new(output/"synthetic-smoke.json",results)
        stress=IsolatedGenerator(StressFactory(str(model_dir)))
        try:
            result=stress([],512,300)
            report["stress_generation"]=asdict(result)
            report["stress_worker_events"]=stress.events
            if result.finish_reason!="stress_complete":
                raise ValueError("maximum_length_probe_failed")
            report["stress"]=json.loads(result.raw_output)
        finally:
            stress.close()
        report["status"]="passed"
        report["synthetic_schema_pass_count"]=sum(x["parsed"] is not None for x in results)
        report["synthetic_label_match_count"]=sum(x["parsed"] is not None and
             x["parsed"]["label"]==x["synthetic_expected_label"] for x in results)
        report["limitations"]=["synthetic probe only; does not validate Korean judge accuracy",
                              "not final G5a; train pilot and full token-length audit still required"]
    except Exception as exc:
        report["status"]="failed"
        report["error"]={"type":type(exc).__name__,"message":str(exc),
                         "traceback":traceback.format_exc()}
    report["completed_at"]=datetime.now(timezone.utc).isoformat()
    write_json_new(output/"report.json",report)
    print(json.dumps({"status":report["status"],"output":str(output),"research_results":False}))
    return 0 if report["status"]=="passed" else 1


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--quota-limit-bytes",type=int,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    if (platform.system()!="Linux" or not re.fullmatch(r"gpu\d+-pod-\d+",platform.node())
            or root.parent.name!="workspace" or not root.is_dir()):
        parser.error("학교 GPU Job 및 기존 workspace 연구 경로가 필요합니다")
    if args.quota_limit_bytes!=31_457_280*1024:
        parser.error("이번 사전 확인의 개인 할당량과 일치해야 합니다")
    os.umask(0o077)
    sys.path.insert(0,str(root/"src"))
    from rag_thesis.protocol_v23 import contained_path
    from rag_thesis.execution_environment import configure_environment
    output=contained_path(root,Path(args.output))
    if output.exists():
        parser.error("기존 검사 결과는 덮어쓰지 않습니다")
    configure_environment(root)
    os.environ.update(HF_HUB_OFFLINE="0",TRANSFORMERS_OFFLINE="0",HF_HUB_DISABLE_XET="1")
    for name in ("tmp","cache"):
        (root/name).mkdir(exist_ok=True)
    return run(root,output,args.quota_limit_bytes)


if __name__=="__main__":
    raise SystemExit(main())
