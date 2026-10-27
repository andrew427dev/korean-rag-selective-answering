"""결과를 보지 않는 60건 파생 표집과 눈가림 자료. 원래 100건은 보존한다."""
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np

from .artifacts import file_sha256, write_json_new
from .final_sampling import validate_final_plan

PROTOCOL = "korean-rag-v2.4"
GUIDE = "v2.4-20261027"
SEEDS = {"sample":49,"context_repeat":50,"context_order":51,
         "context_repeat_order":52,"answer_order":53,"human_statistics":54,
         "answer_repeat":55,"cases":56}


def stratified(ids, types, n, seed):
    chosen=[]
    for index, kind in enumerate((False, True)):
        population=sorted(q for q in ids if types[q] is kind)
        if len(population)<n:
            raise ValueError("insufficient_sampling_stratum")
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,index])))
        chosen.extend(rng.choice(population,size=n,replace=False).tolist())
    return sorted(chosen)


def presentation(ids, seed, forbidden=()):
    rng=np.random.Generator(np.random.PCG64(seed))
    order=rng.permutation(sorted(ids)).tolist()
    used=set(forbidden); mapping={}
    for qid in order:
        while True:
            candidate=f"V-{int(rng.integers(100000,1000000))}"
            if candidate not in used:
                break
        mapping[qid]=candidate;used.add(candidate)
    return order,mapping


def derive_plan(parent, parent_sha256):
    validate_final_plan(parent)
    if parent.get("sampling_seeds")!={"final":42,"audit":43,"repeat":44}:
        raise ValueError("parent_sampling_seeds_changed")
    if parent.get("rng")!="NumPy_PCG64" or parent.get("numpy_version")!=np.__version__:
        raise ValueError("parent_rng_environment_changed")
    if len(parent_sha256)!=64 or any(c not in "0123456789abcdef" for c in parent_sha256):
        raise ValueError("parent_hash_required")
    audit=stratified(parent["audit_query_ids"],parent["original_types"],30,49)
    repeats=stratified(audit,parent["original_types"],3,50)
    order,display=presentation(audit,51)
    repeat_order,repeat_display=presentation(repeats,52,display.values())
    return {"protocol_id":PROTOCOL,"schema_version":1,"guide_version":GUIDE,
        "parent_plan_sha256":parent_sha256,"numpy_version":np.__version__,
        "rng":"NumPy_PCG64","seeds":SEEDS.copy(),
        "selection_rule":"sorted_GUID_then_SeedSequence([seed,type_index]);False=0,True=1",
        "outputs_observed_at_sampling":False,"audit_query_ids":audit,
        "repeat_query_ids":repeats,"display_order":order,"display_ids":display,
        "repeat_display_order":repeat_order,"repeat_display_ids":repeat_display}


def validate_plan(plan,parent,parent_sha256):
    if plan!=derive_plan(parent,parent_sha256):
        raise ValueError("derived_plan_or_rng_replay_mismatch")


def make_items(plan,queries,retrievals,documents):
    """허용된 표시 필드만 반환한다. 정답·점수·원래 ID는 포함하지 않는다."""
    items=[]
    for qid in plan["display_order"]:
        query=queries[qid];hit=retrievals[qid]
        if query["query_id"]!=qid or hit["query_id"]!=qid:
            raise ValueError("identity_mismatch")
        ids=hit["document_ids"]
        if len(ids)!=3 or len(set(ids))!=3:
            raise ValueError("three_unique_documents_required")
        texts=[documents[d]["text"] for d in ids]
        if any(not isinstance(t,str) or not t.strip() for t in texts):
            raise ValueError("full_documents_required")
        items.append({"display_id":plan["display_ids"][qid],"question":query["question"],
                      "documents":[{"number":i,"text":text} for i,text in enumerate(texts,1)]})
    return items


def timestamp(value,now=None):
    try:t=datetime.fromisoformat(value.replace("Z","+00:00"))
    except (ValueError,TypeError,AttributeError) as exc:raise ValueError("invalid_timestamp") from exc
    if t.tzinfo is None or t>(now or datetime.now(timezone.utc)):
        raise ValueError("timezone_or_future_timestamp")
    return t


def repeat_ready(first_completed_at,now=None):
    current=now or datetime.now(timezone.utc)
    return current-timestamp(first_completed_at,current)>=timedelta(hours=48)


def validate_context_label(row,item,now=None):
    expected={"display_id","label","reason_code","evidence","note","completed_at",
              "time_basis","guide_version","human_attestation","exposed"}
    if set(row)!=expected or row["display_id"]!=item["display_id"] or row["guide_version"]!=GUIDE:
        raise ValueError("annotation_identity_or_version")
    if row["human_attestation"] is not True or row["exposed"] is not False:
        raise ValueError("human_attestation_or_blinding_required")
    codes={"S":{"direct","multiple","other"},"I":{"missing","entity_relation","time","conflict","other"},"U":{"unclear","other"}}
    if not isinstance(row["label"],str) or row["label"] not in codes or not isinstance(row["reason_code"],str) or row["reason_code"] not in codes[row["label"]]:
        raise ValueError("annotation_label_reason")
    if row["time_basis"] not in {"actual","user_confirmed_retrospective","estimated"}:
        raise ValueError("completion_time_basis_required")
    timestamp(row["completed_at"],now)
    if not isinstance(row["note"],str) or ((row["label"]=="U" or row["reason_code"]=="other") and not row["note"].strip()):
        raise ValueError("uncertainty_reason_required")
    quotes=row["evidence"]
    if not isinstance(quotes,list) or (row["label"]=="S" and not quotes):
        raise ValueError("sufficient_evidence_required")
    for e in quotes:
        if (not isinstance(e,dict) or set(e)!={"doc","quote"} or type(e["doc"]) is not int
                or not 1<=e["doc"]<=3 or not isinstance(e["quote"],str) or not e["quote"].strip()
                or e["quote"] not in item["documents"][e["doc"]-1]["text"]):
            raise ValueError("annotation_quote_not_in_document")
    return row


def budget(actual_minutes,remaining_minutes):
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in (actual_minutes,remaining_minutes)):
        raise ValueError("invalid_active_time")
    total=actual_minutes+remaining_minutes
    return {"actual_minutes":actual_minutes,"forecast_total_minutes":total,
            "notify_over_8h":total>480,"reconsult":actual_minutes>=600 or total>720,
            "hard_stop":actual_minutes>=720 or total>720}


def answer_key(query_id,documents,raw_answer):
    """검수만 정확히 중복 제거. 정규화/유사도/타문항 병합을 하지 않는다."""
    if not isinstance(raw_answer,str) or not raw_answer.strip():raise ValueError("answer_required")
    return sha256(json.dumps([query_id,documents,raw_answer],ensure_ascii=False,
        separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()


def export_staged(output,items,plan,parent_sha256,input_hashes):
    output=Path(output);output.mkdir(parents=True,exist_ok=False,mode=0o700)
    (output/"private").mkdir(mode=0o700)
    (output/"review").mkdir(mode=0o700)
    write_json_new(output/"private/plan.json",plan)
    write_json_new(output/"review/items.json",items)
    write_json_new(output/"review/first10.json",items[:10])
    manifest={"protocol_id":PROTOCOL,"guide_version":GUIDE,"status":"staged_not_released",
        "parent_plan_sha256":parent_sha256,"input_manifest_sha256":input_hashes,
        "unique_contexts":60,"context_repeats":6,"human_labels":0,
        "files_sha256":{str(p.relative_to(output)):file_sha256(p) for p in sorted(output.rglob("*.json"))}}
    write_json_new(output/"manifest.json",manifest)
    return manifest
