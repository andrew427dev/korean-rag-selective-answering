"""v2.4의 평가 전용 경계. 생성기/D의 표지나 정답을 입력받지 않는다."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter_ns

from .contracts import GenerationResult
from .runtime import detect_finish_reason

PROTOCOL_ID = "korean-rag-v2.4"
MODEL_ID = "microsoft/Phi-4-mini-instruct"
REVISION = "cfbefacb99257ffa30c83adab238a50856ac3083"
BUDGETS = {"context": 256, "faithfulness": 512}
INPUT_LIMIT = 16384
RESERVE_BYTES = 3_000_000_000
ASSET_FILES = (
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "merges.txt", "vocab.json", "LICENSE", "NOTICE.md",
)


def quota_available(raw):
    """quota -v의 KiB 블록. 공유 파일시스템 여유를 개인 한도로 대체하지 않는다."""
    rows = []
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) >= 6 and all(re.fullmatch(r"\d+\*?", x) for x in fields[:3]):
            used, soft, hard = [int(x.rstrip("*")) for x in fields[:3]]
            if hard <= 0 or (soft and soft > hard):
                raise ValueError("quota_limit_not_bounded")
            rows.append(max(0, min(x for x in (soft, hard) if x > 0) - used) * 1024)
    if len(rows) != 1:
        raise ValueError("personal_quota_ambiguous")
    return rows[0]


def require_capacity(available, download_bytes):
    if type(available) is not int or type(download_bytes) is not int or download_bytes < 0:
        raise ValueError("invalid_capacity")
    if available < download_bytes + RESERVE_BYTES:
        raise ValueError("insufficient_personal_quota")
    return {"available_bytes": available, "missing_asset_bytes": download_bytes,
            "reserved_bytes": RESERVE_BYTES}


def input_payload(task, question, documents, answer=None):
    if task not in BUDGETS or not isinstance(question, str) or not question.strip():
        raise ValueError("invalid_evaluator_input")
    if (not isinstance(documents, list) or len(documents) != 3
            or any(not isinstance(x, str) or not x.strip() for x in documents)):
        raise ValueError("three_full_documents_required")
    payload = {"question": question, "documents": [
        {"doc": i, "text": text} for i, text in enumerate(documents, 1)]}
    if task == "faithfulness":
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("substantive_answer_required")
        payload["answer"] = answer
    elif answer is not None:
        raise ValueError("context_judge_must_not_see_answer")
    return payload


def messages_for(task, question, documents, prompt_dir, answer=None):
    payload = input_payload(task, question, documents, answer)
    directory = Path(prompt_dir)
    system = (directory / "evaluator_system.txt").read_text(encoding="utf-8")
    instruction = (directory / (task + ".txt")).read_text(encoding="utf-8")
    content=instruction+"\n\nINPUT_JSON\n"+json.dumps(payload,ensure_ascii=False,allow_nan=False)
    closing=directory/"closing.txt"
    if closing.exists():
        content+="\nEND_INPUT_JSON\n"+closing.read_text(encoding="utf-8")
    return [{"role":"system","content":system},{"role":"user","content":content}]


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def validate_judgment(raw, task, documents, finish_reason="eos", answer=None):
    if finish_reason != "eos" or task not in BUDGETS:
        raise ValueError("judge_generation_not_complete")
    if not isinstance(raw, str):
        raise ValueError("raw_text_required")
    try:
        row = json.loads(raw, object_pairs_hook=unique_object)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("judge_invalid_json") from exc
    keys = ({"label", "reason_code", "evidence", "short_reason"} if task == "context"
            else {"label", "subtype", "problematic_claim", "evidence", "short_reason"})
    if not isinstance(row, dict) or set(row) != keys:
        raise ValueError("judge_schema_mismatch")
    labels = {"S", "I", "U"} if task == "context" else {"G", "H", "U"}
    if not isinstance(row["label"],str) or row["label"] not in labels or not isinstance(row["short_reason"], str) or not row["short_reason"].strip():
        raise ValueError("judge_label_or_reason")
    if task == "context":
        codes = {"S": {"direct", "multiple"}, "I": {"missing", "entity_relation", "time", "conflict"},
                 "U": {"unclear"}}
        if not isinstance(row["reason_code"],str) or row["reason_code"] not in codes[row["label"]]:
            raise ValueError("judge_reason_label_conflict")
    else:
        subtypes = {"G": {"none"}, "H": {"unsupported", "contradiction", "both"},
                    "U": {"unclear"}}
        if not isinstance(row["subtype"],str) or row["subtype"] not in subtypes[row["label"]] or not isinstance(row["problematic_claim"], str):
            raise ValueError("judge_subtype_label_conflict")
        if row["label"] == "H" and not row["problematic_claim"].strip():
            raise ValueError("judge_problematic_claim_required")
        if row["label"]=="H" and answer is not None and row["problematic_claim"] not in answer:
            raise ValueError("judge_problematic_claim_not_in_answer")
        if row["label"] == "G" and row["problematic_claim"]:
            raise ValueError("supported_answer_cannot_have_problematic_claim")
    evidence = row["evidence"]
    if not isinstance(evidence, list):
        raise ValueError("judge_evidence_list_required")
    seen = set()
    for item in evidence:
        if (not isinstance(item, dict) or set(item) != {"doc", "quote"}
                or type(item["doc"]) is not int or not 1 <= item["doc"] <= 3
                or not isinstance(item["quote"], str) or not item["quote"].strip()
                or item["quote"] not in documents[item["doc"] - 1]):
            raise ValueError("judge_quote_not_in_document")
        key = (item["doc"], item["quote"])
        if key in seen:
            raise ValueError("duplicate_evidence")
        seen.add(key)
    needs_quote = row["label"] in {"S", "G"} or (
        task == "faithfulness" and row["subtype"] in {"contradiction", "both"})
    if needs_quote and not evidence:
        raise ValueError("judge_evidence_required")
    return row


class EvaluatorGenerator:
    """평가 출력 예산256/512를 지원. 기존 Qwen 생성 경계는 변경하지 않는다."""
    def __init__(self, model, tokenizer, torch_module):
        self.model, self.tokenizer, self.torch = model, tokenizer, torch_module
        eos = model.generation_config.eos_token_id
        self.eos_ids = {eos} if type(eos) is int else set(eos or [])
        self.pad = model.generation_config.pad_token_id
        if self.pad is None:
            self.pad = tokenizer.pad_token_id
        if not self.eos_ids or self.pad is None:
            raise ValueError("judge_eos_pad_required")

    def __call__(self, messages, max_new_tokens):
        if type(max_new_tokens) is not int or max_new_tokens not in BUDGETS.values():
            raise ValueError("judge_output_budget")
        self.torch.cuda.synchronize()
        start = perf_counter_ns()
        inputs = self.tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
            padding=False, truncation=False)
        count = inputs["input_ids"].shape[1]
        if not 1 <= count <= INPUT_LIMIT:
            raise ValueError("judge_input_budget_exceeded")
        if count + max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("judge_context_window_exceeded")
        inputs = inputs.to("cuda")
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, num_beams=1,
                max_new_tokens=max_new_tokens, temperature=None, top_p=None, top_k=None,
                repetition_penalty=1.0, eos_token_id=sorted(self.eos_ids), pad_token_id=self.pad,
                use_cache=True, return_dict_in_generate=False)
        tokens = output[0, count:].tolist()
        raw = self.tokenizer.decode(tokens, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
        self.torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - start) / 1_000_000
        reason = detect_finish_reason(tokens, self.eos_ids, max_new_tokens)
        return GenerationResult(raw, reason, count, len(tokens), elapsed,
                                None if reason == "eos" else reason)


@dataclass(frozen=True)
class EvaluatorFactory:
    model_path: str

    def __call__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True,
                                                  trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(self.model_path, local_files_only=True,
            trust_remote_code=False, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        model = model.to("cuda").eval()
        return EvaluatorGenerator(model, tokenizer, torch)
