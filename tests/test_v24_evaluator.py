import json
from pathlib import Path
import unittest

from rag_thesis.evaluator_v24 import (input_payload, messages_for, quota_available,
    require_capacity, validate_judgment)


class EvaluatorBoundaryTests(unittest.TestCase):
    docs = ["민수는 부산에서 태어났다.", "민수는 2020년에 입학했다.", "영희는 서울 출생이다."]

    def context(self):
        return {"label":"S", "reason_code":"direct", "evidence":[{"doc":1,"quote":"부산에서 태어났다"}],
                "short_reason":"출생지가 명시되어 있다."}

    def test_strict_json_no_code_fence_duplicate_or_extra_fields(self):
        good = json.dumps(self.context(), ensure_ascii=False)
        self.assertEqual(validate_judgment(good,"context",self.docs)["label"],"S")
        for bad in ['```json\n'+good+'\n```', good[:-1]+',"label":"I"}',
                    good[:-1]+',"answer":"부산"}', '[]']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_judgment(bad,"context",self.docs)

    def test_no_fabricated_quote_or_wrong_document_or_boolean_doc(self):
        for ev in [[{"doc":1,"quote":"서울에서 태어났다"}],
                   [{"doc":2,"quote":"부산에서 태어났다"}],
                   [{"doc":True,"quote":"부산에서 태어났다"}], []]:
            row=self.context(); row["evidence"]=ev
            with self.subTest(ev=ev), self.assertRaises(ValueError):
                validate_judgment(json.dumps(row),"context",self.docs)

    def test_truncation_and_inconsistent_reason_rejected(self):
        row=self.context()
        with self.assertRaises(ValueError):
            validate_judgment(json.dumps(row),"context",self.docs,"max_tokens")
        row["reason_code"]="missing"
        with self.assertRaises(ValueError):
            validate_judgment(json.dumps(row),"context",self.docs)

    def test_unsupported_does_not_require_invented_absence_quote(self):
        row={"label":"H","subtype":"unsupported","problematic_claim":"민수의 키는 180cm",
             "evidence":[],"short_reason":"키 정보가 없다."}
        self.assertEqual(validate_judgment(json.dumps(row),"faithfulness",self.docs)["label"],"H")
        row["subtype"]="contradiction"
        with self.assertRaises(ValueError):
            validate_judgment(json.dumps(row),"faithfulness",self.docs)

    def test_quote_presence_is_only_structural_not_semantic_verification(self):
        row={"label":"G","subtype":"none","problematic_claim":"",
             "evidence":[{"doc":1,"quote":"민수"}],"short_reason":"단순 형식 확인"}
        self.assertEqual(validate_judgment(json.dumps(row),"faithfulness",self.docs)["label"],"G")

    def test_context_cannot_see_model_answer(self):
        with self.assertRaises(ValueError):
            input_payload("context","출생지는?",self.docs,"부산")
        payload=input_payload("faithfulness","출생지는?",self.docs,"부산")
        self.assertEqual(set(payload),{"question","documents","answer"})
        with self.assertRaises(ValueError):
            input_payload("faithfulness","출생지는?",self.docs,"")

    def test_prompt_contains_only_allowed_payload(self):
        prompt=Path(__file__).resolve().parents[1]/"evaluator_prompts_v24"
        messages=messages_for("context","출생지는?",self.docs,prompt)
        payload=json.loads(messages[1]["content"].split("INPUT_JSON\n")[1])
        self.assertEqual(set(payload),{"question","documents"})
        self.assertEqual([x["text"] for x in payload["documents"]],self.docs)

    def test_quota_uses_personal_kib_not_shared_disk(self):
        raw="Disk quotas\n nas:/volume\n 18904096 31457280 31457280 54581 0 0\n"
        self.assertEqual(quota_available(raw),(31457280-18904096)*1024)
        self.assertTrue(require_capacity(quota_available(raw),7_690_000_000))
        for invalid in ["", "1 0 0 1 0 0", raw+raw]:
            with self.subTest(raw=invalid),self.assertRaises(ValueError):
                quota_available(invalid)
        with self.assertRaises(ValueError):
            require_capacity(10_000_000_000,7_690_000_000)

    def test_malformed_label_and_code_raise_value_error(self):
        for field in ['label','reason_code']:
            row=self.context();row[field]=[]
            with self.assertRaises(ValueError):validate_judgment(json.dumps(row),'context',self.docs)

    def test_problematic_claim_must_copy_actual_answer_when_bound(self):
        row={'label':'H','subtype':'unsupported','problematic_claim':'출생 도시는?',
             'evidence':[],'short_reason':'문제 설명'}
        with self.assertRaisesRegex(ValueError,'not_in_answer'):
            validate_judgment(json.dumps(row),'faithfulness',self.docs,answer='부산')
