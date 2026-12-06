# 문서 안내

처음에는 [README](../README.md)에서 연구 목적과 결과를 읽으세요. 논문 PDF를 보지 않아도 아래 문서로 방법과 수치, 재현 범위를 확인할 수 있습니다.

| 읽으려는 내용 | 이동할 문서 |
|---|---|
| 어떤 전략이 어떤 상황에서 달랐는가 | [결과와 해석](results.md) |
| 자료·모델·검수·통계 조건은 무엇인가 | [최종 연구 방법](current_protocol.md) |
| 표 수치와 분모를 직접 확인하고 싶은가 | [집계 파일 및 단위](../evidence/final-submission/README.md) |
| 저장소를 받아 무엇을 실행할 수 있는가 | [재현과 검증](reproduction.md) |
| 코드 검사는 실제로 통과했는가 | [검증 기록](validation.md) |

## 최종 제출 기준으로 읽을 문서

1. [연구 개요와 핵심 결과](../README.md)
2. [최종 연구 방법](current_protocol.md)
3. [결과와 해석](results.md)
4. [공개 집계표와 논문 표 대응](../evidence/final-submission/README.md)
5. [재현과 검증](reproduction.md)
6. [선별본 검증 기록](validation.md)
7. [공개 및 이용 범위](../PUBLICATION.md)

## 구현과 실행 코드

- [프롬프트](../prompts/), [네 전략](../src/rag_thesis/strategies.py), [채점](../src/rag_thesis/scoring.py)
- [최종 직접 검수 집계](../src/rag_thesis/review_analysis.py), [공개 결과 검산](../scripts/verify_published_results.py)
- [Colab 실행 코드 보존본](../experiments/colab/README.md), [1차 분석의 합성 보고서](colab_final_analysis.md)
- [447문항 재표집](../src/rag_thesis/source_cluster_comparison.py), [답변 근거 재표집](../src/rag_thesis/post_feedback_statistics.py)
- [시험](../tests/), [자료·모델 고정 버전](../configs/assets.json)

## 이전 단계 기록

아래는 당시 결정을 보존한 기록입니다. ‘대기’, ‘미완료’, 검수 60문항·C/D 중심 분석·단일 검수자 같은 문구는 최종 상태가 아닙니다. 현재 범위는 위 최종 문서를 따릅니다.

- [이전 실행 진행 기록](status.md), [v2.3 실행](v23_execution.md), [v2.3 검산](final_audit_v23_status.md)
- [v2.4 계약](v24_execution_contract.md), [구현 상태](v24_implementation_status.md), [사람 검수 보고](v24_review_reporting.md)
- [학교 GPU와 T4 예비 비교](gpu_comparison.md), [학습 예비](fresh_pilot_v24.md), [임계값 예비](calibration_v23_results.md)
- [검수 간격 변경](review_interval.md), [로컬 검수](v24_local_review.md), [이전 검수 기준](annotation_guide_v23.md)
- [암호화 저장 방법](v24_sealed_method.md), [기준 자료 사전 검증](sealed_basis_preflight_v24.md), [보조 자동 평가자](v24_auxiliary_context.md)

[변경 기록](../CHANGELOG.md)에서 현재 문서가 갱신된 이유를 확인할 수 있습니다.
