# 주요 결정과 변경 이력

| 시점 | 변경 내용과 근거 |
|---|---|
| 10월 · v2.2 → v2.3 | 직접 검수 시간에 맞춰 표본과 절차를 조정했습니다. [v2.2 초기안](https://github.com/andrew427dev/korean-rag-selective-answering/blob/a48e81bf5887532fd3c5b4e04e9d14c9009d8e24/docs/research_protocol.md) · [v2.3 검수 당시 지침](annotation_guide_v23.md) · [당시 표본 준비](final_audit_v23_status.md) |
| 10월~11월 초 · v2.4 | 학교 GPU에서 검색을 고정하고, 무료 T4에서 학습용 예비로 실행과 복원을 확인한 뒤 본 생성을 수행했습니다. [GPU 비교와 해석 한계](gpu_comparison.md) · [학교 예비와 환경](status.md) · [학교 재실험 예비 결과](fresh_pilot_v24.md) |
| 11월 5일 | 반복 검수를 시작하기 전에 최소 간격을 48시간에서 24시간으로 바꾸고, 기억 효과의 가능성을 기록했습니다. [결정 근거와 한계](review_interval.md) |
| 11월 8일 | 문맥·답변 검수를 확정한 뒤 서명된 생성 기록과 결합했습니다. 현재 연구의 평가는 [연구 요약](current_protocol.md), 모델 없이 따라 할 수 있는 계산은 [합성 분석 안내](colab_final_analysis.md)에 있습니다. |

원래 검수 규모와 기준이 지금과 달랐던 설계서는 당시 판본에서 확인합니다. [v2.2 상세 설계](https://github.com/andrew427dev/korean-rag-selective-answering/blob/4e9c06c6ac0dcd010ffd9b7e382be06af343ab5c/docs/research_protocol.md) · [v2.3 설계](https://github.com/andrew427dev/korean-rag-selective-answering/blob/4e9c06c6ac0dcd010ffd9b7e382be06af343ab5c/docs/superpowers/specs/2026-10-05-v2.3-scope-reduction-design.md) · [v2.3 당시 구현 계획](https://github.com/andrew427dev/korean-rag-selective-answering/blob/4e9c06c6ac0dcd010ffd9b7e382be06af343ab5c/docs/superpowers/plans/2026-10-05-v2.3-implementation-plan.md).

코드와 시험 변경은 날짜별 [변경 기록](https://github.com/andrew427dev/korean-rag-selective-answering/blob/main/CHANGELOG.md)에서 확인할 수 있습니다.

## 구현 과정을 추적할 때

- **학교 실행 경로** · [v2.3 실행 설계](v23_execution.md), [v2.4 실행 설계](v24_execution_contract.md), [당시 구현 상태](v24_implementation_status.md). 학교 전용 명령은 해당 시점의 단계입니다.
- **자료 보관과 검수 정보 가리기** · [공개 입력 사전시험](sealed_basis_preflight_v24.md), [암호화 설계](v24_sealed_method.md), [SSD 검수 절차](v24_local_review.md), [학교용 검수·보고 설계](v24_review_reporting.md).
- **평가 모델 후보** · [자동 충분성 보조평가 설계](v24_auxiliary_context.md). 기술 실행 가능성과 평가 정확도는 따로 판단했습니다.
