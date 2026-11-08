# 문서 지도

## 현재 읽을 문서
- [검수 확정 후 최종 분석](colab_final_analysis.md): 결과 접근 경계·표/그림 연결·제출 점검
- [현재 연구 방법](current_protocol.md): 실제 Colab 조건·평가 범위·남은 단계
- [GPU 환경 비교](gpu_comparison.md): 동일 학습40의 속도와 답변 차이, 해석 한계
- [반복 검수 간격](review_interval.md):최소24시간 확정,48시간 원안·변경 이력 보존
- [Colab 코드 보존본](../experiments/colab/README.md): 실제 코드와 재현 가능한 범위

11월 8일 기준으로 검수 두 단계와 실자료 분석을 완료했고 1차 제출용 원고를 검토하고 있습니다. 저장소의 재현 예시는 가상 암호문 240묶음을 읽어 통계표와 그림을 생성합니다.

## 구현 참고
- [본 실행 계약](v24_execution_contract.md), [눈가림 검수·보고](v24_review_reporting.md), [SSD 검수](v24_local_review.md)
- [공개 저장 사전시험](sealed_basis_preflight_v24.md), [암호화 방법](v24_sealed_method.md)
- [보조 충분성 후보](v24_auxiliary_context.md): 기술 적합성과 의미 정확도를 구분

위 구현 문서 중 학교 전용 명령은 현재 Colab 최종 실행 진입점이 아닙니다. 원본과 고정 실행 스냅샷을 구분합니다.

## 과거 기록
[기존 상태](status.md), [학교 예비](fresh_pilot_v24.md), [10월 구현](v24_implementation_status.md), [v2.2 요약](https://github.com/andrew427dev/korean-rag-selective-answering/blob/main/docs/research_protocol.md), [v2.3 실행](v23_execution.md), superpowers/ 아래 과거 계획은 작성 당시 상태로 보존합니다. 처음 읽을 때 현재 방법을 먼저 확인하세요.

## 11월 5~7일 시점의 검증 이력
11월5일 원본 핵심364개·시각처리27개·Colab통계8개 통과. 시각처리27개에는 기존fixture13개가 포함되므로 독립 총수로 단순 합산하지 않습니다. 시각 정정은 실제 사용자 진술을 포함한 비공개 운영 확장으로 저장소에서 제외했습니다.
추가한 간격 변경 검사8개는 기본48시간 보존과 승인된24시간의 배포·접수 경계를 검증합니다. 당시 선별본 전체 검사 결과는 [변경 기록](https://github.com/andrew427dev/korean-rag-selective-answering/blob/main/CHANGELOG.md)에 보존했습니다. GPU 모델 실행·미공개 결과 종단 검증은 이 검사와 별개입니다.

11월5일 밤~6일 새벽 분석 연결 검사12개를 추가했습니다. 원본 전체392개가166.560초에 통과했습니다. 실제 검수 대기 상태에서는 결과 읽기가0회였으며 검수 원장은 바뀌지 않았습니다. 최종 연구 자료 결합은 여전히 두 단계 동결 이후입니다.

11월7일 원본 전체392개 검사를219.234초에 다시 통과했습니다. 기존 SQLite 연결 종료 ResourceWarning은 남아 있으며 실패는 없습니다. 선별본의 코드·검사107파일은 원본과 바이트 단위로 같음을 확인했고, 이번에는 선별본 전체 검사를 별도로 재실행하지 않았습니다. 실제 원장도 충분성60+6 확정·최초 답변30 접수·답변 반복0 상태로 재생했습니다. 답변 확정 전 최종 점수 로더 호출0과 원장 불변을 확인했습니다. 검수용 C/D 자료만 메모리에서 검증했으며 사람 집계·전략 점수는 공개하지 않았습니다.
