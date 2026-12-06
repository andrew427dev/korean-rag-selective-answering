> **이전 단계 기록:** 이 문서는 당시 설계·시험·진행 상태를 보존합니다. 최종 제출 기준은 [현재 연구 방법](current_protocol.md), [결과](results.md), [재현 안내](reproduction.md)를 따릅니다.

# v2.4 검수와 결과 보고 운영

> 학교 환경을 전제로 작성한 초기 운영 설계입니다. 완료한 Colab 연구에서의 검수·분석 순서는 현행 방법서에 정리했습니다. [현재 연구 방법](current_protocol.md)

이 절차는 실험 운영자용입니다. 검수자는 노션의 질문·원문·익명 답변에 대해서만 판단합니다. 입력 사본, private 계획, 수신 JSON, SQLite 원장과 동결 표지는 비공개 복구 루트에 둡니다. 실제 학교 데이터에는 발급·재검증된 G5a가 필요합니다. 11월 2일 로컬 검사는 합성 자료를 사용했습니다.

## 배포와 수신

`scripts/review_v24.py <action> --root <복구 루트> --g5a diagnostics/G5a-v24.json --event-id <불변ID> --request <요청파일>`을 사용합니다. 답변 단계에는 `--g6 diagnostics/G6-v24.json`도 지정합니다. G5a/G6 검증이 입력 파일과 과거 게이트를 실제로 대조하므로 대량 I/O가 필요한 운영은 학교 작업으로 실행합니다.

1. `release` 요청은 `phase` (context, context_repeat, answer, answer_repeat), `remaining_minutes`, `renewed_human_confirmation`을 받습니다. 잔여 전망은 지침·반복·답변·결과/원고까지 포함합니다. 이전 묶음을 수신한 뒤 다음 묶음을 발급합니다. 최대 10질문, 반복은 각 항목에서 48시간 이상이 지난 문항만 엽니다. 공개 응답의 packet과 packet_sha256을 함께 보존합니다. 8시간 초과 전망 안내와 재협의·중지 상태를 확인합니다.
2. `scripts/notion_review_v24.py forms --packet <배포응답> --destination <새 파일>`은 그대로 노션에 옮길 미입력 문항을 생성합니다. 실제 원문은 로컬 SHA 비교를 한 뒤 게시합니다. 참가자에게는 packet의 문항과 현행 검수 안내만 제공합니다. 기존 첫 10페이지를 사용할 때에도 배포 시각·표시 순서·내용과 실제 새 배포를 연결합니다. 답변 반복에서는 이전 표지·전략·중복 수를 보여주지 않습니다.
3. 원시 노션 조회본을 그대로 보관합니다. `notion_review_v24.py receipt --packet <배포응답> --source <JSON> --destination <새 수신요청>`을 사용합니다. source에는 `pages`(각각 id,title,text), `session`(start,end,active_minutes), `confirmation`(batch_id,guide_version,human_attestation,exposed,original_confirmation)이 필요합니다. 확인 필드는 실제 작성자에게 받은 묶음별 확인값입니다. 페이지 제목 끝은 배포된 표시 ID입니다. 질문과 지문 3개, 답변 단계의 실답변을 코드 블록에서 문자 단위로 대조합니다. 시각은 날짜를 포함한 한국시각 또는 오프셋이 있는 ISO 형식, 인용은 `1 | 원문`, 추가 근거는 ` || `로 구분합니다. 빈 판정·알 수 없는 선택·해석할 수 없는 원문은 운영자가 확인합니다.
4. `receive`로 수신 요청을 등록합니다. 검수자도 쉬었던 시간은 제외합니다. 중복 세션·누락·틀린 인용·버전·겹치는 시각을 거부하고 잘못 제출한 원시 요청도 보존합니다. 같은 사건 ID·내용의 재시도는 같은 결과를 돌려주며 수정에는 새 ID를 사용합니다. 노출을 신고한 자료는 원장에 남기고 진행을 멈춥니다. 최초 완료시각이 추정이면 확인된 작업 세션 끝을 기준으로 반복 대기를 보수적으로 계산합니다.
5. 불일치는 `resolve` 요청의 phase, 최초 display_id, 최종 row, reason, source_snapshot, session에 실제 사용자 설명을 담아 처리합니다. 최초·반복 원본을 수정하지 않습니다. `freeze`는 phase(context 또는 answer), remaining_minutes, renewed_human_confirmation, human_attestation, exposed를 검증해 G5b 또는 G5c를 확정합니다. 동결 원본은 DB 옆의 접근 제한 JSON으로 보존하고 최종 분석에서도 다시 대조합니다. 지침 설명이나 결과 검토의 실제 시간은 `time`의 kind(guidance/results), session, source_snapshot으로 한 번만 기록합니다. results는 답변 동결 후에만 가능합니다.

DB는 `data/annotations/final-v24-v1/private/review-live/ledger.sqlite3`입니다. SQLite 트랜잭션과 사건 해시 체인으로 배포·수신·정정·동결의 관계를 검증합니다. 운영자는 한 번에 한 쓰기 작업만 수행하고 종료 후 독립 로컬 백업과 요약 해시를 남깁니다. 파일 권한만으로 같은 학교 계정 소유자에게 눈가림이 보장되지는 않으므로 봉인된 실행 기록 및 과거 표지를 보지 않았는지도 실제로 확인합니다.

## 결과

G5b·G6·G5c 동결 후 학교 Job에서 `scripts/report_v24.py --root <복구 루트> --g5a diagnostics/G5a-v24.json --g6 diagnostics/G6-v24.json --destination <새 결과 경로>`를 실행합니다. 1,200문항과 대응된 원지문·원래 유형, A/B/C/D 4,800키, 사람 60과 C/D의 정확히 같은 답변 연결, 사건 원장과 동결 사본이 일치해야 합니다.

산출물은 자동 QA·사람 지표·반복 교차표·D−C 구간·사례 ID·해시 명세, 표 작성용 CSV와 그림용 SVG입니다. QA 1,200의 커버리지/응답 EM과 사람 60의 커버리지/질문당 근거 없는 답변은 각각 별도 그림입니다. 반복은 질문 묶음 수와 고유한 답변 판정 수를 구별합니다. 분모 0, 확정 범주의 작은 분모, 원지문 군집 재표집의 유효 반복 수·퇴화 구간을 확인합니다. 선택적 자동 충분성 패키지가 완성되면 G5a/G6 해시를 대조해 `auxiliary-context.json`에 전체 건수와 사람 60의 대조를 보존합니다. 부분 실행·미실행도 구분합니다. 통계 산출 성공은 저자 검토 또는 논문 제출 완료와 구분합니다.

실제 수신에서는 공개한 packet과 원본 조회·묶음 확인·세션으로 정규화 행을 다시 만들어 제출행과 대조합니다. 정정 요청의 source_snapshot에는 작성자가 확인한 phase·display_id·row·reason·session·human_attestation·exposed·original_confirmation을 보존합니다. 새 배포 및 동결의 시간 예약에는 남은 충분성 문항, C/D 답변·반복, 지침·정정·원고 확인 시간이 포함됩니다. 요청자가 잔여 시간을 0으로 입력해도 미완료 일감의 예약이 적용됩니다.

첫 답변 묶음부터 휴식을 뺀 누적 답변 검수 시간을 완전히 판정한 고유 질문 수로 나눠 남은 시간을 다시 계산합니다. 한 질문에서 서로 다른 C/D 답변을 두 개 읽어도 분모는 한 질문입니다. 최초 답변은 질문당 최소 0.5분을, 반복은 최소 5/6분과 최초 답변의 관측 속도 중 큰 값을 예약합니다. 실제 반복 묶음이 더 오래 걸리면 반복의 관측 속도도 반영합니다. 직접 작업 누계와 남은 예약을 더한 전망이 8시간을 넘으면 알리고, 누계 10시간에 재협의하며 누계 12시간 도달 또는 총전망 12시간 초과 시 배포를 중단합니다.
