> **이전 단계 기록:** 이 문서는 당시 설계·시험·진행 상태를 보존합니다. 최종 제출 기준은 [현재 연구 방법](current_protocol.md), [결과](results.md), [재현 안내](reproduction.md)를 따릅니다.

# v2.4 SSD 표본 준비와 학교 공개 사전시험

`stage`는 원래 G3를 그 장소에서 다시 실행하는 명령이 아닙니다. SSD 안의 읽기 전용 학교 증거 사본, 별도 SSD 보정 근거 폴더, 별도 SSD 출력 경로가 필요합니다. G3 원본 해시와 원래 학교 절대경로, 참조 파일, 준비·검색 번들, G4b/임계값 및 고정 코드 33개를 확인합니다. 기존 표집 함수가 과거 1,200문항·60문항·반복 6문항·지문 원문의 직렬화 해시까지 맞출 때만 비공개 준비 폴더를 게시합니다. 실제 10문항 배포 파일과 G5a/G6는 쓰지 않습니다. 같은 입력으로 재실행하면 파일을 검증하고 달라졌으면 실패합니다.

## 학교 허용 후 필요한 순서

1. 원래 학교 실행 루트는 보존합니다. 원래 G3는 모듈 파일 목록까지 확인합니다. 새로운 소스와 테스트는 원래 경로의 형제인 **별도 worker 릴리스 폴더**에 배치합니다. 작성 시점에 학교 접근, 승인, 새 G5a·G6 또는 본 검수는 발생하지 않았습니다.
2. SSD에서 `scripts/prepare_sealed_basis_v24.py request`로 공식 G3 원래 위치, 새 worker 위치, worker 코드 해시(`source_digest(release)`), 시험·CLI를 포함한 전체 방법 해시(`execution_v24.digest(execution_v24.code_hashes(release))`), 서로 다른 발급·수신 인증서 해시, 공개 train 예열 ID 5개, 새 challenge와 발급 시각을 결합합니다. 비공개 정답·본 표집·검수 원장은 전송하지 않습니다. 요청 파일 해시는 별도 신뢰된 제출경로에서 고정합니다. 공용 폴더의 파일을 자기 자신과 대조한 값만으로 코드·인증서·결과의 출처를 보장하지 않습니다.
3. 이번 릴리스의 실제 worker를 **합성 질문만** 사용해 학교에서 정상 실행과 중단/재시작 방식으로 실행합니다. SSD 제어기가 학교 스케줄러에서 별도로 확보한 직전/후속 서로 다른 실제 Job의 종료 코드·시각·해시를 확인하고, 재개 전후의 이미 완료된 암호문이 같으며 각각의 종결 예측이 기대값과 일치하는지 검사합니다. 독립적으로 얻은 제어 실행·재개 실행의 검증된 체크포인트 해시, 원문 표식 검사와 변조 거부를 보존합니다. 이 확인을 통과한 SSD 제어자가 공개 집계만 `sealed-integrated-storage-v1`으로 발급 인증서로 CMS 서명합니다. 필수 필드와 검사는 `verify_storage`에 있습니다. 실제 연구 질문, PID/키/비밀, 평문 결과 또는 학교 어딘가에 저장된 개인키를 이 파일에 넣지 않습니다. 과거 Job 342/343의 저장 시험은 이 릴리스·challenge 이후의 통합 증거가 될 수 없습니다.
4. 학교 공개 사전시험용 새 Job에서 `scripts/sealed_public_preflight_v24.py`를 실행합니다. 입력은 `--origin`(원본 G3 절대경로), `--request`와 독립 `--request-sha`, `--issuer`와 `--recipient`(공개 인증서), `--signed-storage`(앞 단계 서명 원문), `--destination`(새 worker의 `diagnostics/sealed-public-preflight/` 아래 처음 쓰는 폴더)입니다. worker·원래 G3의 실위치와 수신키 고정 확인 → 서명된 독립 증거 → 코드·패키지·모델 환경과 전체 회귀시험 → BGE 5개 검색·Qwen 5질문×3프롬프트 예열·추가 합성 응답 → 소스와 원래 G3 재검증 순으로 진행합니다. 실패한 작업은 기존 폴더를 보존하고 다음 Job에 새 폴더를 씁니다.
5. Job 종료 후 정확한 스케줄러 Job ID·종료상태·시작/종료 시각을 별도로 확인합니다. SSD로 옮긴 `receipt.json`, `tests.log`, `warmups.json`, `synthetic-storage.json`, `storage-attestation.cms`, `issuer.pem` 및 독립 `scheduler.json`을 `check-public --request ... --evidence ... --receipt-sha ... --scheduler-sha ...`로 확인합니다. `scheduler.json` 필드는 `job_id,state,exit_code,started_at,ended_at`이며 시각에는 시간대를 명시합니다. receipt와 scheduler 해시는 제출/회수 시 별도 신뢰 경로에 기록한 값이어야 합니다. 공개 증표를 기존 권한 불명의 파일과 같은 경로에서 읽고 현장에서 새로 계산한 값만 넘기는 것은 출처 검증이 아닙니다.

## 한계

이 절차는 새 저장 방식의 공개 학교 사전시험과 SSD의 표본 준비를 분리합니다. 공유 쓰기가 가능한 학교에서 실행될 바이너리·릴리스·인증서·입력 스트림의 신뢰된 제출 경로가 먼저 확보돼야 합니다. 공개 증표 검증에 성공해도 `research_gate_issued=false`이고 `release_allowed=false`입니다. 실제 G5a를 새 구조로 승인하고, 결합된 G6와 충분성 동결을 검증한 다음에만 검수·결과를 해당 단계에 제공할 수 있습니다.
