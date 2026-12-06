> **이전 단계 기록:** 이 문서는 당시 설계·시험·진행 상태를 보존합니다. 최종 제출 기준은 [현재 연구 방법](current_protocol.md), [결과](results.md), [재현 안내](reproduction.md)를 따릅니다.

# v2.4 방법 동결과 본 생성

> 학교 GPU용 실행 계약을 보존한 문서입니다. 실제 본 생성은 무료 Colab T4에서 수행했습니다. [현재 연구 방법](current_protocol.md)

## 당시 학교 GPU 재실험 절차

모든 학교 단계는 허용된 별도 작업 경로에서 GPU Job으로 실행합니다. 작업 폴더 이름은 `korean-rag-thesis-fresh-<식별자>`입니다. 현재 환경 → 전처리와 검색 감사 → train 40×4의 예비 통과 후 같은 루트에서 아래 명령을 순서대로 사용합니다.

```sh
python scripts/run_experiment_v24.py freeze-fresh --root "$PWD"
python scripts/run_experiment_v24.py run --root "$PWD"
python scripts/run_experiment_v24.py verify --root "$PWD"
```

- 매번 새 root의 `diagnostics/fresh-pilot-v24.json`이 현재 환경·검색·40문항의 예비 원시 예측 및 실측 시간·Job·코드에 결합되는지 다시 읽습니다. 이전 실행의 G3 원시 예측은 입력 목록에서 제외했습니다.
- 학교 외부 보존본에서 가져올 기준 자료는 `recovery-history/design-v24.md`, `recovery-history/annotation-guide-v24.md`, `diagnostics/G4b-gate-v23.json`, `runs/calibration-v23-v1/threshold.json`, `runs/evaluator-pilot-v24-r2/report.json`입니다. G4b 기록에서 기존 코드 33개와 고정 임계값의 해시만 사용합니다. 연구 코드·프롬프트·환경 잠금·자산 명세도 같은 버전으로 준비합니다. 보조 Phi 충분성 평가를 실제로 수행할 때 사용하는 토큰 길이·예비 판단 기록·모델 파일은 별도로 확인합니다.
- `freeze-fresh`가 현재 입력에서 1,200/100/10의 ID, 원지문·유형·눈가림 순서를 재계산합니다. 과거 입력 식별자를 붙여 메모리에서 계산한 직렬화 해시로 당시 1,200 기준과 동일한 선정을 확인하고, 60/6과 180지문 원문의 고정 해시도 대조합니다. 새 비공개 자료에는 현재 입력 명세·이번 예비 해시·현재 부모 해시를 기록합니다. 이전 표본 파일을 전송하거나 가짜 옛 명세를 넣을 필요가 없습니다. 남아 있는 부분 파일은 기대하는 바이트가 같을 때만 재사용합니다.
- 실제 GPU에서 전체 회귀검사·예열·합성 응답을 확인하고 같은 코드·자료인지 대조한 뒤 G5a를 발급합니다. 이후 기존 `run`, `verify`, 검수·보고·선택적 충분성 명령이 G5a에 기록된 실행 방법을 읽습니다. 4,800개 종결, C/D 익명 배포, 두 번의 독립 48시간 반복과 결과 검증 기준은 기존 v2.4를 따릅니다. 학교 회신 전 준비에서는 이 명령을 실제 학교 자료로 실행하지 않습니다.

## 과거 복구 실행 경로

아래 `freeze`는 과거 증거까지 재현하는 별도 진입점입니다. 독립 실행과 한 작업 폴더의 G5a를 공유하지 않습니다.

실제 학교 Job에서만 `scripts/run_experiment_v24.py`의 `freeze`, `run`, `verify` 명령을 사용합니다. 각 명령의 인자는 `--root <별도 복구 작업 루트>`입니다. 이는 기존 v2.3 실행기의 G5를 대신 통과시키는 명령이 아닙니다. 기존 1200문항·동결 임계값·A/B/C/D 전략은 그대로 사용하고 v2.4 전용 명세로 입력과 출력을 결합합니다. 방법 동결 또는 한 번의 4800개 본 생성 성공은 현재 보고된 연구 성과가 아닙니다.

1. 복구팀의 seed-v1 원본 색인, 승인 당시 연구 설계, 검수 지침을 복구 경로 아래 `recovery-history/seed-index-v1.json`, `recovery-history/design-v24.md`, `recovery-history/annotation-guide-v24.md`에 보관합니다. 승인 당시 자료·자산과 네 과거 게이트가 참조하는 모든 실제 파일, 부모와 v2.4 private plan, 최초 준비본과 예비 평가 보고서를 정해진 위치에 복원합니다. 공개 코드 저장소는 이 비공개 입력을 포함하지 않습니다. 복구팀 색인의 ‘missing’ 또는 옛 게이트 JSON 자체로 게이트를 통과할 수 없습니다.
2. `freeze`는 기준 SHA-256, 원래 검증 1200의 독립 ID 지문, 부모/파생 RNG, 60문항의 원문을 재대조합니다. 현재 코드 사본, 테스트·보고·검수 명령과 학교 합성 테스트 로그, 실제 BGE→Qwen 예열/합성 추론 증거를 봉인합니다. 오늘의 시행 증거와 과거 기록을 분리하며 기존 파일을 덮지 않습니다. G5a 파일이 있어도 코드를 고치거나 증거가 달라지면 검증에 실패합니다.
3. `run`은 G5a에 결합된 설정만 받아 실제 검색 시간을 측정한 후, 고정된 순서로 기존 생성 전략을 실행합니다. 논문용 지연시간 측정 Job은 단독 실행합니다. 예측과 원시 로그는 접근이 제한된 `runs/final-v24-v1/`에 두며 stdout에는 게이트와 건수만 표시합니다. 해당 계정을 소유한 검수자에게는 별도 블라인드 화면만 제공하고 봉인된 폴더·미리보기·원시 로그를 열지 않는 운영 절차가 필요합니다.
4. 종결한 결과는 질문·전략별 불변 파일로 보존합니다. 중단된 작업은 같은 경로와 같은 G5a·코드·측정값으로 재제출합니다. 이미 종결한 오류도 그대로 두며 두 번째 timeout이면 후속 실행도 정지합니다. 4800개 모두 확인한 뒤 결정적 순서로 `predictions.jsonl`을 내보냅니다. G6는 각 종결 결과와 시작 기록, 코드·측정·예측·로그 해시가 일치해야 생성됩니다.
5. `verify`는 실제 G5a·G6·원시 파일을 다시 읽고 확인합니다. 검수·분석은 `rag_thesis.execution_v24.load_g5a(root, gate_path)`, `load_g6(root, gate_path)`를 사용합니다. 기본 경로는 `diagnostics/G5a-v24.json`, `diagnostics/G6-v24.json`입니다. G6가 있어도 사용자에게 실제 답변을 배포하려면 G5b가 별도로 필요합니다.

합성 CLI 시험은 폐기 가능한 임시 연구 루트에서만 실행하며, 실제 데이터 SHA와 학교 활동은 테스트 경계에서만 합성 입력으로 바꿉니다. 검증 명령은 `PYTHONPATH=src python -m unittest discover -s tests -p test_v24_execution.py`입니다.
