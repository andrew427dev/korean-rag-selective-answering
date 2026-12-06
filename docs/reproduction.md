# 재현과 검증

이 저장소는 실행 코드, 고정 설정, 합성 시험과 최종 집계 결과를 제공합니다. 원본 지문·개별 예측·직접 검수 판정 및 대응표·키·서명본은 배포하지 않습니다. 아래 범위를 구분해 사용하세요.

## 시작 위치

처음 실행한다면 Git으로 저장소를 받고 폴더 안으로 이동합니다. 아래 모든 명령은 이 저장소 루트에서 실행합니다.

```sh
git clone https://github.com/andrew427dev/korean-rag-selective-answering.git
cd korean-rag-selective-answering
```

집계 검산에는 Python 3.11 이상만 필요합니다. 전체 합성 시험에는 Python 3.13과 별도 시험 의존성이 필요합니다. 두 경로를 구분해 사용하세요.

## 1. 공개 집계 검산: GPU와 다운로드 불필요

Python 3.11 이상, 표준 라이브러리만 사용합니다.

```sh
python3 scripts/verify_published_results.py
```

정상 출력은 `"checks": 741`, `"questions": 1200`, `"verified": "aggregate consistency only"`를 포함한 JSON이며 종료 코드는 0입니다. Python 실행 명령이 `python`인 환경에서는 `python3` 대신 사용합니다. 실패하면 먼저 저장소 파일이 변경되었는지 확인하세요. 오류를 없애려고 집계 수치나 기준 해시를 임의로 바꾸지 않습니다.

[집계 파일](../evidence/final-submission/README.md)의 SHA-256, 집단 합계, 응답·보류·오류 분할, EM 분모, 가중 F1 합계, B−D 정답 차이 분해, 사람 판정 조건별 행동, 답변 근거의 두 분모, 합의 전 일치도를 검사합니다. 집계표만으로 원문 정답 채점이나 부트스트랩 신뢰구간, 인간 판정의 타당성을 다시 검증할 수는 없습니다.

## 2. 합성 회귀 시험

전체 회귀 시험은 Linux에서 실행하는 것을 권장합니다. 의존성 설치에는 네트워크가 필요하지만 시험 자체는 모델·외부 서비스를 호출하지 않습니다. Python 3.13, `requirements-test.txt`의 NumPy 2.3.5와 cryptography 45.0.5, `/usr/bin/openssl`을 사용합니다. 아래 명령은 Linux 기준입니다. 검수 집계·공개 표 검산 시험만 실행할 때는 OpenSSL이 필요하지 않습니다.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
mkdir -p tmp
TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests
```

macOS의 전체 암호화 통합 시험은 기존 연구 환경을 보존한 코드이므로, `/opt/homebrew/bin/openssl`과 연결된 논문 볼륨의 `/Volumes/HUFS-Thesis/Project/tmp`가 필요합니다. 이 환경이 있는 경우 위 마지막 명령 대신 다음을 실행합니다. 임의의 저장소 `tmp`로 바꾸면 경로 보호 검사에서 실패합니다. 해당 볼륨이 없는 일반 macOS 환경에서는 공개 집계 검산을 이용하거나 Linux에서 전체 시험을 실행하세요.

```sh
TMPDIR=/Volumes/HUFS-Thesis/Project/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests
```

테스트의 가상 오류·재개 로그는 실제 연구 결과가 아닙니다. 네트워크나 GPU를 사용하지 않습니다. 임시 키는 시험 폴더에서 생성·삭제하며 실제 운영 키는 사용하지 않습니다. 암호화 수신·운영 코드는 연구 환경의 경로 제한을 유지합니다. 이를 범용 실행기로 사용하려고 보안 검사를 끄지 마세요.

GitHub Actions는 공개 저장소일 때만 위 검산과 시험을 실행하도록 구성했습니다. 비공개 상태에서는 작업을 건너뜁니다. GPU·유료 서비스 호출이나 실제 연구 입력을 CI에 넣지 않습니다.

## 3. 합성 1,200 × 4 결과 보고서

2절의 시험 의존성을 설치한 가상 환경에서 실행합니다. 이 예제에는 NumPy가 필요합니다.

```sh
mkdir -p tmp
TMPDIR="$PWD/tmp" python experiments/colab/synthetic_final_report.py tmp/synthetic-check --draws 3
```

빠른 생성·연결 확인용입니다. 기본 2,000회는 `--draws 3`을 생략합니다. 출력의 `data_kind`는 `synthetic`입니다. 이 예제의 C/D 중심 보고 형식은 1차 분석 경로를 검증하며, 최종 논문의 모든 보완 표를 생성하는 도구는 아닙니다. [기존 분석 설명](colab_final_analysis.md)을 참조하세요.

## 4. 최종 직접 검수 집계 함수

`rag_thesis.review_analysis.aggregate_reviews(data_kind, sources)`는 파일이나 키를 열지 않는 순수 함수입니다. `basis`, `author`, `independent`, `agreement` 역할의 동결 입력을 받아 최초 판정과 공통 합의 반영 결과를 분리해 집계합니다. 입력 구조와 실행 예는 [합성 시험](../tests/test_review_analysis.py)에 있습니다.

- 같은 질문에서 공유된 답변은 한 번 검수하고 전략별 결과에 다시 연결합니다.
- 첫 판정 일치율·카파와 합의 후 결과를 분리합니다.
- 근거 없음의 전체 질문 기준 비율과 실제 응답 기준 비율을 각각 계산합니다.
- 중복 판정, 서로 다른 검수자 역할에 같은 사람, 빠진 합의·대응표·문항을 거부합니다.
- 0인 분모는 `None`으로 남기며 결과를 0%로 만들지 않습니다.

이 함수는 서명 인증을 대신하지 않습니다. 실제 자료를 넣는 호출자가 원장·동결·출처를 먼저 검증해야 합니다. 이번 공개용 추출본은 SSD의 원본 해시와 상위 영수증을 검증한 뒤 최종 동결 집계 전체와 JSON 필드 단위로 대조했습니다. 사적 출처 영수증은 공개 결과에서 제외했습니다.

## 5. 후속 비교의 재표집 코드

- `source_cluster_comparison.py`: 447문항의 B−D 행동 조합·정답 차이 분해와 원지문 단위 10,000회 쌍대 재표집입니다. 원래 유형의 50:50 재가중은 하지 않습니다.
- `post_feedback_statistics.py`: 표 7-1의 기존 60문항/추가 24문항에 맞춰 고정한 2,000회 재표집입니다. 기존 표본은 원지문 복원 추출과 50:50 재가중, 추가 표본은 네 집단별 6문항 복원 추출입니다. 응답 분모가 0인 반복은 비율 차이에서 제외합니다.

두 모듈은 최종 표 생성 코드의 순수 계산 부분을 추출한 것입니다. 설정을 임의로 바꾸지 않은 연구용 구현이며 정규화·검증된 입력을 전제로 합니다. 고정 표본 크기 검사를 위해 `python -O`는 사용하지 않습니다. 합성 시험으로 계산 경로를 검사하지만, 공개 표만으로 실제 구간을 다시 생성하지는 않습니다.

## 6. 원자료 분석과 모델 재실행

원자료를 가진 연구자만 가능한 단계입니다. 공개 표만으로 4,800개 출력을 역으로 복원할 수 없습니다.

| 단계 | 공개 구성요소 | 필요한 비공개 또는 외부 자산 |
|---|---|---|
| 자료 준비·고정 검색 | `preparation.py`, `search_pipeline.py`, 자료 준비/검색 스크립트 | 해당 버전 KLUE-MRC, BGE-M3, 고정 추출·검색 manifest |
| 전략 실행 | `strategies.py`, `prompts/`, Colab worker 보존본 | 모델, 입력·실행 intent, 임계값 영수증, GPU, 수신 공개키와 저장 환경 |
| 원래 정답 채점·통계 | `scoring.py`, `evaluation_statistics.py`, `colab_statistics.py` | 개별 질문·참조 정답·출력·원지문 그룹 정보 |
| 직접 검수 후속 집계 | `review_analysis.py` | 확정 검수 입력, 사전 고정 공통 표본, 공유 답변 대응표, 실제 사람의 합의 |

[모델·자료 고정 버전](../configs/assets.json)과 [최종 방법](current_protocol.md)을 함께 사용하세요. `requirements.lock.txt`는 이전 학교 실행 환경의 보존본이며 모든 Colab 환경을 그대로 재현하는 단일 잠금 파일이 아닙니다. 실제 Colab worker는 당시 동결 코드로 보존하며, 임의로 수정해 동일 실험이라고 부르지 않습니다. 후속 검수 원장 연결 어댑터는 비공개 운영 경로에 의존하므로 공개하지 않았습니다.

## 출처와 결과의 한계

서명본 SHA-256은 공개 집계의 `manifest.json`에 기록했습니다. 서명 이미지나 PDF 자체는 포함하지 않습니다. 해시는 해당 파일과의 동일성을 식별하기 위한 것이며 교수의 공개 저장소 승인이나 자료 재배포 허가를 뜻하지 않습니다. 공개 검산은 수치의 내부 일관성을 확인하며 독립적인 원자료 재현을 대신하지 않습니다.
