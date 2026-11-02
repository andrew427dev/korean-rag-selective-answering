# 학교 GPU의 독립 예비실험

새 작업 저장·GPU 사용 허용과 계정별 여유 공간을 확인한 뒤 시작합니다. 한 실행 전용으로 비어 있는 `~/workspace/korean-rag-thesis-fresh-<식별자>`를 지정합니다. 아래는 운영자 확인 후 사용할 예시입니다. 로그인 호스트에서는 경로 확인과 제출만 합니다. 부트스트랩이 전용 Python과 고정 자산을 설치하고, 현재 코드·프롬프트·설정·검사를 배치해야 합니다. 파일 전송 목록에서 과거 `diagnostics/G1-gate-20261004.json`, 과거 `runs/pilot-v2`, 과거 전처리·검색 디렉터리는 제외합니다. 운영자 회신 전 발급한 Job은 없습니다.

각 단계의 종료 상태, 종료 코드 0, 새 증거 파일을 확인한 후 다음 한 줄을 제출합니다. 다음 예시의 같은 식별자를 모든 단계에서 사용합니다. 클러스터 받침 환경에서 프로젝트 Python을 절대 경로로 호출합니다.

```sh
cd "$HOME/workspace/korean-rag-thesis-fresh-20261102"
jobsubmit -p 4000ada -c 3 -m 24G -G 1 -t 0-00:45:00 "$PWD/envs/hufs-rag/bin/python" "$PWD/scripts/fresh_pilot_v24.py" environment --root "$PWD"
```

```sh
jobsubmit -p 4000ada -c 3 -m 24G -G 1 -t 0-04:00:00 "$PWD/envs/hufs-rag/bin/python" "$PWD/scripts/fresh_pilot_v24.py" retrieval --root "$PWD"
```

```sh
jobsubmit -p 4000ada -c 3 -m 24G -G 1 -t 0-02:00:00 "$PWD/envs/hufs-rag/bin/python" "$PWD/scripts/fresh_pilot_v24.py" pilot --root "$PWD"
```

| 단계 | 현재 작업 증거 |
| --- | --- |
| environment | 26개 자산의 해시, 고정 패키지, 실제 RTX 4000 Ada의 FP32·BF16 연산을 확인하고 `diagnostics/fresh-environment-v24.json`을 만듭니다. 기존 전처리 CLI가 요구하는 날짜가 든 G1 파일명에는 같은 새 레코드를 연결합니다. |
| retrieval | 기존 prepare_data, retrieve, audit_retrieval 명령으로 현재 입력과 임베딩·검색을 만들고 감사를 실시합니다. 생성 명세 및 감사 결과를 `diagnostics/fresh-retrieval-v24.json`에 기록합니다. |
| pilot | 기존 네 생성 전략으로 고정 train 40건(20/20)·160개 종료 기록을 현재 실행의 `runs/pilot-fresh-v24`에 작성합니다. 최초 5건을 예열에 사용하고 예비 C는 사전 정의된 무보정 임계값을 씁니다. 실제 답변·보류·오류를 보존하며 오류율 ≤5%, timeout <2를 적용합니다. 현재 작업과 측정값을 확인해 `diagnostics/fresh-pilot-v24.json`을 게시합니다. |

각 Job의 stdout·stderr·스케줄러 결과와 실제 시작·종료시각을 내부 기록에 남깁니다. 실험의 측정 Job은 겹치지 않게 제출합니다. 본 실행은 이 새 게이트를 다시 검증하고 별도의 방법 동결을 통과한 뒤입니다. 이 단계에서 validation 최종 예측이나 사람 표지를 만들지 않습니다.

재개할 때에는 성공한 단계의 해시를 확인하고 원래 식별자를 유지합니다. 예비는 같은 설정의 미완료 키만 재개하고 종결된 오류는 그대로 둡니다. timeout 2회나 품질 기준 실패는 실패 보고와 로그를 보존한 뒤 원인을 조사합니다. 이미 만들어진 불완전한 전처리·검색 폴더는 자동 삭제하지 않습니다. 임베딩 shard만 작성되고 완성된 출력 폴더가 없다면 기존 스크립트가 일치하는 shard를 재사용할 수 있습니다. 이미 부분 출력 폴더의 내용이 온전한지 입증할 수 없다면 기존 이력을 보존하고 새로운 식별자로 다시 시작합니다.

본 실험의 게이트와 상태는 기존 검수·통계 규약을 따릅니다. 이전 예비 예측 원본은 이 세 단계의 입력이 아닙니다.
