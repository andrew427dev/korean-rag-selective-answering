# T4 실행 코드 보존본

이 폴더의 세 파일은 2026년 11월 3일 실제 실행에 사용한 코드와 바이트 단위로 같은 보존본입니다. 기존 동결 소스를 수정하거나 본 실험을 새로 돌리지 않습니다.

- [pilot_runner.py](pilot_runner.py): 학습 40문항 예비 시험과 본 실행이 사용한 T4Generator. FP16, 512토큰 단위 입력 처리, 샘플링 없는 생성입니다.
- [final_worker.py](final_worker.py): 입력·설정·환경 해시를 확인하고, 20건 단위 암호문과 서명·연결 기록을 출력합니다.
- [envelope.py](envelope.py): AES-GCM과 RSA-OAEP를 이용한 암호화 처리입니다. 실제 수신자 키는 포함하지 않습니다.
- [colab_statistics.py](../../src/rag_thesis/colab_statistics.py): 검색 이후의 처리시간을 분석하는 순수 계산 함수입니다. 실제 결과 공개 권한이나 검수 확정을 대신하지 않습니다.

이 세 파일만으로 실행할 수 없습니다. 별도 동결 입력, 모델 파일, intent/threshold, 수신 공개키, Colab 노트북 준비, 검증된 SSD 수신기가 필요합니다. 이 저장소는 코드·방법 보존이며 전체 실행 패키지 배포 완료를 뜻하지 않습니다. 개인 키·사람 판정·매핑·입출력 자료·계정이 포함된 운영 파일은 제외했습니다. cryptography·PyTorch·Transformers가 필요하며 실제 환경은 연구 기록의 잠금값을 사용합니다.

보존된 worker는 `assert` 검사를 사용하므로 `python -O`로 실행하면 안 됩니다. 본 실행 재현은 기존 암호문 덮어쓰기 없이 별도 승인·검증된 실행 범위에서 합니다. 공개 학습 예비의 평문 체크포인트를 비공개 본 실험 저장에 사용하지 않습니다.

본 생성 4,800건을 20건씩 240묶음으로 보존했습니다. 최종 제출본에는 후속 검수와 독립 검수까지 반영했습니다. 현재 범위는 [재현 안내](../../docs/reproduction.md), 최종 수치는 [공개 집계](../../evidence/final-submission/README.md)를 따릅니다. 이전 분석 경로의 가상 입력 예시는 [Colab 분석 안내](../../docs/colab_final_analysis.md)에 있습니다.
