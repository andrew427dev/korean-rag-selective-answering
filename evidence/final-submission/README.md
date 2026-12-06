# 최종 제출본의 공개 집계 증거

2026-12-04 서명·제출본(본문 교정11)을 기준으로, 동결된 분석 JSON에서 허용 필드만 추출했습니다. 관측 결과의 집계표이며 가상 자료가 아닙니다. 개별 질문·지문·답변·판정·문항 식별자·사람 신원·개인키·서명본은 포함하지 않습니다.

| 파일 | 최종 논문 대응 | 단위 |
|---|---|---|
| [search_groups.csv](search_groups.csv) | 표 2 | 네 검색 집단별 모집단 수와 차수별 충분성 검수 수 |
| [original_scores_by_group.csv](original_scores_by_group.csv) | 표 3·4 | 네 집단 × 네 전략의 응답·보류·오류와 원래 정답 점수 |
| [paired_447.csv](paired_447.csv) | 표 5 및 3.3절 | 447문항 B/D의 3×3 행동 조합과 정답 차이 분해 |
| [paired_447_interval.json](paired_447_interval.json) | 3.3절 | 447문항 사후 쌍대 원지문 재표집 10,000회 결과 |
| [context_actions.csv](context_actions.csv) | 표 6 | 차수·충분성별 네 전략의 응답·보류·오류 |
| [sufficient_original_answerable.csv](sufficient_original_answerable.csv) | 표 6-1 | 원래 답변 가능하고 사람이 충분하다고 판정한 문항 |
| [answer_grounding.csv](answer_grounding.csv) | 표 7 | B/C/D의 근거 없는 답변과 두 분모 |
| [grounding_contrasts.csv](grounding_contrasts.csv) | 표 7-1 | 비율 차이, 95% 구간, 전체·유효 재표집 수 |
| [overall_original_scores.csv](overall_original_scores.csv) | 표 8 및 표 9의 평균 | 전체 원래 정답 점수와 행동, 검색 이후 평균 처리시간 |
| [initial_agreement_matrix.csv](initial_agreement_matrix.csv) | 표 10 | 두 검수자의 합의 전 최초 판정 교차표 |
| [manifest.json](manifest.json) | 출처·무결성 | 집계 파일 해시, 분석 범위, 기준 PDF 해시 |

## 표기

- `initial`은 기존 표본, `extension`은 추가 표본입니다. 표본 추출이 다르므로 합쳐서 전체 질문의 발생률로 해석하지 않습니다.
- 전략 필드는 `direct_answer`, `single_call_abstention`, `retrieval_score_abstention`, `separate_judge_then_answer`입니다. 기존 쌍대 표의 B/D는 각각 단일 호출/별도 판정입니다.
- 충분성은 `sufficient`/`insufficient`/`uncertain`, 답변 근거는 `grounded`/`unsupported`/`uncertain`입니다.
- 비율은 CSV에서 **0~1**, 차이도 **비율 단위**입니다. 논문에 표시할 퍼센트나 퍼센트포인트는 100을 곱합니다. 처리시간만 ms입니다.
- `exact`는 원래 정답 기준의 점수 1인 문항 수입니다. 원래 불가능 집단에서는 정상 보류가 여기에 포함됩니다. `answered`와 같지 않습니다.
- `grounding_contrasts.csv`의 `difference`는 앞 전략−뒤 전략입니다. 실제 응답 기준 구간은 두 전략의 분모가 모두 양수인 재표집만 사용합니다.
- 답변 결과는 합의 후, 일치도 행렬은 합의 전입니다. 코헨의 카파는 행렬에서 다시 계산할 수 있습니다.

## 검산

저장소 루트에서 `python scripts/verify_published_results.py`를 실행합니다. 파일 해시뿐 아니라 표 간 합계와 분모를 대조합니다. 표의 수치 일관성은 검사하지만 원자료 없는 상태에서 부트스트랩 구간이나 인간 판정 자체를 독립 재현하지는 않습니다. 참조 정답 기반 점수와 근거 없는 답변 비율을 서로 대체하지 않습니다.

[연구 방법](../../docs/current_protocol.md) · [결과 해석](../../docs/results.md) · [재현 범위](../../docs/reproduction.md)
