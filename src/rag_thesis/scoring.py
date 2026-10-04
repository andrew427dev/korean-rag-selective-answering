"""KLUE 원래 정답 기준 점수. 검색 근거 충분성 지표와 구별합니다."""

from collections import Counter

from .text import normalize_answer


def score_original(status: str, answer: str, references: list[str],
                   is_impossible: bool) -> dict[str, float]:
    """정상 보류만 불가능 문항의 빈 정답과 일치한다고 처리합니다."""
    if status not in {'answer', 'abstain', 'error'}:
        raise ValueError(f'알 수 없는 상태: {status}')
    if is_impossible:
        score = float(status == 'abstain')
        return {'em': score, 'char_f1': score}
    normalized_refs = [normalize_answer(reference) for reference in references]
    if not normalized_refs or any(not reference for reference in normalized_refs):
        raise ValueError('답변 가능 문항에는 비어 있지 않은 정답이 필요합니다')
    if status != 'answer':
        return {'em': 0.0, 'char_f1': 0.0}
    predicted = normalize_answer(answer)
    if not predicted:
        return {'em': 0.0, 'char_f1': 0.0}
    counts = Counter(predicted)
    f1_values = [2.0 * sum((counts & Counter(reference)).values())
                 / (len(predicted) + len(reference))
                 for reference in normalized_refs]
    return {'em': float(predicted in normalized_refs), 'char_f1': max(f1_values)}
