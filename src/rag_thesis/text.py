"""정답 비교와 원시 출력 분류는 서로 다른 정규화 규칙을 사용합니다."""

import unicodedata


_ABSTENTIONS = frozenset({
    'abstain', '모르겠습니다', '알 수 없습니다',
    '답변할 수 없습니다', '문서에서 확인할 수 없습니다',
})
_ERROR_FINISHES = frozenset({'max_tokens', 'timeout', 'runtime_error'})


def normalize_answer(text: str) -> str:
    """NFC → 소문자 → Unicode 문장부호 제거 → 공백 제거."""
    normalized = unicodedata.normalize('NFC', text).lower()
    return ''.join(char for char in normalized
                   if not unicodedata.category(char).startswith('P')
                   and not char.isspace())


def classify_answer(raw: str, finish_reason: str) -> tuple[str, str]:
    """(status, answer_text)를 반환합니다. 호출자는 raw와 종료 이유를 보존합니다."""
    if finish_reason in _ERROR_FINISHES:
        return 'error', ''
    if finish_reason != 'eos':
        raise ValueError(f'알 수 없는 종료 이유: {finish_reason}')
    answer = raw.strip()
    if not answer:
        return 'error', ''
    marker = unicodedata.normalize('NFC', answer)
    while marker and (marker[-1].isspace()
                      or unicodedata.category(marker[-1]).startswith('P')):
        marker = marker[:-1]
    if marker.lower() in _ABSTENTIONS:
        return 'abstain', ''
    return 'answer', answer
