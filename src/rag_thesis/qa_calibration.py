"""원래 QA 점수용 임계값 보정. 사람 근거 표지나 validation 정답을 받지 않는다."""
import math

from .evaluation_contracts import CalibrationRow, finite_number
from .scoring import score_original


def threshold_candidates(scores: list[float]) -> list[float]:
    if not scores:
        raise ValueError('scores_required')
    for score in scores:
        finite_number(score, 'score', -1.000001, 1.000001)
    # float(np.float32)는 저장값을 float64로 승격한다. 재양자화하지 않는다.
    ordered = sorted({float(score) for score in scores})
    return [math.nextafter(ordered[0], -math.inf),
            *((a + b) / 2 for a, b in zip(ordered, ordered[1:])),
            math.nextafter(ordered[-1], math.inf)]


def _validated_weights(rows, weights):
    if not rows or any(not isinstance(row, CalibrationRow) for row in rows):
        raise ValueError('calibration_rows_required')
    if len({row.query_id for row in rows}) != len(rows):
        raise ValueError('duplicate_query_id')
    if len({row.prediction.run_config_id for row in rows}) != 1:
        raise ValueError('mixed_run_config')
    result = [1.] * len(rows) if weights is None else list(weights)
    if len(result) != len(rows):
        raise ValueError('weight_length_mismatch')
    for value in result:
        finite_number(value, 'weight', 0)
    for impossible in (False, True):
        if not any(weight > 0 and row.original.is_impossible == impossible for row, weight in zip(rows, result)):
            raise ValueError('missing_positive_original_type')
    if not math.isfinite(math.fsum(result)):
        raise ValueError('nonfinite_weight_sum')
    return result


def score_threshold(rows: list[CalibrationRow], tau: float, weights: list[float] | None = None) -> dict:
    finite_number(tau, 'tau')
    weights = _validated_weights(rows, weights)
    total = math.fsum(weights)
    points = []
    for row, weight in zip(rows, weights):
        passed = float(row.score) >= tau
        status = row.prediction.status if passed else 'abstain'
        answer = row.prediction.answer_text if passed else ''
        score = score_original(status, answer, list(row.original.references), row.original.is_impossible)
        points.append({'weight': weight, 'f1': score['char_f1'], 'em': score['em'],
                       'passed': passed, 'answer': status == 'answer', 'error': status == 'error'})
    def mean(key):
        return math.fsum(p['weight'] * p[key] for p in points) / total
    return {'tau': float(tau), 'mean_char_f1': mean('f1'), 'mean_em': mean('em'),
            'gate_pass_rate': mean('passed'), 'coverage': mean('answer'),
            'error_rate': mean('error'), 'sample_count': sum(w > 0 for w in weights),
            'weight_sum': total}


def choose_candidate(candidates: list[dict], tolerance: float = 1e-12) -> dict:
    finite_number(tolerance, 'tolerance', 0)
    if not candidates:
        raise ValueError('candidates_required')
    for candidate in candidates:
        for key in ('tau', 'mean_char_f1', 'mean_em'):
            finite_number(candidate.get(key), key)
    highest_f1 = max(c['mean_char_f1'] for c in candidates)
    tied_f1 = [c for c in candidates if highest_f1 - c['mean_char_f1'] <= tolerance]
    highest_em = max(c['mean_em'] for c in tied_f1)
    tied_em = [c for c in tied_f1 if highest_em - c['mean_em'] <= tolerance]
    return dict(min(tied_em, key=lambda c: c['tau']))


def select_qa_threshold(rows: list[CalibrationRow], weights: list[float] | None = None) -> dict:
    weights = _validated_weights(rows, weights)
    taus = threshold_candidates([row.score for row, weight in zip(rows, weights) if weight > 0])
    candidates = [score_threshold(rows, tau, weights) for tau in taus]
    result = choose_candidate(candidates)
    result.update(candidates=candidates,
                  selection_rule='max_original_char_f1_then_em_then_min_tau',
                  tie_tolerance=1e-12,
                  all_abstain_baseline=dict(candidates[-1]))
    return result
