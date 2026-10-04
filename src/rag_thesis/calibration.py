"""사람의 확정 근거 표지로 검색 점수 규칙만 보정합니다. 생성 응답은 사용하지 않습니다."""

import math
from numbers import Real


def select_threshold(scores, labels, weights=None):
    if weights is None:
        weights = [1.0] * len(scores)
    if not scores or len(scores) != len(labels) or len(scores) != len(weights):
        raise ValueError('invalid_calibration_lengths')
    if (any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
            or abs(v) > 1.000001 for v in scores)
            or any(v not in {'sufficient', 'insufficient', 'uncertain'} for v in labels)
            or any(isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w)
                   or w < 0 for w in weights)):
        raise ValueError('invalid_calibration_values')
    rows = [(float(s), label, float(w)) for s, label, w in zip(scores, labels, weights)
            if label != 'uncertain']
    sufficient = math.fsum(w for _, label, w in rows if label == 'sufficient')
    insufficient = math.fsum(w for _, label, w in rows if label == 'insufficient')
    if sufficient <= 0 or insufficient <= 0:
        raise ValueError('both_evidence_classes_required')
    unique = sorted({s for s, _, _ in rows})
    thresholds = [math.nextafter(unique[0], -math.inf)]
    thresholds += [(a + b) / 2 for a, b in zip(unique, unique[1:])]
    thresholds += [math.nextafter(unique[-1], math.inf)]
    candidates = []
    for tau in thresholds:
        tp = math.fsum(w for s, label, w in rows if s < tau and label == 'insufficient')
        fp = math.fsum(w for s, label, w in rows if s < tau and label == 'sufficient')
        fn = math.fsum(w for s, label, w in rows if s >= tau and label == 'insufficient')
        candidates.append({'tau': tau, 'tp': tp, 'fp': fp, 'fn': fn,
                           'f1': 2*tp / (2*tp + fp + fn),
                           'sufficient_abstention_rate': fp / sufficient})
    best = max(candidates, key=lambda c: (c['f1'], -c['sufficient_abstention_rate'], -c['tau']))
    return {**best, 'candidates': candidates, 'confirmed_count': len(rows),
            'excluded_uncertain': len(scores)-len(rows),
            'sufficient_weight': sufficient, 'insufficient_weight': insufficient,
            'selection_rule': 'max_f1_then_min_sufficient_abstention_then_min_tau'}
