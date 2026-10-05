"""원래 QA 자동 점수와 사람 근거 감사를 구별하는 분모 명시형 지표."""
import math

from .evaluation_contracts import EvaluationRow, finite_number
from .scoring import score_original


def metric_report(rows: list[EvaluationRow], strategy: str, weights: list[float] | None = None) -> dict:
    if not rows or any(not isinstance(row, EvaluationRow) for row in rows):
        raise ValueError('evaluation_rows_required')
    if len({row.query.query_id for row in rows}) != len(rows) or any(strategy not in row.predictions for row in rows):
        raise ValueError('duplicate_query_or_missing_strategy')
    if len({row.predictions[strategy].run_config_id for row in rows}) != 1:
        raise ValueError('mixed_run_config')
    audit_present = [row.annotation is not None for row in rows]
    if any(audit_present) and not all(audit_present):
        raise ValueError('audit_and_automatic_cohorts_must_be_separate')
    weights = [1.] * len(rows) if weights is None else list(weights)
    if len(weights) != len(rows):
        raise ValueError('weight_length_mismatch')
    for weight in weights:
        finite_number(weight, 'weight', 0)
    if not math.isfinite(math.fsum(weights)) or math.fsum(weights) <= 0:
        raise ValueError('positive_finite_weight_required')
    active = [(r, float(w)) for r, w in zip(rows, weights) if w > 0]
    points = []
    for row, weight in active:
        prediction = row.predictions[strategy]
        timings = prediction.timing_ms
        if set(timings) != {'retrieval', 'judge', 'gate', 'answer'}:
            raise ValueError('timing_stages_required')
        for value in timings.values():
            finite_number(value, 'latency', 0)
        if set(prediction.finish_reason) != {'judge', 'answer'}:
            raise ValueError('finish_stages_required')
        calls = sum(x != 'not_called' for x in prediction.finish_reason.values())
        token_sums = {}
        for direction, values in [('input', prediction.input_tokens), ('output', prediction.output_tokens)]:
            if set(values) != {'judge', 'answer'}:
                raise ValueError('token_stages_required')
            for value in values.values():
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError('invalid_token_count')
            token_sums[direction] = None if any(x is None for x in values.values()) else sum(values.values())
        label = row.annotation.evidence_label if row.annotation else None
        if label is not None and label not in ('sufficient', 'insufficient', 'uncertain'):
            raise ValueError('invalid_evidence_label')
        original = score_original(prediction.status, prediction.answer_text,
                                  list(row.original.references), row.original.is_impossible)
        grounded = 0.
        if label == 'sufficient':
            grounded = score_original(prediction.status, prediction.answer_text,
                                      list(row.annotation.accepted_answers), False)['em']
        points.append({'weight': weight, 'original': original, 'impossible': row.original.is_impossible,
                       'status': prediction.status, 'label': label, 'grounded': grounded,
                       'latency': math.fsum(timings.values()), 'calls': calls, **token_sums})

    def ratio(selected, numerator, denominator=lambda p: 1.):
        num = math.fsum(p['weight'] * numerator(p) for p in selected)
        den = math.fsum(p['weight'] * denominator(p) for p in selected)
        return {'value': num / den if den else None, 'numerator': num, 'denominator': den,
                'count': len(selected), 'warnings': [] if den else ['zero_denominator']}

    metrics = {}
    for group, subset in [('original', points), ('possible', [p for p in points if not p['impossible']]),
                          ('impossible', [p for p in points if p['impossible']]),
                          ('answered', [p for p in points if p['status'] == 'answer'])]:
        for score in ('em', 'char_f1'):
            metrics[f'{group}.{score}'] = ratio(subset, lambda p, k=score: p['original'][k])
    for name, status in [('coverage', 'answer'), ('abstention_rate', 'abstain'), ('error_rate', 'error')]:
        metrics[name] = ratio(points, lambda p, s=status: p['status'] == s)

    confirmed = [p for p in points if p['label'] in ('sufficient', 'insufficient')]
    insufficient = [p for p in confirmed if p['label'] == 'insufficient']
    sufficient = [p for p in confirmed if p['label'] == 'sufficient']
    abstentions = [p for p in confirmed if p['status'] == 'abstain']
    answers = [p for p in confirmed if p['status'] == 'answer']
    metrics['evidence.insufficient_answer_rate'] = ratio(insufficient, lambda p: p['status'] == 'answer')
    metrics['evidence.sufficient_abstention_rate'] = ratio(sufficient, lambda p: p['status'] == 'abstain')
    metrics['evidence.abstention_precision'] = ratio(abstentions, lambda p: p['label'] == 'insufficient')
    metrics['evidence.abstention_recall'] = ratio(insufficient, lambda p: p['status'] == 'abstain')
    metrics['evidence.abstention_f1'] = ratio(
        confirmed,
        lambda p: 2 * (p['label'] == 'insufficient' and p['status'] == 'abstain'),
        lambda p: (2 if p['status'] == 'abstain' else 1) if p['label'] == 'insufficient' else int(p['status'] == 'abstain'))
    metrics['evidence.grounded_em'] = ratio(answers, lambda p: p['grounded'])
    metrics['evidence.insufficient_nonabstention_rate'] = ratio(insufficient, lambda p: p['status'] != 'abstain')
    if not any(audit_present):
        for key in metrics:
            if key.startswith('evidence.'):
                metrics[key] = {'value': None, 'numerator': None, 'denominator': None, 'count': 0, 'warnings': ['not_audited']}

    metrics['latency.mean_ms'] = ratio(points, lambda p: p['latency'])
    total = math.fsum(p['weight'] for p in points)
    for name, percentile in [('median_ms', .5), ('p95_ms', .95)]:
        cumulative, selected = 0., None
        for point in sorted(points, key=lambda p: p['latency']):
            cumulative += point['weight']
            if cumulative >= percentile * total:
                selected = point['latency']
                break
        metrics['latency.' + name] = {'value': selected, 'numerator': None, 'denominator': total,
                                      'count': len(points), 'warnings': []}
    metrics['calls.mean'] = ratio(points, lambda p: p['calls'])
    for direction in ('input', 'output'):
        observed = [p for p in points if p[direction] is not None]
        result = ratio(observed, lambda p, d=direction: p[d])
        missing = len(points) - len(observed)
        if missing:
            result['warnings'].append(f'missing_observations:{missing}')
        metrics[f'tokens.{direction}_mean'] = result
    return {'metrics': metrics, 'metadata': {
        'strategy': strategy, 'question_count': len(rows), 'positive_weight_count': len(points),
        'weight_sum': total, 'cohort': 'human_audit' if all(audit_present) else 'original_qa',
        'evidence_counts': {label: sum(p['label'] == label for p in points) for label in ('sufficient', 'insufficient', 'uncertain')},
        'latency_kind': 'summed_estimated_end_to_end',
        'quantile_method': 'first_value_with_cumulative_positive_weight_at_least_p',
        'peak_vram_included_in_latency': False, 'official_klue_metric': False}}
