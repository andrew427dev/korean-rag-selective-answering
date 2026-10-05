"""원지문 단위 대응 재표집과 원래 QA 보정의 OOB 진단. 실제 계산은 학교 Job용."""
from collections import Counter
import math
import numpy as np

from .evaluation_contracts import CalibrationRow, EvaluationRow, finite_number, nonempty
from .evaluation_metrics import metric_report
from .qa_calibration import score_threshold, select_qa_threshold


def cluster_draw(source_ids: list[str], rng) -> dict[str, int]:
    if not source_ids:
        raise ValueError('source_ids_required')
    for source in source_ids:
        nonempty(source, 'source_id')
    unique = sorted(set(source_ids))
    indices = rng.integers(0, len(unique), size=len(unique))
    counts = Counter(unique[int(index)] for index in indices)
    return {source: counts[source] for source in unique}


def summarize_interval(samples, point, total_repetitions, invalid_reasons):
    if type(total_repetitions) is not int or total_repetitions <= 0:
        raise ValueError('positive_repetitions_required')
    if any(type(x) is not int or x < 0 for x in invalid_reasons.values()) or len(samples) + sum(invalid_reasons.values()) != total_repetitions:
        raise ValueError('repetition_accounting_mismatch')
    for sample in samples:
        finite_number(sample, 'bootstrap_sample')
    warnings = []
    if len(samples) < math.ceil(.95 * total_repetitions):
        warnings.append('unstable_valid_repetitions')
    if samples:
        lower, upper = [float(x) for x in np.percentile(samples, [2.5, 97.5], method='linear')]
        if lower == upper:
            warnings.append('degenerate_interval_not_zero_uncertainty')
    else:
        lower, upper = None, None
        warnings.append('no_valid_repetitions')
    return {'point': point, 'lower': lower, 'upper': upper, 'valid_repetitions': len(samples),
            'total_repetitions': total_repetitions, 'invalid_reasons': dict(invalid_reasons),
            'warnings': warnings, 'interval_method': 'percentile_linear_2.5_97.5'}


def _validate_repetitions(seed, repetitions):
    if type(seed) is not int or seed < 0 or type(repetitions) is not int or repetitions <= 0:
        raise ValueError('invalid_random_parameters')


def _balanced_weights(rows, multiplicities, sources):
    raw = [multiplicities[source] for source in sources]
    mass = {kind: math.fsum(w for row, w in zip(rows, raw) if row.original.is_impossible == kind) for kind in (False, True)}
    if not all(mass.values()):
        return None
    return [.5 * w / mass[row.original.is_impossible] for row, w in zip(rows, raw)]


def paired_bootstrap(rows: list[EvaluationRow], *, seed: int = 45, repetitions: int = 2000) -> dict:
    _validate_repetitions(seed, repetitions)
    if not rows or any(not isinstance(row, EvaluationRow) or set(row.predictions) != set('ABCD') for row in rows):
        raise ValueError('paired_four_strategy_rows_required')
    rows = sorted(rows, key=lambda row: row.query.query_id)
    point = {s: metric_report(rows, s) for s in 'ABCD'}
    keys = list(point['A']['metrics'])
    samples = {s: {key: [] for key in keys} for s in 'ABCD'}
    invalid = {s: {key: Counter() for key in keys} for s in 'ABCD'}
    differences = {key: [] for key in keys}
    difference_invalid = {key: Counter() for key in keys}
    sources = [row.query.source_doc_id for row in rows]
    rng = np.random.Generator(np.random.PCG64(seed))
    resamples = []
    for index in range(repetitions):
        multiplicity = cluster_draw(sources, rng)
        weights = _balanced_weights(rows, multiplicity, sources)
        record = {'index': index, 'source_multiplicity': multiplicity,
                  'shared_by_strategies': list('ABCD'),
                  'query_weights': None if weights is None else {row.query.query_id: weight for row, weight in zip(rows, weights)}}
        resamples.append(record)
        if weights is None:
            record['invalid_reason'] = 'missing_original_type'
            for key in keys:
                difference_invalid[key]['missing_original_type'] += 1
                for s in 'ABCD':
                    invalid[s][key]['missing_original_type'] += 1
            continue
        reports = {s: metric_report(rows, s, weights)['metrics'] for s in 'ABCD'}
        for key in keys:
            for s in 'ABCD':
                value = reports[s][key]['value']
                if value is None:
                    reason = 'not_audited' if 'not_audited' in reports[s][key]['warnings'] else 'zero_denominator'
                    invalid[s][key][reason] += 1
                else:
                    samples[s][key].append(value)
            c, d = reports['C'][key]['value'], reports['D'][key]['value']
            if c is None or d is None:
                reason = 'not_audited' if 'not_audited' in reports['C'][key]['warnings'] else 'zero_denominator'
                difference_invalid[key][reason] += 1
            else:
                differences[key].append(d - c)
    by_strategy = {s: {key: summarize_interval(samples[s][key], point[s]['metrics'][key]['value'], repetitions, invalid[s][key]) for key in keys} for s in 'ABCD'}
    metrics = {}
    for key in keys:
        c, d = point['C']['metrics'][key]['value'], point['D']['metrics'][key]['value']
        delta = None if c is None or d is None else d - c
        metrics[key] = summarize_interval(differences[key], delta, repetitions, difference_invalid[key])
        metrics[key]['delta_d_minus_c'] = delta
    return {'seed': seed, 'repetitions': repetitions, 'cluster_unit': 'source_doc_id',
            'original_type_weighting': '50:50_in_each_resample', 'primary_comparison': 'original.char_f1:D-C',
            'point_reports': point, 'strategies': by_strategy, 'metrics': metrics, 'resamples': resamples}


def calibration_oob(rows: list[CalibrationRow], *, seed: int = 47, repetitions: int = 1000) -> dict:
    _validate_repetitions(seed, repetitions)
    if not rows or any(not isinstance(row, CalibrationRow) for row in rows):
        raise ValueError('calibration_rows_required')
    rows = sorted(rows, key=lambda row: row.query_id)
    base = select_qa_threshold(rows)
    sources = [row.source_doc_id for row in rows]
    rng = np.random.Generator(np.random.PCG64(seed))
    invalid, resamples = Counter(), []
    for index in range(repetitions):
        multiplicity = cluster_draw(sources, rng)
        inbag = sorted(s for s, count in multiplicity.items() if count)
        oob = sorted(s for s, count in multiplicity.items() if not count)
        record = {'index': index, 'source_multiplicity': multiplicity,
                  'inbag_source_ids': inbag, 'oob_source_ids': oob, 'valid': False}
        resamples.append(record)
        iw = _balanced_weights(rows, multiplicity, sources)
        ow = _balanced_weights(rows, {s: int(count == 0) for s, count in multiplicity.items()}, sources)
        if not oob or iw is None or ow is None:
            reason = 'empty_oob' if not oob else 'missing_original_type'
            record['invalid_reason'] = reason
            invalid[reason] += 1
            continue
        selection = select_qa_threshold(rows, iw)
        record.update(valid=True, selected_tau=selection['tau'],
                      candidate_taus=[x['tau'] for x in selection['candidates']],
                      inbag_weights={row.query_id: w for row, w in zip(rows, iw)},
                      oob_weights={row.query_id: w for row, w in zip(rows, ow)},
                      inbag={'mean_char_f1': selection['mean_char_f1'], 'mean_em': selection['mean_em'], 'coverage': selection['coverage']},
                      oob=score_threshold(rows, selection['tau'], ow))
    valid = [x for x in resamples if x['valid']]
    summaries = {key: summarize_interval([x['oob'][key] for x in valid], base[key], repetitions, invalid)
                 for key in ('mean_char_f1', 'mean_em', 'coverage')}
    return {'seed': seed, 'repetitions': repetitions, 'base_selection': base, 'base_tau_changed': False,
            'valid_repetitions': len(valid), 'invalid_reasons': dict(invalid),
            'warnings': ['unstable_valid_repetitions'] if len(valid) < math.ceil(.95 * repetitions) else [],
            'tau_distribution': [x['selected_tau'] for x in valid],
            'oob_diagnostics': summaries, 'is_independent_final_evaluation': False,
            'is_tau_confidence_interval': False, 'resamples': resamples}
