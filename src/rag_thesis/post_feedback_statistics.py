"""Frozen post-feedback grounding contrasts (NumPy 2.3.5; seed 54).

Pure calculation extracted from the table 7-1 generator. Inputs are normalized
private records or synthetic fixtures, never loaded by this module. The fixed
study shapes (60 original questions and 24 extension questions) are deliberate.
Use without python -O: assertions enforce the original sampling contract.
This is not a generic arbitrary-cohort bootstrap API.
"""
import numpy as np
SEED = 54
DRAWS = 2000

def weights(qids, labels, cells, initial):
    sources = [labels[q]['source_doc_id'] for q in qids]
    groups, idx = np.unique(sources, return_inverse=True)
    rng = np.random.Generator(np.random.PCG64(SEED))
    n = len(qids)
    if initial:
        # Same cluster order, random integers and 1:1 post-stratification as frozen report_v24.
        assert n == len(groups) == 60
        count = np.array([np.bincount(rng.integers(len(groups), size=len(groups)),
                                      minlength=len(groups))[idx] for _ in range(DRAWS)], dtype=float)
        kind = np.array([labels[q]['is_impossible'] for q in qids])
        assert np.count_nonzero(kind) == n // 2
        for flag in [False, True]:
            mask = kind == flag
            mass = count[:, mask].sum(axis=1)
            assert np.all(mass > 0)
            count[:, mask] *= (0.5 / mass)[:, None]
    else:
        # Extension sampling selected six different questions per cell. Here all 24 sources differ.
        assert n == len(groups) == 24
        count = np.zeros((DRAWS, n))
        for g in range(1, 5):
            pos = sorted((j for j, q in enumerate(qids) if cells[q] == g), key=lambda j: sources[j])
            assert len(pos) == 6
            indexes = rng.integers(len(pos), size=(DRAWS, len(pos)))
            count[:, pos] = np.stack([np.bincount(v, minlength=len(pos)) for v in indexes])
        assert np.all(count.sum(axis=1) == n)
    return count


def bootstrap(scope, mapping, labels, cells, wave):
    qids = sorted(scope['parents'])
    draw = weights(qids, labels, cells, wave == 'initial')
    point, samples = {}, {}
    for s in scope['strategies']:
        keys = [scope['answer_keys'][q][s] for q in qids]
        assert all(k is None or k in mapping for k in keys)
        num = np.array([mapping.get(k) == 'H' for k in keys], dtype=float)
        answered = np.array([k is not None for k in keys], dtype=float)
        for unit, denom in [('question', np.ones(len(keys))), ('answered', answered)]:
            point[s, unit] = float(num.sum() / denom.sum()) if denom.sum() else None
            sampled_denom = draw @ denom
            samples[s, unit] = np.divide(draw @ num, sampled_denom, out=np.full(DRAWS, np.nan),
                                         where=sampled_denom > 0)
    result = []
    for lhs, rhs in [('D', 'C'), ('B', 'D')]:
        for unit in ['question', 'answered']:
            values = samples[lhs, unit] - samples[rhs, unit]
            finite = values[np.isfinite(values)]
            low, high = np.percentile(finite, [2.5, 97.5], method='linear')
            result.append(dict(wave=wave, pair=lhs + '-' + rhs, denominator=unit,
                               point=point[lhs, unit] - point[rhs, unit], lower=float(low),
                               upper=float(high), valid=len(finite), draws=DRAWS,
                               both_denominators_required=True, zero_denominator=DRAWS-len(finite)))
    return result


