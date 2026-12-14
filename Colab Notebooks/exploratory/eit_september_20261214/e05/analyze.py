"""Recheck E05 solutions and report matched comparisons at fixed respiratory states."""
import argparse
import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e04'))
from results import RUN, BOUNDS, read, write, test_pulse as verify_pulse, norm
from omitted import folds, prediction

LEVELS = (5, 10, 15, 20, 25, 30, 40)
NAMES = ('soft', 'heart', 'bone', 'lung', 'fat')
LABELS = ('background', 'blood', 'bones', 'lungs', 'fat')
MODES = ('box', 'free')


def load(path):
    return loadmat(path, simplify_cells=True)


def check_pulse(f, vv, pairs, groups, u, fat):
    free = np.asarray([True, True, False, True, fat])
    assert np.array_equal(u['free'], free) and len(pairs) == u['n']
    J, cos, delta = verify_pulse(vv, pairs, dict(f, fixed=~free), u)
    dv = vv[:, pairs[:, 1]-1] - vv[:, pairs[:, 0]-1]
    scale = np.abs(f['V_pred'])[:, None]
    d = dv / scale
    c, fit, hold = prediction(J, d, groups)
    np.testing.assert_allclose(np.expm1(-c), u['cycle_delta'], atol=1e-10)
    changes = np.expm1(-c) / f['sigma'][free, None]
    q = np.percentile(changes, [25, 75], axis=1, method='hazen')
    np.testing.assert_allclose(q, [u['p25'], u['p75']], atol=1e-8)
    np.testing.assert_allclose(np.linalg.cond(J), u['cond'], rtol=1e-9)
    omitted = 100 * np.median(norm(d-hold) / norm(d))
    plain = 100 * np.median(norm((d-hold)*scale) / norm(dv))
    return dict(omitted=omitted, plain=plain, changes=changes, cos=cos, log=c,
                residual=norm(d-fit) / norm(d))


def compute():
    arc = RUN / 'arc'
    out = RUN / 'e05'
    rows, tissues, matched = [], [], []
    for rec in (6, 8):
        groups = folds(load(arc / f'bench{rec:02d}.mat')['op'])
        signal = load(arc / ('frames06.mat' if rec == 6 else 'solo08.mat'))
        vv = signal['vv']
        for i in ([0] if rec == 6 else range(1, 8)):
            pairs = (signal['pairs'][i-1] if i else signal['pairs']).astype(int)
            assert len(pairs) == [15, 8, 7, 7, 8, 8, 7, 8][i]
            frame = int(signal['frames'][i-1] if i else signal['frames'])
            for mode in MODES:
                group, cycles = [], []
                for level in LEVELS:
                    job = load(out / mode / f's{i}_f{level:02d}.mat')
                    f, u, zero = job['f'], job['pulse'], job['zero']
                    assert np.array_equal(f['pairs'], pairs) and f['frame'] == frame
                    assert job['rho_fat'] == level and tuple(f['names']) == LABELS
                    assert f['exact'] and np.array_equal(f['fixed'], [0, 0, 1, 0, 1])
                    assert f['converged'] and np.all(np.diff(f['hist'][:, 0]) < 0)
                    assert np.all(f['sigma'] > 0) and np.isfinite(f['S']).all()
                    assert f['S'].shape == (208, 5)
                    rho = 1 / f['sigma']
                    np.testing.assert_allclose(rho[[2, 4]], [50, level], atol=1e-12)
                    np.testing.assert_allclose(f['vol'][4], 1319.484666075, atol=1e-5)
                    v, y = f['V_pred'], vv[:, frame-1]
                    assert np.array_equal(y, f['y']) and np.min(abs(v)) > np.finfo(float).eps
                    np.testing.assert_allclose([norm((y-v)/abs(v)), 100*norm(y-v)/norm(y)],
                                               [f['obj'], f['residual_pct']], rtol=1e-10)
                    a = check_pulse(f, vv, pairs, groups, u, True)
                    b = check_pulse(f, vv, pairs, groups, zero, False)
                    assert np.all(a['residual'] <= b['residual'] + 1e-10)
                    cycles.append(a['changes'][1])
                    key = dict(record=f'{rec:02d}', step=i, frame=frame, mode=mode,
                               fat_set=level, n=len(pairs))
                    row = dict(key)
                    active, outside = [], []
                    for j, name in enumerate(NAMES):
                        fixed = bool(f['fixed'][j])
                        estimated = bool(u['free'][j])
                        q = int(np.sum(u['free'][:j]))
                        bound = not fixed and bool(f['bound'][j])
                        if bound:
                            active.append(name)
                        lo, hi = BOUNDS[LABELS[j]] if j != 2 else (50, 50)
                        if not lo - 1e-8 <= rho[j] <= hi + 1e-8:
                            outside.append(name)
                        row[name] = rho[j]
                        row['d'+name] = u['delta'][j] if estimated else 0
                        row['d'+name+'_zero'] = zero['delta'][j] if zero['free'][j] else 0
                        tissues.append(dict(key, tissue=name, rho=rho[j], fixed=int(fixed),
                            at_bound=int(bound), delta=row['d'+name], delta_fixed=int(not estimated),
                            delta_pct=100*row['d'+name]/rho[j], zero_delta=row['d'+name+'_zero'],
                            q25=u['p25'][q] if estimated else '', q75=u['p75'][q] if estimated else '',
                            positive=int(u['pos'][q]) if estimated else ''))
                    assert not (mode == 'box' and outside)
                    assert not (mode == 'free' and active)
                    row.update(base_pct=f['residual_pct'], objective=f['obj'],
                        pulse_pct=u['res'], pulse_plain_pct=u['plain'], omitted_pct=a['omitted'],
                        omitted_plain_pct=a['plain'], zero_pulse_pct=zero['res'],
                        zero_plain_pct=zero['plain'], zero_omitted_pct=b['omitted'],
                        zero_omitted_plain_pct=b['plain'], pulse_cond=u['cond'],
                        cos_heart_fat=a['cos'][1,3], cos_soft_fat=a['cos'][0,3],
                        max_abs_log=np.max(np.abs(a['log'])), heart_pos=int(u['pos'][1]),
                        heart_q25=u['p25'][1], heart_q75=u['p75'][1],
                        heart_pct=u['pct'][1], fat_pct=u['pct'][4],
                        active='|'.join(active), outside='|'.join(outside),
                        iterations=len(f['hist'])-1, stop=f['stop'])
                    rows.append(row)
                    group.append(row)
                matched.append(heart_summary(group, np.array(cycles)))
    assert len(rows) == 112 and len(tissues) == 560
    return dict(sweep=rows, tissues=tissues, heart=matched, means=means(rows))


def heart_summary(group, cycles):
    assert [r['fat_set'] for r in group] == list(LEVELS)
    first, last = group[0], group[-1]
    result = {k:first[k] for k in ('record', 'step', 'frame', 'mode', 'n')}
    for k in ('heart', 'dheart', 'heart_pct', 'dheart_zero', 'base_pct', 'pulse_pct', 'omitted_pct'):
        vals = [r[k] for r in group]
        result.update({k+'_5':first[k], k+'_40':last[k], k+'_min':min(vals),
                       k+'_max':max(vals), k+'_swing':np.ptp(vals)})
    result.update(pairs_positive_all=int(np.all(cycles > 0, axis=0).sum()),
                  median_pair_swing=np.median(np.ptp(cycles, axis=0)),
                  max_pair_swing=np.ptp(cycles, axis=0).max(),
                  median_pair_iqr=np.median([r['heart_q75']-r['heart_q25'] for r in group]),
                  max_zero_shift=max(abs(r['dheart_zero']-r['dheart']) for r in group))
    return result


def means(rows):
    for_avg = ('base_pct', 'objective', 'pulse_pct', 'pulse_plain_pct', 'omitted_pct',
               'omitted_plain_pct', 'zero_pulse_pct', 'zero_omitted_pct',
               'heart', 'dheart', 'dheart_zero', 'dfat', 'fat_pct')
    out = []
    for mode in MODES:
        for lv in LEVELS:
            a = [r for r in rows if r['mode'] == mode and r['fat_set'] == lv]
            assert len(a) == 8
            out.append(dict(mode=mode, fat_set=lv, n_states=8,
                            at_bound=sum(bool(r['active']) for r in a),
                            outside=sum(bool(r['outside']) for r in a),
                            **{k:np.mean([r[k] for r in a]) for k in for_avg}))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for name, rows in compute().items():
        if args.check:
            saved = read(HERE, name)
            assert len(rows) == len(saved)
            for x, y in zip(rows, saved):
                assert set(x) == set(y)
                for k, v in x.items():
                    if isinstance(v, str):
                        assert v == y[k], k
                    else:
                        np.testing.assert_allclose(v, float(y[k]), rtol=2e-8, atol=1e-9)
        else:
            write(HERE, name, rows)
        print(name, len(rows))
