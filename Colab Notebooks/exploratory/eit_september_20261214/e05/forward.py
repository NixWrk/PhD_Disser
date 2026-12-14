"""Nonlinear forward check of every box pulse, with the original pairs and weights."""
import sys
import numpy as np
from analyze import RUN, HERE, load, read, write, norm


def compute():
    data = {s: load(RUN/'arc'/name)['vv'] for s, name in
            [('06','frames06.mat'), ('08','solo08.mat')]}
    rows = []
    for r in read(HERE, 'sweep'):
        if r['mode'] != 'box':
            continue
        i = int(r['step'])
        file = f"s{i}_f{int(r['fat_set']):02d}.mat"
        root = RUN/'e05'
        job = load(root/'box'/file)
        f, u = job['f'], job['pulse']
        prediction = load(root/f'part{1+i%2}'/file)['pred']
        a, b = f['pairs'].astype(int).T
        vv = data[r['record']]
        dv = vv[:, b-1] - vv[:, a-1]
        scale = np.abs(f['V_pred'])[:, None]
        active = u['free'].astype(bool)
        J = f['S'][:, active]*f['sigma'][active] / scale
        lin = J @ (-np.log1p(u['cycle_delta']))
        d, full = dv/scale, prediction/scale
        assert np.isfinite(full).all() and full.shape == (208, int(r['n']))
        error = 100*norm(d-lin)/norm(d)
        exact = 100*norm(d-full)/norm(d)
        discrepancy = 100*norm(full-lin)/norm(d)
        np.testing.assert_allclose(np.median(error), float(r['pulse_pct']), rtol=1e-10)
        assert np.all(abs(exact-error) <= discrepancy+1e-8)
        row = {k:r[k] for k in ('record','step','fat_set','n')}
        row.update(linear_pct=np.median(error), nonlinear_pct=np.median(exact),
                   shift_pp=np.median(exact)-np.median(error),
                   median_discrepancy_pct=np.median(discrepancy),
                   max_discrepancy_pct=np.max(discrepancy),
                   nonlinear_plain_pct=100*np.median(norm(dv-prediction)/norm(dv)))
        rows.append(row)
    assert len(rows)==56 and sum(int(r['n']) for r in rows)==476
    return rows


if __name__ == '__main__':
    rows = compute()
    if '--check' in sys.argv:
        saved = read(HERE, 'forward')
        assert len(rows)==len(saved)
        for x, y in zip(rows, saved):
            assert set(x)==set(y)
            np.testing.assert_allclose([float(x[k]) for k in x], [float(y[k]) for k in x],
                                       rtol=1e-7, atol=1e-8)
    else:
        write(HERE, 'forward', rows)
    print('56 settings, 476 pair predictions checked')
