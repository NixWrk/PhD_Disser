"""Within-trial checks on frozen cycles. Fits use chest data, not a prospective estimator."""
import argparse
import csv
import hashlib
import io
import numpy as np
from scalar_limit import decompose, HERE, require, save
from transfer import folder, frozen, SOURCE, load_arrays
from report import read, sha

F = np.arange(20, 180)
FIELDS_SHA = "4276fda9e66c6244cdb6501089d6de867b14909feb1e8407803cbcee6ffb55c8"


def contrasts(trials):
    source = (HERE / 'paired_fields.csv').read_text(encoding='utf-8-sig')
    require(hashlib.sha256(source.encode()).hexdigest() == FIELDS_SHA, 'fields')
    data = [r for r in csv.DictReader(io.StringIO(source))
            if r['subject'] == 'U2' and r['level'] == '2' and r['mode'] == 'active']
    require(len(data) == 12, 'fields count')
    for r in trials:
        num = int(r['record']) - 10
        a, c = [next(j for j in data if int(j['tepc']) == num and j['channel'] == label)
                for label in ('arm', 'tepc')]
        k = float(c['lung']) / float(a['lung'])
        require(abs(r['k_lung'] - k) < 1e-10, 'lung ratio')
        coeffs = {f'residual_{name}_ohm': float(c[name]) - k * float(a[name])
                  for name in ('heart', 'J_soft', 'J_ext', 'fat', 'bone')}
        yield dict(record=r['record'], tepc=num, k_lung=k, **coeffs)


def projection(x, y):
    require(float(x @ x) > 0, 'flat waveform')
    return float((x @ y)/(x @ x))


def rms(z):
    return float(np.sqrt(np.mean(z**2)))


def shifted(x, y, d):
    u = x[F - d]
    v = y[F]
    k = projection(u, v)
    return (rms(v-k*u), abs(d), d, k)


def compare(x, y, indices, name, key, k_lung):
    vals = [(np.median(x[i], axis=0), np.median(y[i], axis=0)) for i in indices]
    residuals = [v - projection(u, v)*u for u, v in vals]
    a, b = residuals
    cos = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    for fit, test in ((0, 1), (1, 0)):
        xt, yt = vals[fit]
        xv, yv = vals[test]
        _, _, d, kd = min(shifted(xt, yt, step) for step in range(-20, 21))
        k0 = shifted(xt, yt, 0)[3]
        require(np.isfinite(cos) and abs(cos) <= 1+1e-12, 'degenerate residual')
        yield dict(record=key, split=name, fit_part=fit+1,
                   n_fit=len(indices[fit]), n_test=len(indices[test]), status='descriptive',
                   residual_cos=cos, test_full_min_mohm=rms(residuals[test]),
                   k0=k0, k_shift=kd, shift_pct=d*.5,
                   test_lung_mohm=rms(yv[F] - k_lung*xv[F]),
                   test_scale_mohm=rms(yv[F] - k0*xv[F]),
                   test_shift_mohm=rms(yv[F] - kd*xv[F-d]))


def within(trials):
    meta, inputs = frozen(folder(SOURCE))
    root = folder('forecast_v1')/'score'
    path = root/'observations.npz'
    require(sha(path) == read(root/'receipt.json')['files'][path.name], 'observations')
    chest = load_arrays(path)
    for r in trials:
        key, n = r['record'], r['n']
        x = inputs[key+'_main'][:, :, 0]
        y = chest[key+'_main']
        events = np.asarray(meta[key]['windows']['main']['accepted'])
        require(events.shape[0] == n and np.all(np.diff(events[:, 0])>0), 'cycle order')
        require(x.shape == y.shape == (n, 200), 'matched cycles')
        ids = np.arange(n)
        for label, ix in [('time', (ids[:n//2], ids[n//2:])), ('odd_even', (ids[::2], ids[1::2]))]:
            require(sorted(np.concatenate(ix)) == list(ids), 'exclusive halves')
            if min(map(len, ix)) < 5:
                yield dict(record=key, split=label, fit_part='', n_fit=len(ix[0]), n_test=len(ix[1]),
                           status='too_few', residual_cos='', test_full_min_mohm='', k0='', k_shift='',
                           shift_pct='', test_lung_mohm='', test_scale_mohm='', test_shift_mohm='')
            else:
                yield from compare(x, y, ix, label, key, r['k_lung'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write', action='store_true')
    args = cli.parse_args()
    trials = list(decompose())
    results = list(within(trials))
    save('residual_halves.csv', results, args.write)
    save('residual_fields.csv', list(contrasts(trials)), args.write)
    print('checks', len(results), 'eligible directions', sum(r['status']=='descriptive' for r in results))
