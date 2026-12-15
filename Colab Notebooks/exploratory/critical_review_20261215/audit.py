"""КР1. Arithmetic replay of published SKT1 tables; no new electrical or medical data."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'hidden_ct_20261215' / 'run'
ID = '5b2f4d82b73c51c022cc5c6154ee017cd20213b9d4040552862da561ae4a5fbb'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify(name, expected):
    s = (SRC / name).read_text(encoding='utf-8')
    require(sha256(s.encode()).hexdigest() == expected, name)
    return s


FILES = {l[66:]:l[:64] for l in verify('SHA256SUMS.txt', ID).splitlines()}
verify('inverse.py', FILES['inverse.py'])
sys.path.insert(0, str(SRC))
from inverse import interval


def records(name):
    return list(csv.DictReader(io.StringIO(verify(name, FILES[name]))))


def key(row):
    return tuple(int(row[n]) for n in ('rr', 'start', 'stop'))


def one(rows, **filters):
    result, = [t for t in rows if all(t[f] == s for f, s in filters.items())]
    return result


def save(name, data, write):
    content = io.StringIO(newline='')
    out = csv.DictWriter(content, fieldnames=data[0].keys(), lineterminator='\n')
    out.writeheader()
    for r in data:
        out.writerow({k: format(v, '.11g') if isinstance(v, (float, np.floating)) else v
                      for k, v in r.items()})
    file = HERE / name
    if write and not file.exists():
        with file.open('x', encoding='utf-8', newline='') as fp:
            fp.write(content.getvalue())
    require(file.read_text(encoding='utf-8') == content.getvalue(), name)


def calibration(transitions):
    """Reconstruct changes from phase 14 by summing adjacent differences within RR1."""
    ref = records('summary.csv')
    raw = records('errors.csv')
    hold = [r for r in transitions if r['rr'] == '2']
    for version, field in [('v2','LV_ml'), ('v1','alternate_LV_ml')]:
        h, lv = (np.cumsum([float(r[k]) for r in transitions if r['rr'] == '1'])
                 for k in ('external_ml', field))
        for law, b in [('half', 0.5), ('personal', (h @ lv) / (h @ h))]:
            errors = []
            for t in hold:
                e = float(b)*float(t['external_ml']) - float(t[field])
                orig = one(raw, variant='knownH', version=version, law=law, rr='2', start=t['start'])
                np.testing.assert_allclose([b, e], [float(orig['k']), float(orig['error_ml'])],
                                           rtol=0., atol=1e-8)
                errors.append(e)
            rmse = np.linalg.norm(errors) / np.sqrt(len(errors))
            check = one(ref, variant='knownH', version=version, law=law, rr='2')
            require(abs(rmse - float(check['RMSE_ml'])) < 1e-8, 'known H')
            yield dict(version=version, law=law, coefficient=b, first_error_ml=errors[0],
                       second_error_ml=errors[1], rmse_ml=rmse)


def bounded(A, y, common):
    # The original SKT1 channel tolerance in mOhm. No clinical error model.
    box = np.array([[-60., 60.], [-.001, .001] if common else [0., 0.]])
    ext = interval(A, box, y, 1.)
    for sign in [1, -1]:
        res = linprog([sign,0], A_ub=np.vstack((A,-A)), b_ub=np.r_[y+1,-y+1],
                      bounds=box, method='highs')
        if ext is None:
            require(res.status == 2, 'empty interval')
        else:
            require(res.success and abs(res.x[0] - ext[0 if sign==1 else 1]) < 1e-7, 'LP')
    return ext


def replay(transitions):
    src = records('sensitivity.csv')
    f = [one(src, case='native', step='main', lead=ch) for ch in ('T','B')]
    A = np.array([[float(r['V_ml']), float(r['lnS'])+float(r['lnF'])] for r in f])
    weights = np.linalg.solve(A.T, np.array([1., 0.]))
    directions = A / np.linalg.norm(A, axis=0)
    angle = np.degrees(np.arccos(abs(directions[:, 0] @ directions[:, 1])))
    print('Volume weights (ml/mOhm), worst change for 1 mOhm per lead (ml), '
          'acute angle (deg):', weights, np.linalg.norm(weights, 1), angle)
    residuals = records('residual.csv')
    require([key(r) for r in residuals] == [key(t) for t in transitions], 'pairs')
    for t, r in zip(transitions, residuals, strict=True):
        truth = float(t['external_ml'])
        y, motion, delta = (np.array([float(r[p+c]) for c in ('T','B')])
                            for p in ('y','move','residual'))
        np.testing.assert_allclose(y-motion-A[:,0]*truth, delta, rtol=0., atol=1e-8)
        for label, obs in [('known', y-motion), ('ignored', y)]:
            # Unknowns are the outer volume change and one common logarithmic change.
            v, s = np.linalg.solve(A, obs)
            np.testing.assert_allclose(weights @ obs, v, rtol=0., atol=1e-10)
            np.testing.assert_allclose(A @ [v,s], obs, rtol=0., atol=1e-10)
            valid = abs(v)<=60. and abs(s)<=.001
            np.testing.assert_allclose(np.linalg.solve(A, obs-A[:,0]*truth), [v-truth,s],
                                       rtol=0., atol=1e-10)
            out = dict(rr=t['rr'], start=t['start'], stop=t['stop'], motion=label,
                       external_ml=truth, yT_mohm=obs[0], yB_mohm=obs[1],
                       true_volume_max_residual_mohm=max(abs(obs-A[:,0]*truth)),
                       unconstrained_ml=v, unconstrained_common_dlnrho=s,
                       in_box=int(valid), error_ml=v-truth if valid else '',
                       wrong_sign=int(v*truth < 0) if valid else '',
                       exact_residual_mohm=max(abs(A @ [v,s]-obs)))
            for name in ('fixed', 'tied'):
                ext = bounded(A, obs, name=='tied')
                inside = ext is not None and ext[0]-1e-8 <= truth <= ext[1]+1e-8
                if name == 'fixed':
                    require(inside == (out['true_volume_max_residual_mohm']<=1.), 'fixed ρ')
                if name == 'tied' and valid:
                    require(ext[0]-1e-8 <= v <= ext[1]+1e-8, 'tied ρ')
                out.update({name+'_low_ml':ext[0] if ext else '', name+'_high_ml':ext[1] if ext else '',
                            name+'_refused':int(ext is None), name+'_contains_truth':int(inside)})
            yield out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write', action='store_true')
    args = cli.parse_args()
    data = records('transitions.csv')
    require([key(t) for t in data] == [(n,x,y) for n,seq in
        [(1,[14,23,33,43,53,62,72,82,92]),(2,[1,11,21])] for x,y in zip(seq,seq[1:])], 'RR order')
    result = list(replay(data))
    save('calibration.csv', list(calibration(data)), args.write)
    save('outer_volume.csv', result, args.write)
    print('Two CT labels, two laws, ten transitions, 40 intervals, 80 LP checks.')
    for motion in ('known','ignored'):
        for rr in ('1','2'):
            group = [r for r in result if r['rr']==rr and r['motion']==motion]
            print(motion, rr, len(group), {k:sum(r[k] for r in group) for k in
                ('in_box','fixed_refused','fixed_contains_truth','tied_refused','tied_contains_truth')})
