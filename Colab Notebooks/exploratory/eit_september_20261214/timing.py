"""Localize disagreement without replacing any GREIT-selected frames."""
from pathlib import Path
import argparse

import numpy as np
from compare import HERE, WORK, read_record, reference, write
from scipy.io import loadmat


def perturb(pairs, lo, hi):
    yield (-1, -1, 0), pairs
    for i, j in np.ndindex(pairs.shape):
        for shift in (-1, 1):
            t = pairs.copy()
            t[i, j] += shift
            if (t[0, 0] >= lo and t[-1, 1] <= hi and np.all(np.diff(t.ravel()) > 0)
                    and np.all(t[:, 1]-t[:, 0] < 20)):
                yield (i, j, shift), t


def check(work, output):
    ref = reference("reference", lambda r: (int(r['step']), r['compartment']))
    quality = reference("quality", lambda r: int(r['step']))
    summary = []
    for rec in ['06', '08']:
        v, sets = read_record(work, rec)
        for k, (lo, hi, frame, pairs) in enumerate(sets):
            step = 0 if rec == '06' else k+1
            label = 'frc' if not step else f'step{step}'
            f = loadmat(work / f'state_{label}.mat', simplify_cells=True)['f']
            free = ~f['fixed'].astype(bool)
            sigma = f['sigma'][free]
            names = f['names'][free]
            target = np.array([float(ref[step, name]['delta_rho_ohm_m']) for name in names])
            w = 1 / np.maximum(abs(f['V_pred']), np.finfo(float).eps)
            j = w[:, None] * f['S'][:, free] * sigma
            inv = np.linalg.pinv(j)
            candidates, deltas, residual = [], [], []
            for loc, t in perturb(pairs.astype(int), lo, hi):
                d = w[:, None]*(v[:, t[:, 1]-1]-v[:, t[:, 0]-1])
                x = inv @ d
                candidates.append(loc)
                deltas.append(np.expm1(-np.median(x, axis=1))/sigma)
                residual.append(100*np.median(np.linalg.norm(d-j@x, axis=0)/np.linalg.norm(d, axis=0)))
            deltas = np.array(deltas)
            score = np.max(abs(deltas/target-1), axis=1)
            best = int(np.argmin(score))
            i, j0, shift = candidates[best]
            for m, name in enumerate(names):
                summary.append(dict(record=rec, step=step, compartment=name,
                                   candidates=len(score)-1, ref_delta=target[m], auto_delta=deltas[0,m],
                                   min_delta=deltas[1:,m].min(), max_delta=deltas[1:,m].max(),
                                   max_rel_original_pct=100*score[0], max_rel_best_pct=100*score[best],
                                   best_pair_ordinal=i+1 if best else '', best_extremum=['min','max'][j0] if best else '',
                                   best_shift=shift, diagnostic_delta=deltas[best,m],
                                   diagnostic_res_pct=residual[best], ref_res_pct=quality[step]['pulse_res_pct']))
            print(step, float(score[0]), float(score[best]), candidates[best], residual[best], quality[step]['pulse_res_pct'])
    output.mkdir(exist_ok=True, parents=True)
    write(output,'timing_check',summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,default=WORK)
    parser.add_argument('--out',type=Path,default=HERE)
    args = parser.parse_args()
    check(args.work,args.out)
