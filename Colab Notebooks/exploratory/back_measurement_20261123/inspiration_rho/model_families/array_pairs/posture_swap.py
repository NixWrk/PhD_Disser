"""Swap U1's 60 mm wall calibration and 140/200 mm observations independently.

Uses verified, previously solved FEM points. The crossed interior estimate
is interpolated in log lung resistivity; no new FEM solve is performed.
Run with python -B posture_swap.py.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import minimize_scalar

from verify_pairs import HERE, PRIVATE, R0, read_csv, read_json, sha


POSTURES = ('seated', 'lying')
SIZES = (140, 200)


def samples_for(wall, size, cache):
    wall_rho = [float(wall[f'rho_{tissue}_ohm_m']) for tissue in ('soft', 'bone', 'heart', 'fat')]
    samples = {}
    for row in cache:
        rho = row['rho_ohm_m']
        if row['size_mm'] != size or rho[:1] + rho[2:] != wall_rho:
            continue
        path = Path(row['source'])
        source = read_json(path)
        assert sha(path) == row['source_sha256'], path
        for field in ('rho_ohm_m', 'size_mm', 'Z_ohm', 'J_logrho_ohm'):
            assert source[field] == row[field], (path, field)
        assert abs(source['qc']['system_relative_residual']) < 1e-7
        assert abs(source['qc']['reciprocity_ohm']) < 1e-7
        point = row['Z_ohm'], row['J_logrho_ohm'][1]
        if rho[1] in samples:
            np.testing.assert_allclose(samples[rho[1]], point, rtol=0, atol=1e-9)
        samples[rho[1]] = point
    return samples


def fit(curves, observed, lo, hi):
    edges = np.unique(np.concatenate(([lo, hi], *(c.x for c in curves))))
    edges = edges[(edges >= lo) & (edges <= hi)]

    def sse(t):
        return float(np.sum((np.array([curve(t) for curve in curves]) - observed)**2))

    candidates = list(edges)
    for left, right in zip(edges, edges[1:]):
        if right - left > 1e-10:
            optimum = minimize_scalar(sse, bounds=(left, right), method='bounded',
                                      options={'xatol': 1e-12})
            assert optimum.success
            candidates.append(optimum.x)
    best = min(candidates, key=sse)
    return math.exp(best), math.sqrt(sse(best) / len(observed))


def main():
    rows = [r for r in read_csv(HERE / 'fem_pairs.csv')
            if r['participant'] == 'U1' and r['heldout_mm'] == '100']
    measured = {r['posture']: r for r in rows if r['model'] == 'pure_fem_separate_q'}
    common = {r['posture']: r for r in rows if r['model'] == 'pure_fem_common'}
    cache = [row for family in ('fem_pairs', 'fem_pair_limits')
             for row in read_json(PRIVATE / 'model_families' / 'array_pairs' /
                                  family / 'U1' / 'cache.local.json')['rows']]
    fixed_lung = {}
    wall_control = []
    crossed = []
    for wall_posture in POSTURES:
        wall = measured[wall_posture]
        samples = [samples_for(wall, size, cache) for size in SIZES]
        fixed_lung[wall_posture] = [points[R0][0] for points in samples]
        shared = common[wall_posture]
        for field in ('observed60_ohm', 'rho_bone_ohm_m', 'rho_heart_ohm_m',
                      'stage1_lung_reference_ohm_m', 'ct_geometry', 'frequency_hz'):
            assert wall[field] == shared[field], field
        assert float(wall['stage1_lung_reference_ohm_m']) == R0
        z = np.array([float(wall[f'observed_{size}_ohm']) for size in SIZES])
        for model, chosen, predicted in (
                ('common', shared, [samples_for(shared, size, cache)[R0][0] for size in SIZES]),
                ('separate_q', wall, fixed_lung[wall_posture])):
            assert abs(float(chosen['error60_at_r0_ohm'])) < 1e-4
            assert all(float(chosen[f'observed_{size}_ohm']) == obs for size, obs in zip(SIZES, z))
            wall_control.append(dict(posture=wall_posture, wall=model, observed_ohm=z.tolist(),
                                     predicted_ohm=predicted,
                                     rmse_ohm=float(np.sqrt(np.mean((predicted-z)**2)))))
        hermite, pchip = [], []
        for points in samples:
            rho = sorted(points)
            assert rho[0] == float(wall['lung_lower_ohm_m']) and rho[-1] == 30
            voltage, derivatives = np.array([points[r] for r in rho]).T
            hermite.append(CubicHermiteSpline(np.log(rho), voltage, derivatives, extrapolate=False))
            pchip.append(PchipInterpolator(np.log(rho), voltage, extrapolate=False))
        for observation_posture in POSTURES:
            obs = measured[observation_posture]
            vec = [float(obs[f'observed_{size}_ohm']) for size in SIZES]
            for upper in (17, 30):
                lo, hi = np.log([float(wall['lung_lower_ohm_m']), upper])
                rho, rmse = fit(hermite, vec, lo, hi)
                rho_pchip, _ = fit(pchip, vec, lo, hi)
                if wall_posture == observation_posture:
                    assert abs(rho - float(wall['rho_lung_ohm_m'])) < 1e-5
                    assert abs(rmse - float(wall['train_rmse_ohm'])) < 1e-9
                crossed.append(dict(wall=wall_posture, observations=observation_posture,
                                    upper_ohm_m=upper, rho_lung_ohm_m=rho,
                                    rho_lung_pchip_ohm_m=rho_pchip, rmse_ohm=rmse))
    print(json.dumps(dict(fixed_lung_rho_ohm_m=R0, sizes_mm=SIZES,
                          predicted_ohm_at_fixed_lung=fixed_lung,
                          same_lung_comparison=wall_control, swap=crossed), indent=2))


if __name__ == '__main__':
    main()
