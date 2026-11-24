"""DC pair-swap calculation with frozen 60-mm calibration, primary CT and cap17.

Run python -B flat_pairs.py [--check]. Only flat_pairs.csv beside this file is
written; --check recomputes and compares without writing. NumPy/SciPy and the
existing flat/layers.py, fit_layers.py and layer_order_control.py are required.
Their entry points are NOT run. No FEM, MATLAB, raw signals or AI are used.

Eight model IDs match comparison.csv. Six wall scales are copied verbatim from
primary cap17 flat_fits.csv; the two order controls use layer_order_control.csv.
No stage-one refitting occurs. The size-dependent CT thicknesses/composition,
5-mm disks, material laws, q, initial lung reference and lower constraints are
those of the original functions. One static CT per participant serves both
postures. Original 8-s right-back DC observations are unchanged.

Training pairs (100,140), (140,200), (100,200) leave 200,100,140, respectively.
Only the two training observations enter unweighted SSE in ohm^2. The sole
unknown is lung rho in [frozen wall/nonfat scale,17] ohm m. Endpoints and a
linear/logarithmic grid are compared with bounded local minima. A separate
201-point linear grid and finer forward quadrature check numerical resolution.
The heldout observation is first used AFTER fitting, to calculate its error.

The original 32 fits are regressed against comparison.csv and frozen fields.
Each alternative also passes a heldout-perturbation test. Negative errors and
boundary minima are retained. This is a conditional cross-size DC check, not
independent-subject validation, tissue identification or cardiac-function error.
All sizes were recorded separately; source respiratory/60-mm artifact limits
are inherited. Residual=predicted-observed; rho [ohm m], Z [ohm], h [mm].
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'flat'))
import numpy as np
from scipy.optimize import minimize_scalar
import fit_layers as f
from layer_order_control import Control

OUT = HERE / 'flat_pairs.csv'
CAP = 17.
PAIRS = ((100, 140, 200), (140, 200, 100), (100, 200, 140))
MODELS = ('two_layer_effective', 'two_layer_series_q', 'two_layer_parallel_q',
          'three_layer_fat_soft_q', 'fat_soft_full_h', 'soft_fat_gapdrop',
          'three_layer_finite_lung_shared_wall', 'historical_halfspace60_then_two_layer')
CONTROLS = ('fat_soft_full_h', 'soft_fat_gapdrop')


def primary(r):
    return r['geometry_variant'] == f.PRIMARY and float(r['lung_upper_ohm_m']) == CAP


def unique(rows, keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    assert len(result) == len(rows), 'Duplicate source key'
    return result


def fit_pair(sc, wall, training):
    """No heldout value, source table or reference solution is accepted here."""
    assert len(training) == 2 and set(training) <= {100, 140, 200}
    sizes = tuple(sorted(training))
    target = np.array([training[s] for s in sizes], dtype=float)
    assert np.isfinite(target).all() and np.all(target > 0)
    lower = wall
    assert f.RHO_MIN <= lower < CAP
    def objective(lung):
        assert lower <= lung <= CAP
        return float(np.sum((sc.vector(sizes, wall, lung) - target)**2))
    grid = np.unique(np.r_[np.geomspace(lower, CAP, 65), np.linspace(lower, CAP, 65)])
    values = np.array([objective(float(x)) for x in grid])
    candidates = [(float(x), float(y), True) for x, y in zip(grid, values)]
    minima = 0
    for i in range(1, len(grid)-1):
        if values[i] <= values[i-1] and values[i] <= values[i+1]:
            opt = minimize_scalar(objective, bounds=(grid[i-1], grid[i+1]),
                                  method='bounded', options={'xatol': 1e-10, 'maxiter': 250})
            candidates.append((float(opt.x), float(opt.fun), bool(opt.success)))
            minima += 1
    lung, sse, success = min(candidates, key=lambda item: item[1])
    assert success and math.isfinite(sse)
    check_best = min(objective(float(x)) for x in np.linspace(lower, CAP, 201))
    assert sse <= check_best + 1e-8
    state = 'lower' if lung-lower <= max(1e-6, 1e-6*lower) else 'upper' if CAP-lung <= 1.7e-5 else 'interior'
    return lung, sse, dict(lung_solution=state, optimizer_success=success,
                          search_grid_points=len(grid), refined_local_minima=minima,
                          lower_bound_SSE_ohm2=float(values[0]), upper_bound_SSE_ohm2=float(values[-1]),
                          verification_grid_points=201, verification_grid_best_SSE_ohm2=check_best)


def from_observations(sc, wall, observed, train):
    # Only these two measured values cross the optimizer interface.
    return fit_pair(sc, wall, {s: observed[s] for s in train})


def calculate():
    sources = {'geometry': f.GEOMETRY, 'layers': f.LAYERS,
               'baseline': f.BASELINES, 'windows': f.WINDOWS,
               'fit_code': ROOT/'flat/fit_layers.py',
               'control_code': ROOT/'flat/layer_order_control.py',
               'fits': ROOT/'flat/flat_fits.csv', 'fields': ROOT/'flat/flat_fields.csv',
               'controls': ROOT/'flat/layer_order_control.csv', 'comparison': ROOT/'comparison.csv'}
    hashes = {name: f.text_sha(path) for name, path in sources.items()}
    raw_hashes = {name: f.sha(path) for name, path in sources.items()}
    assert hashes['geometry'] == f.GEOMETRY_LF_HASH and hashes['layers'] == f.LAYERS_LF_HASH
    obs, _ = f.observations(None)
    geo, _ = f.geometries()
    fits = unique([r for r in f.read(sources['fits']) if primary(r) and r['family'] in MODELS],
                  ('family', 'participant', 'posture'))
    fields = unique([r for r in f.read(sources['fields']) if primary(r) and r['family'] in MODELS],
                    ('family', 'participant', 'posture', 'size_mm'))
    controls = unique([r for r in f.read(sources['controls']) if primary(r) and r['control_variant'] in CONTROLS],
                      ('control_variant', 'participant', 'posture'))
    references = unique([r for r in f.read(sources['comparison'])
                         if r['family'] == 'flat' and float(r['lung_upper_ohm_m']) == CAP],
                        ('model', 'participant', 'posture'))
    assert (len(fits), len(fields), len(controls), len(references)) == (24, 96, 8, 32)
    assert {k[0] for k in references} == set(MODELS)
    rows = []
    for model in MODELS:
        for u, pose in ((u, p) for u in ('U1', 'U2') for p in ('seated', 'lying')):
            key = model, u, pose
            old = controls[key] if model in CONTROLS else fits[key]
            for name in ('geometry', 'layers', 'baseline', 'windows', 'fit_code'):
                assert old[name+'_text_lf_sha256'] == hashes[name], 'Frozen source content changed'
            if model in CONTROLS:
                assert old['control_code_text_lf_sha256'] == hashes['control_code']
                assert old['stage1_reachable'] == 'True'
                sc = Control(u, model, geo)
                wall_text = old['rho_soft_ohm_m']
                old_predictions = {s: float(old[f'Z{s}_predicted_ohm']) for s in f.SIZES}
            else:
                sc = f.Scenario(u, f.PRIMARY, model, geo)
                wall_text = old['wall_parameter_ohm_m']
                old_predictions = {s: float(fields[key+(str(s),)]['predicted_Z_ohm']) for s in f.SIZES}
            wall = float(wall_text)
            assert wall == float(old['lung_lower_ohm_m'])
            assert abs(float(old['rho_lung_reference_stage1_ohm_m'])-f.R0) < 1e-12
            assert old['stage1_status'] in ('unique_root', 'closed_form')
            measured = {s: float(obs[u, pose, s]['ch1_median_Z_ohm']) for s in f.SIZES}
            for s in f.SIZES:
                recorded = float(old[f'Z{s}_measured_ohm']) if model in CONTROLS else float(fields[key+(str(s),)]['measured_Z_ohm'])
                assert abs(recorded-measured[s]) < 1e-7
            cal_z = wall*f.PlanarModel(60).homogeneous_factor_m_inv if old['stage1_method'].startswith('homogeneous') else sc.z(60, wall, f.R0)
            cal_delta = cal_z-float(old['stage1_predicted_Z60_ohm'])
            assert abs(cal_delta) < 1e-8
            ref = references[key]
            assert ref['ct_geometry'] == f.PRIMARY and abs(float(ref['lung_lower_ohm_m'])-wall) < 1e-10
            assert abs(float(ref['predicted200_ohm'])-old_predictions[200]) < 1e-8
            for s in (100, 140):
                assert abs(float(ref[f'error{s}_ohm'])-(old_predictions[s]-measured[s])) < 1e-8
            # Forward reproduction at the frozen old rho is separate from re-optimization.
            frozen_forward_delta = max(abs(sc.z(s, wall, float(old['rho_lung_ohm_m']))-old_predictions[s]) for s in f.SIZES)
            assert frozen_forward_delta < 1e-8
            for a, b, held in PAIRS:
                lung, sse, diagnostics = from_observations(sc, wall, measured, (a, b))
                poisoned = dict(measured)
                poisoned[held] = float('nan')
                again = from_observations(sc, wall, poisoned, (a, b))
                assert (lung, sse, diagnostics) == again, 'Heldout value leaked into the fit'
                predicted = {s: sc.z(s, wall, lung) for s in f.SIZES}
                fine_delta = max(abs(predicted[s]-sc.z(s, wall, lung, accurate=True)) for s in f.SIZES)
                assert fine_delta < 1e-7
                assert abs(sse-sum((predicted[s]-measured[s])**2 for s in (a, b))) < 1e-10
                error = predicted[held]-measured[held]
                row = dict(family='flat', model=model, participant=u, posture=pose,
                           train_a_mm=a, train_b_mm=b, heldout_mm=held,
                           lung_upper_ohm_m=CAP, lung_lower_ohm_m=wall_text,
                           rho_lung_ohm_m=lung, lung_solution=diagnostics.pop('lung_solution'),
                           train_rmse_ohm=math.sqrt(sse/2), observed_heldout_ohm=measured[held],
                           predicted_heldout_ohm=predicted[held], error_heldout_ohm=error,
                           error_heldout_percent=100*error/measured[held],
                           **{f'predicted_{s}_ohm': predicted[s] for s in (100, 140, 200)},
                           **{f'observed_{s}_ohm': measured[s] for s in (100, 140, 200)},
                           train_SSE_ohm2=sse, objective='unweighted_sum_squared_ohm_residuals',
                           residual_sign='predicted_minus_observed', ct_geometry=f.PRIMARY,
                           pair='back_arm', channel='BEI1', window='original8_inspiration_candidate',
                           wall_parameter_ohm_m=wall_text,
                           rho_soft_ohm_m=wall_text if sc.qwall else '',
                           rho_fat_ohm_m=old['rho_fat_ohm_m'] if sc.qwall else '',
                           q_fat_to_soft=f.Q if sc.qwall else '',
                           rho_lung_reference_stage1_ohm_m=f.R0,
                           stage1_method=old['stage1_method'], stage1_status=old['stage1_status'],
                           stage1_source='flat/layer_order_control.csv' if model in CONTROLS else 'flat/flat_fits.csv',
                           stage1_copied_without_refitting=True,
                           stage1_prediction_difference_ohm=cal_delta,
                           observed_60_ohm=measured[60], predicted_60_after_stage2_ohm=predicted[60],
                           heldout_used_for_fitting=False, heldout_nan_invariance_passed=True,
                           frozen_forward_max_difference_ohm=frozen_forward_delta,
                           fine_quadrature_max_difference_ohm=fine_delta,
                           original_pair_regression_passed='', original_pair_rho_difference_ohm_m='',
                           original_pair_max_prediction_difference_ohm='', original_pair_rmse_difference_ohm='',
                           **diagnostics)
                if (a, b, held) == PAIRS[0]:
                    rho_delta = lung-float(ref['rho_lung_ohm_m'])
                    pred_delta = max(abs(predicted[s]-old_predictions[s]) for s in f.SIZES)
                    rmse_delta = row['train_rmse_ohm']-float(ref['train_rmse_100_140_ohm'])
                    assert abs(rho_delta) < 2e-6 and pred_delta < 1e-6 and abs(rmse_delta) < 1e-7
                    assert row['lung_solution'] == ref['lung_solution']
                    row.update(original_pair_regression_passed=True,
                               original_pair_rho_difference_ohm_m=rho_delta,
                               original_pair_max_prediction_difference_ohm=pred_delta,
                               original_pair_rmse_difference_ohm=rmse_delta)
                row.update(source_text_lf_sha256=json.dumps(hashes, sort_keys=True, separators=(',', ':')),
                           calculation_text_lf_sha256=f.text_sha(Path(__file__)),
                           numpy_version=np.__version__, scipy_version=f.scipy.__version__)
                rows.append(row)
        print(f'{model}: 12 rows complete', flush=True)
    assert len(rows) == 96 and len(unique(rows, ('model', 'participant', 'posture', 'train_a_mm', 'train_b_mm'))) == 96
    assert sum(r['original_pair_regression_passed'] is True for r in rows) == 32
    assert all(f.sha(path) == raw_hashes[name] for name, path in sources.items()), 'An input changed during calculation'
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='Recompute and compare, without writing')
    args = parser.parse_args()
    rows = calculate()
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows({k: format(v, '.17g') if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    if args.check:
        assert OUT.read_text(encoding='utf-8') == stream.getvalue(), 'CSV differs from recomputation'
    else:
        OUT.write_text(stream.getvalue(), encoding='utf-8', newline='\n')
    print('PASS: 96 fits; 32 original-pair regressions; 96 heldout-invariance checks.')
    for a, b, held in PAIRS:
        selected = [r for r in rows if (r['train_a_mm'], r['train_b_mm']) == (a, b)]
        counts = {state: sum(r['lung_solution'] == state for r in selected) for state in ('lower', 'interior', 'upper')}
        print(json.dumps(dict(train=[a, b], heldout=held, rows=len(selected), solutions=counts), ensure_ascii=False))
    print('CSV SHA256', f.sha(OUT))


if __name__ == '__main__':
    main()
