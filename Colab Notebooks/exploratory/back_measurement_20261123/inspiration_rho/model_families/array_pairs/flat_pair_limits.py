"""Auxiliary DC pair checks at upper lung limits 12 and 30 ohm m.

Run python -B flat_pair_limits.py [--check]. Only flat_pair_limits.csv is
written. The frozen flat_pairs.py AND flat_pairs.csv remain byte-identical.
Six model IDs are selected from the previous cap12/cap30 comparison; the two
cap17-only layer-order controls are excluded. 6 models x 4 conditions x
3 training pairs x 2 limits = 144 rows, with 48 original-pair regressions.

Uses the existing fit_layers.Scenario, layers.py and scalar_minimum. The wall
scale is copied from frozen cap17 flat_pairs.csv and checked against the old
cap12/cap30 flat_fits.csv. CT, all size-specific thicknesses/material laws,
5-mm disks, q and 60-mm calibration are unchanged. One static CT per person
is shared by both postures. No FEM, MATLAB, raw-signal reads, AI or refitting
of the wall. Original 8-s right-back DC observations and their limitations
(separate size recordings, 60-mm artifact, respiratory ambiguity) are retained.

Lung rho alone minimizes unweighted SSE [ohm^2] for the selected two sizes,
within [frozen wall/nonfat scale, cap]. No lung evaluation exceeds 30 ohm m.
The remaining measurement is excluded from the optimizer and used afterwards
for the error. A 65-point logarithmic search, bounded refinement, both endpoints,
a separate 201-point linear check and finer forward quadrature are used.
These are conditional sensitivity scenarios, not validated tissue estimates.
Residual=predicted-observed. Rho [ohm m], impedance/error [ohm], thickness [mm].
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
import numpy as np
import flat_pairs as base

f = base.f
HERE, ROOT = base.HERE, base.ROOT
OUT = HERE / 'flat_pair_limits.csv'
CAPS = (12., 30.)
MODELS = tuple(m for m in base.MODELS if m not in base.CONTROLS)
PRIMARY_CSV_SHA = 'edb12ef74bea54ef2d86260564d30c5aedca9d91f49b872f571205277bfbbef4'
PRIMARY_CODE_LF_SHA = 'a00e90c5734a8e11a6490d34a32fe3f20ab657cb4aa0605aba861d09d5ab6e6c'


def fit_pair(sc, wall, training, cap):
    """Only two measured values enter this optimizer; no heldout argument."""
    assert len(training) == 2 and set(training) <= {100, 140, 200}
    assert cap in CAPS and f.RHO_MIN <= wall < cap <= 30.
    sizes = tuple(sorted(training))
    target = np.array([training[s] for s in sizes], dtype=float)
    assert np.isfinite(target).all() and np.all(target > 0)
    def loss(lung):
        assert wall <= lung <= cap <= 30.
        return float(np.sum((sc.vector(sizes, wall, lung)-target)**2))
    lung, sse, grid, _, ok = f.scalar_minimum(loss, wall, cap, n=65)
    assert ok and math.isfinite(sse)
    check_best = min(loss(float(x)) for x in np.linspace(wall, cap, 201))
    assert sse <= check_best + 1e-8
    state = ('lower' if lung-wall <= max(1e-6, wall*1e-6) else
             'upper' if cap-lung <= max(1e-6, cap*1e-6) else 'interior')
    return lung, sse, dict(lung_solution=state, optimizer_success=ok,
                          search_grid_points=len(grid), verification_grid_points=201,
                          verification_grid_best_SSE_ohm2=check_best,
                          lower_bound_SSE_ohm2=loss(wall), upper_bound_SSE_ohm2=loss(cap))


def calculate():
    sources = {'primary_code': HERE/'flat_pairs.py', 'primary_csv': base.OUT,
               'geometry': f.GEOMETRY, 'layers': f.LAYERS, 'baseline': f.BASELINES,
               'windows': f.WINDOWS, 'fit_code': ROOT/'flat/fit_layers.py',
               'fits': ROOT/'flat/flat_fits.csv', 'fields': ROOT/'flat/flat_fields.csv',
               'comparison': ROOT/'comparison.csv'}
    raw_hashes = {k: f.sha(p) for k, p in sources.items()}
    hashes = {k: f.text_sha(p) for k, p in sources.items()}
    assert hashes['primary_csv'] == PRIMARY_CSV_SHA
    assert hashes['primary_code'] == PRIMARY_CODE_LF_SHA
    assert hashes['geometry'] == f.GEOMETRY_LF_HASH and hashes['layers'] == f.LAYERS_LF_HASH
    primary = base.unique(f.read(base.OUT), ('model', 'participant', 'posture', 'train_a_mm', 'train_b_mm'))
    assert len(primary) == 96
    obs, _ = f.observations(None)
    geo, _ = f.geometries()
    def selected(r):
        return r['geometry_variant'] == f.PRIMARY and r['family'] in MODELS and float(r['lung_upper_ohm_m']) in CAPS
    keys = ('family', 'participant', 'posture', 'lung_upper_ohm_m')
    # Normalize only the cap spelling, not any stored physical parameter.
    def normalized(rows):
        return [dict(r, lung_upper_ohm_m=str(int(float(r['lung_upper_ohm_m'])))) for r in rows]
    fits = base.unique(normalized([r for r in f.read(sources['fits']) if selected(r)]), keys)
    fields = base.unique(normalized([r for r in f.read(sources['fields']) if selected(r)]), keys+('size_mm',))
    references = base.unique(normalized([r for r in f.read(sources['comparison'])
                             if r['family'] == 'flat' and float(r['lung_upper_ohm_m']) in CAPS]),
                             ('model', 'participant', 'posture', 'lung_upper_ohm_m'))
    assert (len(fits), len(fields), len(references)) == (48, 192, 48)
    assert {k[0] for k in references} == set(MODELS)
    rows = []
    for cap in CAPS:
        for model in MODELS:
            for u, pose in ((u, p) for u in ('U1', 'U2') for p in ('seated', 'lying')):
                key = model, u, pose, str(int(cap))
                old, ref = fits[key], references[key]
                frozen = primary[model, u, pose, '100', '140']
                wall_text = frozen['wall_parameter_ohm_m']
                wall = float(wall_text)
                assert wall_text == old['wall_parameter_ohm_m']
                assert wall == float(old['lung_lower_ohm_m']) == float(ref['lung_lower_ohm_m'])
                assert old['stage1_status'] in ('unique_root', 'closed_form')
                assert abs(float(old['rho_lung_reference_stage1_ohm_m'])-f.R0) < 1e-12
                for name in ('geometry', 'layers', 'baseline', 'windows', 'fit_code'):
                    assert old[name+'_text_lf_sha256'] == hashes[name]
                sc = f.Scenario(u, f.PRIMARY, model, geo)
                measured = {s: float(obs[u, pose, s]['ch1_median_Z_ohm']) for s in f.SIZES}
                old_z = {s: float(fields[key+(str(s),)]['predicted_Z_ohm']) for s in f.SIZES}
                for s in f.SIZES:
                    assert abs(float(fields[key+(str(s),)]['measured_Z_ohm'])-measured[s]) < 1e-7
                forward_delta = max(abs(sc.z(s, wall, float(old['rho_lung_ohm_m']))-old_z[s]) for s in f.SIZES)
                assert forward_delta < 1e-8
                assert abs(old_z[200]-float(ref['predicted200_ohm'])) < 1e-8
                for a, b, held in base.PAIRS:
                    training = {s: measured[s] for s in (a, b)}
                    lung, sse, diagnostic = fit_pair(sc, wall, training, cap)
                    poisoned = dict(measured)
                    poisoned[held] = float('nan')
                    assert (lung, sse, diagnostic) == fit_pair(sc, wall, {s: poisoned[s] for s in (a, b)}, cap)
                    predicted = {s: sc.z(s, wall, lung) for s in f.SIZES}
                    fine = max(abs(predicted[s]-sc.z(s, wall, lung, accurate=True)) for s in f.SIZES)
                    assert fine < 1e-7
                    assert abs(sse-sum((predicted[s]-measured[s])**2 for s in (a, b))) < 1e-10
                    cap17 = primary[model, u, pose, str(a), str(b)]
                    sse17 = float(cap17['train_SSE_ohm2'])
                    assert sse >= sse17-1e-7 if cap == 12 else sse <= sse17+1e-7
                    error = predicted[held]-measured[held]
                    row = dict(family='flat', model=model, participant=u, posture=pose,
                               train_a_mm=a, train_b_mm=b, heldout_mm=held,
                               lung_upper_ohm_m=cap, lung_lower_ohm_m=wall_text,
                               rho_lung_ohm_m=lung, lung_solution=diagnostic.pop('lung_solution'),
                               train_rmse_ohm=math.sqrt(sse/2), observed_heldout_ohm=measured[held],
                               predicted_heldout_ohm=predicted[held], error_heldout_ohm=error,
                               error_heldout_percent=100*error/measured[held],
                               **{f'predicted_{s}_ohm': predicted[s] for s in (100, 140, 200)},
                               **{f'observed_{s}_ohm': measured[s] for s in (100, 140, 200)},
                               train_SSE_ohm2=sse, objective='unweighted_sum_squared_ohm_residuals',
                               residual_sign='predicted_minus_observed', ct_geometry=f.PRIMARY,
                               pair='back_arm', channel='BEI1', window='original8_inspiration_candidate',
                               wall_parameter_ohm_m=wall_text, rho_soft_ohm_m=wall_text if sc.qwall else '',
                               rho_fat_ohm_m=old['rho_fat_ohm_m'] if sc.qwall else '',
                               q_fat_to_soft=f.Q if sc.qwall else '', rho_lung_reference_stage1_ohm_m=f.R0,
                               stage1_method=old['stage1_method'], stage1_status=old['stage1_status'],
                               stage1_source='flat_pairs.csv:cap17', stage1_copied_without_refitting=True,
                               observed_60_ohm=measured[60], predicted_60_after_stage2_ohm=predicted[60],
                               heldout_used_for_fitting=False, heldout_nan_invariance_passed=True,
                               frozen_forward_max_difference_ohm=forward_delta,
                               fine_quadrature_max_difference_ohm=fine,
                               cap17_rho_lung_ohm_m=cap17['rho_lung_ohm_m'],
                               cap17_lung_solution=cap17['lung_solution'],
                               cap17_train_rmse_ohm=cap17['train_rmse_ohm'],
                               cap17_error_heldout_ohm=cap17['error_heldout_ohm'],
                               abs_error_change_vs_cap17_ohm=abs(error)-abs(float(cap17['error_heldout_ohm'])),
                               original_pair_regression_passed='', original_pair_rho_difference_ohm_m='',
                               original_pair_max_prediction_difference_ohm='', original_pair_rmse_difference_ohm='',
                               **diagnostic)
                    if (a, b, held) == base.PAIRS[0]:
                        dr = lung-float(ref['rho_lung_ohm_m'])
                        dz = max(abs(predicted[s]-old_z[s]) for s in f.SIZES)
                        de = row['train_rmse_ohm']-float(ref['train_rmse_100_140_ohm'])
                        assert abs(dr) < 2e-6 and dz < 1e-6 and abs(de) < 1e-7
                        assert row['lung_solution'] == ref['lung_solution']
                        row.update(original_pair_regression_passed=True, original_pair_rho_difference_ohm_m=dr,
                                   original_pair_max_prediction_difference_ohm=dz, original_pair_rmse_difference_ohm=de)
                    row.update(source_text_lf_sha256=json.dumps(hashes, sort_keys=True, separators=(',', ':')),
                               calculation_text_lf_sha256=f.text_sha(Path(__file__)),
                               numpy_version=np.__version__, scipy_version=f.scipy.__version__)
                    rows.append(row)
            print(f'cap{cap:g} {model}: 12 rows complete', flush=True)
    assert len(rows) == len(base.unique(rows, ('model', 'participant', 'posture', 'train_a_mm', 'train_b_mm', 'lung_upper_ohm_m'))) == 144
    assert sum(r['original_pair_regression_passed'] is True for r in rows) == 48
    assert all(f.sha(path) == raw_hashes[name] for name, path in sources.items()), 'Frozen source changed during calculation'
    assert f.PATIENT_LUNG_QC['maximum'] <= 30.
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='Recompute and compare without writing')
    args = parser.parse_args()
    rows = calculate()
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows({k: format(v, '.17g') if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    if args.check:
        assert OUT.read_text(encoding='utf-8') == stream.getvalue(), 'Auxiliary CSV differs from recomputation'
    else:
        OUT.write_text(stream.getvalue(), encoding='utf-8', newline='\n')
    print('PASS: 144 fits, 48 original regressions, 144 heldout invariance checks; frozen primary code/CSV unchanged.')
    for r in rows:
        if r['model'] == 'two_layer_effective' and r['participant'] == 'U2' and r['lung_upper_ohm_m'] == 30:
            print(json.dumps({k: r[k] for k in ('posture', 'train_a_mm', 'train_b_mm', 'heldout_mm',
                  'rho_lung_ohm_m', 'lung_solution', 'train_rmse_ohm', 'error_heldout_ohm', 'error_heldout_percent',
                  'cap17_rho_lung_ohm_m', 'cap17_train_rmse_ohm', 'cap17_error_heldout_ohm')}))
    print('CSV SHA256', f.sha(OUT))


if __name__ == '__main__':
    main()
