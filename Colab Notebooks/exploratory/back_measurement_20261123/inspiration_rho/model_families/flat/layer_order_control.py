"""Mathematical layer-order/gap control; writes only layer_order_control.csv.

Run: python -B layer_order_control.py [--check]
Dependencies: frozen fit_layers.py/layers.py, their three input tables, and
flat_fits.csv/flat_fields.csv for reproduction checks and fixed-property controls.
No FEM, MATLAB, raw signals, new respiratory selection or physiological bone rho.

Twelve rows: (participant, posture, control_variant), primary ap_w10_volume,
cap17. All variants keep q=fat/nonfat=8.337213039021787. Independently calibrate
one nonfat scale on original8 back_arm BEI1 Z60 at r0; freeze it, then fit lung
on raw-ohm SSE at 100+140, with nonfat<=lung<=17. Predict 200 only afterwards.
An unreachable Z60 is NOT a fit: retain nearest scale/residual, skip stage two.

fat_soft_gapdrop: frozen reference, thickness=(h_fat,h_soft).
fat_soft_full_h: same tissue law/order and h_fat, h_soft -> h_soft+h_bone;
  bone gap is filled with the nonfat material as a mathematical operation only.
soft_fat_gapdrop: thickness=(h_soft,h_fat), rho=(scale,q*scale,lung);
  each actual tissue keeps its original equivalent thickness, with the same gap.

The recalibrated values change with geometry. To isolate direct geometry effects,
fixed_original_rhos_* additionally hold BOTH frozen reference properties fixed:
the original nonfat scale and fitted lung rho. They are diagnostic forward values,
not alternative fits. Residuals/deltas are calculated minus measured/reference.
All Z and residuals: ohm; rho: ohm m; thickness: mm; SSE: ohm^2.
JSON maps use size_mm as keys. CT and window rows remain in their source tables.
The 60-mm alternating artifact and respiratory ambiguity remain source limitations.
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np
import fit_layers as f

HERE = Path(__file__).resolve().parent
OUT = HERE / 'layer_order_control.csv'
VARIANTS = ('fat_soft_gapdrop', 'fat_soft_full_h', 'soft_fat_gapdrop')
CAP = 17.


class Control(f.Scenario):
    def __init__(self, participant, variant, geometry):
        super().__init__(participant, f.PRIMARY, 'three_layer_fat_soft_q', geometry)
        self.control_variant = variant

    def thickness(self, size):
        g = self.g[size]
        fat, soft, bone, full = (float(g[k]) for k in
                                ('h_fat_mm', 'h_soft_mm', 'h_bone_mm', 'h_mm'))
        assert abs(fat + soft + bone - full) < 1e-8
        assert float(g['h_heart_mm']) == float(g['h_missing_mm']) == 0
        if self.control_variant == 'fat_soft_full_h':
            return fat, soft + bone
        if self.control_variant == 'soft_fat_gapdrop':
            return soft, fat
        return fat, soft

    def rhos(self, size, scale, lung):
        if self.control_variant == 'soft_fat_gapdrop':
            return scale, f.Q * scale, lung
        return f.Q * scale, scale, lung


def calculate():
    f.guard_self_check()
    assert f.text_sha(f.GEOMETRY) == f.GEOMETRY_LF_HASH
    assert f.text_sha(f.LAYERS) == f.LAYERS_LF_HASH
    sources = {'geometry': f.GEOMETRY, 'layers': f.LAYERS,
               'baseline': f.BASELINES, 'windows': f.WINDOWS,
               'fit_code': HERE / 'fit_layers.py',
               'frozen_fits': HERE / 'flat_fits.csv',
               'frozen_fields': HERE / 'flat_fields.csv'}
    frozen_raw = {k: f.sha(p) for k, p in sources.items()}
    provenance = {k + '_text_lf_sha256': f.text_sha(p) for k, p in sources.items()}
    provenance['control_code_text_lf_sha256'] = f.text_sha(Path(__file__))
    obs, _ = f.observations(None)
    geometry, _ = f.geometries()

    def reference(row):
        return (row['geometry_variant'] == f.PRIMARY
                and row['family'] == 'three_layer_fat_soft_q'
                and float(row['lung_upper_ohm_m']) == CAP)

    fits = {(r['participant'], r['posture']): r
            for r in f.read(sources['frozen_fits']) if reference(r)}
    fields = {(r['participant'], r['posture'], int(r['size_mm'])): r
              for r in f.read(sources['frozen_fields']) if reference(r)}
    assert len(fits) == 4 and len(fields) == 16
    rows = []
    for u in ('U1', 'U2'):
        for pose in ('seated', 'lying'):
            old = fits[u, pose]
            old_scale, old_lung = (float(old[k]) for k in
                                   ('rho_soft_ohm_m', 'rho_lung_ohm_m'))
            measured = {s: float(obs[u, pose, s]['ch1_median_Z_ohm']) for s in f.SIZES}
            assert all(abs(measured[s] - float(fields[u, pose, s]['measured_Z_ohm']))
                       < 1e-7 for s in f.SIZES)
            for variant in VARIANTS:
                sc = Control(u, variant, geometry)
                scale, cal = f.calibrate(sc, measured[60])
                reachable = cal['stage1_root_count'] > 0 and abs(cal['stage1_residual_Z60_ohm']) < 1e-7
                row = dict(participant=u, posture=pose, control_variant=variant,
                           geometry_variant=f.PRIMARY, pair='back_arm', channel='BEI1',
                           window='inspiration_candidate', frequency_hz=100000,
                           status='stage1_unreachable_no_lung_fit',
                           interpretation='mathematical_control_not_physiological_assignment',
                           q_fat_to_soft=f.Q, rho_lung_reference_stage1_ohm_m=f.R0,
                           lung_upper_ohm_m=CAP, patient_lung_absolute_max_ohm_m=f.LUNG_MAX,
                           target_sizes_mm='100;140', heldout_size_mm=200,
                           size200_used_for_selection=False, posture_specific_CT=False,
                           residual_sign='predicted_minus_measured',
                           layer_order='residual_nonfat_soft;fat;lung' if variant == VARIANTS[2]
                           else 'fat;residual_nonfat_soft;lung',
                           gap_handling='bone_gap_filled_with_nonfat_only_as_math_control'
                           if variant == VARIANTS[1] else 'bone_gap_dropped',
                           used_thickness_mm_by_size=f.jpack({s: sc.thickness(s) for s in f.SIZES}),
                           source_windows_s_by_size=f.jpack({s: [float(obs[u, pose, s][k])
                           for k in ('start_s', 'stop_s')] for s in f.SIZES}),
                           source_window_evidence_by_size=f.jpack({s: obs[u, pose, s]['window_evidence']
                                                                 for s in f.SIZES}),
                           stage1_reachable=reachable, stage1_nearest_scale_ohm_m=scale,
                           rho_soft_ohm_m=scale if reachable else '',
                           rho_fat_ohm_m=f.Q*scale if reachable else '',
                           original_rho_soft_ohm_m=old_scale, original_rho_lung_ohm_m=old_lung,
                           **cal, **provenance)
                if reachable and scale <= CAP:
                    objective = lambda r: float(sum((sc.z(s, scale, r) - measured[s])**2 for s in (100, 140)))
                    lung, sse, _, _, ok = f.scalar_minimum(objective, scale, CAP)
                    boundary = 'lower' if abs(lung-scale) < 1e-6 else 'upper' if abs(lung-CAP) < 1e-6 else 'interior'
                    row.update(status='conditional_' + boundary + '_minimum' if ok else 'optimizer_warning',
                               lung_lower_ohm_m=scale, rho_lung_ohm_m=lung,
                               lung_solution=boundary, train_SSE_ohm2=sse,
                               train_RMSE_ohm=float(np.sqrt(sse/2)),
                               lower_bound_SSE_ohm2=objective(scale), upper_bound_SSE_ohm2=objective(CAP))
                    # Independent sampling of the permitted interval checks the scalar search.
                    assert sse <= min(objective(r) for r in np.linspace(scale, CAP, 201)) + 1e-7
                    difference = []
                    for s in f.SIZES:
                        z = sc.z(s, scale, lung)
                        row[f'Z{s}_predicted_ohm'] = z
                        row[f'Z{s}_residual_ohm'] = z - measured[s]
                        difference.append(abs(z-sc.z(s, scale, lung, accurate=True)))
                        if variant == VARIANTS[0]:
                            assert abs(z-float(fields[u, pose, s]['predicted_Z_ohm'])) < 1e-7
                    row['holdout200_residual_percent'] = 100*row['Z200_residual_ohm']/measured[200]
                    row['max_fine_quadrature_difference_ohm'] = max(difference)
                    assert max(difference) < 1e-6
                    if variant == VARIANTS[0]:
                        assert abs(scale-old_scale) < 1e-8 and abs(lung-old_lung) < 1e-6
                        assert abs(sse-float(old['train_SSE_ohm2'])) < 1e-7
                elif reachable:
                    row['status'] = 'infeasible_nonfat_scale_above_lung_cap_no_lung_fit'
                # These forward controls keep the original properties fixed;
                # their 200-mm values never enter either parameter selection.
                for s in f.SIZES:
                    z = sc.z(s, old_scale, old_lung)
                    row[f'Z{s}_measured_ohm'] = measured[s]
                    row[f'fixed_original_rhos_Z{s}_ohm'] = z
                    row[f'fixed_original_rhos_delta_Z{s}_vs_gapdrop_ohm'] = z - float(fields[u, pose, s]['predicted_Z_ohm'])
                rows.append(row)
    assert len(rows) == len({(r['participant'], r['posture'], r['control_variant']) for r in rows}) == 12
    assert all(f.sha(sources[k]) == h for k, h in frozen_raw.items()), 'Frozen inputs changed during the run'
    assert f.PATIENT_LUNG_QC['maximum'] <= f.LUNG_MAX
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='recompute and compare without writing')
    args = ap.parse_args()
    rows = calculate()
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator='\n')
    writer.writeheader()
    writer.writerows({k: format(float(v), '.14g') if isinstance(v, (float, np.floating)) else v
                     for k, v in r.items()} for r in rows)
    text = stream.getvalue()
    if args.check:
        assert OUT.read_text(encoding='utf-8') == text, 'Control CSV differs from recomputation'
    else:
        OUT.write_text(text, encoding='utf-8', newline='\n')
    for r in rows:
        print(f.jpack({k: r.get(k) for k in ('participant', 'posture', 'control_variant', 'status',
                      'stage1_residual_Z60_ohm', 'rho_lung_ohm_m', 'train_SSE_ohm2', 'holdout200_residual_percent')}))
    print(f.jpack(dict(rows=len(rows), csv_sha256=f.sha(OUT), patient_lung_QC=f.PATIENT_LUNG_QC)))


if __name__ == '__main__':
    main()
