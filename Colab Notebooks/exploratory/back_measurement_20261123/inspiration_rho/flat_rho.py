"""November inspiratory posterior inverse calculations; no MATLAB or old-file edits.

Run: python -B flat_rho.py --archive <original Scorp_19_11_26.zip>
Writes ONLY flat_fits.csv, flat_fields.csv, flat_joint_pulse.csv beside this file.
No signals, waves, names or new breathing annotations are saved.
Dependencies: NumPy, SciPy, pandas (via existing project modules).

Primary physics is imported from scorpion_v2/lateral_pilot.py: DiskModel.
Four 5-mm finite disks, uniform source current, area-averaged voltage (NOT CEM),
A-M-N-B centres (-L/2,-L/4,L/4,L/2). The posterior arc span L is unrolled onto
a plane without changing centre distances. CT median skin-to-lung depth for
EACH size fixes h; its quartiles are retained, not confidence intervals.
Reduction of the heterogeneous CT path to this flat h has not been validated.
The same single CT geometry is used for both postures. No cardiac compartment,
ribs, explicit fat layer, motion, displacement current or contact impedance.

Baseline: raw BEI1 median in the EXISTING eight-second inspiration_candidate
window, verified against pulse_levels_20261119.csv. All 60-mm baselines remain,
with alternating-interference status; pulse failure does not delete their Z.
The windows are candidate deep-inspiration holds, not instrument-marked events.
Unweighted residuals in ohms; no fitted gains, offsets or sign reversals.
Numerical search bounds .1..100 ohm m are inherited from layer_inverse.py;
they are NOT physiological priors. Multistart solutions and boundary failures
are retained; a boundary solution is never labelled a measured tissue rho.

Unique field key: participant,posture,model,size_mm. Models:
  joint_all: both rhos from all four sizes;
  joint_loo60/100/140/200: both rhos from the other three sizes; loo200 is
      exactly calibration 60/100/140 -> independent-size check 200;
  halfspace60: rho_eff=Z60/(DiskModel.base/pi); both base rhos equal rho_eff.
      Its baseline has ONE parameter. J_wall/J_lung are partial derivatives
      after a hypothetical CT-depth partition of that homogeneous base;
      J_common=J_wall+J_lung=Z. They are not separately estimated tissues.
  layer60_fixedlung: fit wall rho to Z60, lung fixed at the agreed Gabriel
      100-kHz value from primary tissue_fields.csv (9.315252924705511 ohm m);
  sequential60_then100140: freeze wall rho from halfspace60, fit lung rho to
      Z100/140, test Z200 AND back-check Z60 with the resulting two-layer model.
The same upper rho with labels 'all soft'/'all fat' is one numerical model;
no duplicate independently identified tissue result is manufactured.

Dynamic calculation ONLY for joint_* bases. Filter and strict common-cycle QC
are imported from pulse_20261119: ECG morphology + BOTH BEI morphology/amplitude
gates, zero-phase Butterworth .7--12 Hz, >=5 common cycles in the fixed window.
Primary clock is ECG2 for ALL sizes; secondary selected_ecg_strict reproduces
the old selection and retains a warning when different leads set RR origins.
No timing-only waves or independently measured peak-to-peak values are inverted.
Signed contrast: median over strict common cycles of mean[.15,.35) RR minus
mean[.65,.85) RR, with the SAME fixed 200 phase samples at every size.
The back and arm contrast and pointwise-median-wave PTP use those identical
strict common cycles and the same phase grid; all four are absent for n<5.
At least two eligible TRAINING sizes are required. Solve J_log*u=delta Z by
unweighted least squares; delta rho_i=rho_i*u_i, in ohm m. Preserve signs,
residuals, rank, condition and any eligible held-size prediction. Never compute
60-mm delta rho from its failed pulse QC. No single-layer dynamic inversion.
Sequential sizes share a phase law and state ONLY BY HYPOTHESIS, not by timing.
Technical ECG/pulse QC is not validation of tissue origin or this inverse model.

Numerics: 512 image terms, 4 radial x16 angular disk quadrature. Every final
field is checked at 1024 terms and independently at 6x24 disk quadrature; Euler
homogeneity and analytic log-J versus central finite differences are checked.
Convergence errors and all non-successful outcomes are exported, not hidden.
SHA256 connects outputs to source code, measurements, CT depths and annotations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SMALL = STUDY/'small_arrays'
SCORPION = STUDY.parents[1]/'scorpion_v2'
sys.path[:0] = [str(STUDY), str(SMALL), str(SCORPION)]

import numpy as np
import scipy
from scipy import signal
from scipy.optimize import least_squares
from lateral_pilot import DiskModel
from layer_inverse import SUBJECT  # Existing private-source-to-U1/U2 mapping.
from analyze_recordings_20261119 import ARCHIVE_SHA256, iter_exports
from summarize_pulse_20261119 import review_windows
from pulse_20261119 import analyze_pulse, _raw_quality, _filter_segments

SIZES = (60, 100, 140, 200)
BOUNDS = (.1, 100.)
PHASE = np.arange(200)/200
POS = (PHASE >= .15) & (PHASE < .35)
NEG = (PHASE >= .65) & (PHASE < .85)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=names, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: '' if v is None or isinstance(v, (float, np.floating)) and not np.isfinite(v)
                             else format(float(v), '.12g') if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def pack(values):
    return ';'.join(str(v) for v in values)


@lru_cache(None)
def model(size, h, terms=512, radial=4, angular=16):
    return DiskModel([size], h, diameter_mm=5, terms=terms, radial=radial, angular=angular)


def evaluate(models, rho):
    pairs = [m.evaluate(rho) for m in models]
    return np.concatenate([z for z, _ in pairs]), np.vstack([j for _, j in pairs])


def matrix_qc(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = np.linalg.matrix_rank(matrix)
    condition = float(singular[0]/singular[-1]) if rank == matrix.shape[1] else np.inf
    return int(rank), condition, float(singular[-1])


def fit(models, measured, free, fixed):
    """Return best objective plus ALL starts; no selection by pulse outcome."""
    free = np.asarray(free, int)
    def expand(theta):
        rho = np.asarray(fixed, float).copy()
        rho[free] = np.exp(theta)
        return rho
    def residual(theta):
        return evaluate(models, expand(theta))[0]-measured
    def jac(theta):
        return evaluate(models, expand(theta))[1][:, free]
    starts = [(2., 9.315252924705511), (9., 2.), (2., 60.), (30., 1.)]
    runs = [least_squares(residual, np.log(np.array(start)[free]), jac=jac,
                          bounds=np.log(BOUNDS), ftol=1e-12, xtol=1e-12, gtol=1e-11,
                          max_nfev=1000) for start in starts]
    best = min(runs, key=lambda r: r.cost)
    rho = expand(best.x)
    z, j = evaluate(models, rho)
    rank, condition, smallest = matrix_qc(j)
    free_rank, free_condition, _ = matrix_qc(j[:, free])
    bound = bool(np.any(np.minimum(best.x-np.log(BOUNDS[0]), np.log(BOUNDS[1])-best.x) < 1e-5))
    disagreement = max(r.cost for r in runs)-min(r.cost for r in runs) > 1e-6*(1+best.cost)
    status = ('conditional_optimizer_warning' if not best.success else
              'conditional_multistart_disagreement' if disagreement else
              'conditional_at_numerical_bound' if bound else
              'conditional_ill_conditioned' if len(free)==2 and condition>1000 else
              'conditional_model_scenario')
    details = dict(baseline_status=status, at_numerical_bound=bound,
        optimizer_success=bool(best.success), optimizer_success_count=sum(r.success for r in runs),
        optimizer_cost_min=min(r.cost for r in runs), optimizer_cost_max=max(r.cost for r in runs),
        optimizer_start_costs=pack(r.cost for r in runs),
        optimizer_start_solutions=pack(','.join(f'{v:.12g}' for v in expand(r.x)) for r in runs),
        optimizer_multistart_disagreement=disagreement,
        baseline_training_RMSE_ohm=float(np.sqrt(np.mean((z-measured)**2))),
        baseline_training_max_abs_residual_ohm=float(np.max(np.abs(z-measured))),
        baseline_training_rank_both_layers=rank, baseline_training_condition_both_layers=condition,
        baseline_training_smallest_singular_ohm=smallest,
        baseline_training_rank_free=free_rank, baseline_training_condition_free=free_condition,
        n_fitted_parameters=len(free))
    return rho, details


def pulse_observation(data, bounds, selected_clock):
    t = np.arange(len(data))/1000
    if selected_clock:
        report = analyze_pulse(t, data[:, 1], data[:, 3], data[:, 4], ecg2=data[:, 2],
                               interval_s=bounds, return_cycles=True)
        channel = int(report['ecg']['selected_channel'])
    else:
        report = analyze_pulse(t, data[:, 2], data[:, 3], data[:, 4],
                               interval_s=bounds, return_cycles=True)
        channel = 2
    pairs = np.asarray([(r['start_index'], r['end_index']) for r in report['cycles']
                        if r['paired_accepted']], int).reshape(-1, 2)
    n = len(pairs)
    contrast = q1 = q3 = back_ptp = arm_ptp = arm_contrast = None
    if n >= 5:
        fs = report['timebase']['fs_hz']
        valid, _ = _raw_quality(data[:, 3], fs)
        y, valid = _filter_segments(data[:, 3], valid, fs,
            signal.butter(4, [.7, 12], fs=fs, btype='bandpass', output='sos'), 5, 5)
        assert all(valid[a:b+1].all() for a, b in pairs)
        waves = np.array([np.interp(a+(b-a)*PHASE, np.arange(a, b+1), y[a:b+1]) for a, b in pairs])
        values = 1000*(waves[:, POS].mean(axis=1)-waves[:, NEG].mean(axis=1))
        q1, contrast, q3 = map(float, np.quantile(values, [.25, .5, .75]))
        back_ptp = float(1000*np.ptp(np.median(waves, axis=0)))
        arm_valid, _ = _raw_quality(data[:, 4], fs)
        arm_y, arm_valid = _filter_segments(data[:, 4], arm_valid, fs,
            signal.butter(4, [.7, 12], fs=fs, btype='bandpass', output='sos'), 5, 5)
        assert all(arm_valid[a:b+1].all() for a, b in pairs)
        arm_waves = np.array([np.interp(a+(b-a)*PHASE, np.arange(a, b+1), arm_y[a:b+1]) for a, b in pairs])
        arm_contrast = float(1000*np.median(arm_waves[:, POS].mean(axis=1)-arm_waves[:, NEG].mean(axis=1)))
        arm_ptp = float(1000*np.ptp(np.median(arm_waves, axis=0)))
    return dict(strict_common_cycles=n, timing_ecg=f'EMG{channel}',
                timing_pass_cycles=report['qc']['n_timing_pass_cycles'],
                pulse_contrast_mohm=contrast, pulse_contrast_q25_mohm=q1, pulse_contrast_q75_mohm=q3,
                pulse_median_wave_ptp_mohm=back_ptp,
                arm_median_wave_ptp_mohm=arm_ptp, arm_contrast_mohm=arm_contrast,
                pulse_and_arm_same_strict_cycles=True, phase_bins=200,
                PTP_definition='max_minus_min_of_pointwise_median_on_same_RR_grid',
                cycle_set_sha256=hashlib.sha256(pairs.astype('<i8').tobytes()).hexdigest(),
                pulse_status='technical_strict_QC_pass_not_tissue_validation' if n>=5 else
                             'insufficient_strict_common_cycles',
                pulse_source_warnings=pack(report['qc']['warnings']))


def inputs(archive):
    old = {(r['participant'], r['posture'], int(r['size_mm'])): r
           for r in read(STUDY/'pulse_levels_20261119.csv')
           if r['pair']=='back_arm' and r['window']=='inspiration_candidate'}
    windows = review_windows()
    observations = {}
    for key, data in iter_exports(archive):
        if key[2]!='back_arm':
            continue
        u, posture, _, size = key
        bounds, evidence = windows[key]
        if bounds is None:
            raise ValueError('Missing fixed inspiration window')
        a, b = [round(v*1000) for v in bounds]
        baseline = float(np.median(data[a:b, 3]))
        prior = old[u, posture, size]
        np.testing.assert_allclose(baseline, float(prior['ch1_median_Z_ohm']), atol=5.1e-7, rtol=0)
        orig = pulse_observation(data, bounds, True)
        if orig['strict_common_cycles']!=int(prior['common_cycles']):
            raise ValueError('Old strict common-cycle count failed reproduction')
        primary = orig if orig['timing_ecg']=='EMG2' else pulse_observation(data, bounds, False)
        observations[u, posture, size] = dict(measured_Z_ohm=baseline, start_s=bounds[0], stop_s=bounds[1],
            window='inspiration_candidate', window_evidence=evidence,
            baseline_60_alternating_interference=size==60,
            selected_ecg_strict=orig, ecg2_strict=primary,
            previous_strict_common_cycles=int(prior['common_cycles']),
            baseline_shift_1s_max_ohm=float(prior['ch1_max_abs_median_shift_1s_ohm']))
        print('source',u,posture,size,'strict ECG2/selected',primary['strict_common_cycles'],orig['strict_common_cycles'],flush=True)
    return observations


def dynamic(u, posture, model_name, fit_info, fields, obs, train, held, clock):
    eligible = [s for s in train if obs[s][clock]['strict_common_cycles']>=5]
    clocks = sorted({obs[s][clock]['timing_ecg'] for s in eligible})
    row = dict(participant=u, posture=posture, model=model_name, timing_basis=clock,
        train_sizes_mm=pack(eligible), baseline_train_sizes_mm=pack(train), held_size_mm=held,
        n_pulse_training_sizes=len(eligible), training_strict_common_cycles=pack(obs[s][clock]['strict_common_cycles'] for s in eligible),
        used_timing_ecg=pack(clocks), interlead_QRS_origin_changes=len(clocks)>1,
        sequential_size_records=True, shared_phase_law_and_state_assumed=True,
        phase_clock_comparable_without_measured_interlead_shift=len(clocks)==1,
        contrast_definition='median_cycles(mean_15_35pctRR_minus_mean_65_85pctRR)',
        baseline_status=fit_info['baseline_status'], baseline_at_numerical_bound=fit_info['at_numerical_bound'],
        rho_wall_ohm_m=fit_info['rho_wall_ohm_m'], rho_lung_ohm_m=fit_info['rho_lung_ohm_m'],
        delta_rho_wall_ohm_m=None, delta_rho_lung_ohm_m=None,
        delta_ln_rho_wall=None, delta_ln_rho_lung=None,
        pulse_fit_RMSE_mohm=None, pulse_condition=None, pulse_rank=None,
        pulse_smallest_singular_ohm=None, max_abs_delta_ln_rho=None,
        held_predicted_contrast_mohm=None, held_measured_contrast_mohm=None, held_error_mohm=None,
        heldout_status='no_held_size' if held is None else 'pending',
        pulse_inverse_status='insufficient_eligible_sizes',
        interpretation='conditional_signed_two_layer_contrast_not_individual_tissue_truth')
    if held is not None:
        row['held_strict_common_cycles'] = obs[held][clock]['strict_common_cycles']
        row['held_measured_contrast_mohm'] = obs[held][clock]['pulse_contrast_mohm']
        row['heldout_status'] = 'eligible' if obs[held][clock]['strict_common_cycles']>=5 else 'held_size_failed_QC'
    if len(eligible)<2:
        return row
    j = np.array([[fields[s]['j_wall_ohm'], fields[s]['j_lung_ohm']] for s in eligible])
    y = np.array([obs[s][clock]['pulse_contrast_mohm']/1000 for s in eligible])
    rank, condition, smallest = matrix_qc(j)
    row.update(pulse_rank=rank, pulse_condition=condition, pulse_smallest_singular_ohm=smallest)
    if rank<2:
        row['pulse_inverse_status']='rank_deficient_no_unique_two_parameter_estimate'
        return row
    delta_log = np.linalg.lstsq(j, y, rcond=None)[0]
    rho = np.array([fit_info['rho_wall_ohm_m'], fit_info['rho_lung_ohm_m']])
    delta = rho*delta_log
    residual = j@delta_log-y
    row.update(delta_rho_wall_ohm_m=delta[0], delta_rho_lung_ohm_m=delta[1],
        delta_ln_rho_wall=delta_log[0], delta_ln_rho_lung=delta_log[1],
        max_abs_delta_ln_rho=float(np.max(np.abs(delta_log))),
        pulse_fit_RMSE_mohm=float(1000*np.sqrt(np.mean(residual**2))),
        pulse_training_residuals_mohm=pack(1000*residual),
        pulse_noise_gain_wall_ohm_m_per_mohm=float(rho[0]*np.linalg.norm(np.linalg.pinv(j)[0])/1000),
        pulse_noise_gain_lung_ohm_m_per_mohm=float(rho[1]*np.linalg.norm(np.linalg.pinv(j)[1])/1000),
        pulse_inverse_status='conditional_boundary_baseline' if fit_info['at_numerical_bound'] else
            'conditional_ill_conditioned' if condition>1000 else
            'conditional_phase_origin_changes' if len(clocks)>1 else 'conditional_shared_phase_state')
    if np.all(rho+delta>0):
        nonlinear = np.array([model(s, fields[s]['h_ct_median_mm']).evaluate(rho+delta)[0][0]
                              - fields[s]['predicted_Z_ohm'] for s in eligible])
        row['finite_step_max_linear_discrepancy_mohm'] = 1000*np.max(np.abs(nonlinear-j@delta_log))
        row['finite_step_check_status'] = 'local_step_not_reconstructed_cardiac_phases'
    else:
        row['finite_step_check_status'] = 'negative_resistivity_after_linear_step'
    if held is not None:
        pred = 1000*np.array([fields[held]['j_wall_ohm'], fields[held]['j_lung_ohm']])@delta_log
        row['held_predicted_contrast_mohm'] = pred
        if row['held_measured_contrast_mohm'] is not None:
            row['held_error_mohm'] = pred-row['held_measured_contrast_mohm']
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', type=Path, required=True)
    args = ap.parse_args()
    sources = dict(disk_code=SCORPION/'lateral_pilot.py', previous_layer_code=SMALL/'layer_inverse.py',
        pulse_code=STUDY/'pulse_20261119.py', loader_code=STUDY/'analyze_recordings_20261119.py',
        summary_code=STUDY/'summarize_pulse_20261119.py', depth=STUDY/'posterior_depth.csv',
        baseline=STUDY/'pulse_levels_20261119.csv', windows=STUDY/'inspiration_windows_20261119.csv',
        fields=SMALL/'tissue_fields.csv')
    hashes = {k+'_sha256':sha(p) for k,p in sources.items()}
    obs = inputs(args.archive)
    depths = {(r['subject'],int(r['size_mm'])):r for r in read(sources['depth']) if r['placement']=='back_right'}
    lung_values = {float(r['rho_ohm_m']) for r in read(sources['fields'])
        if r['role']=='primary' and r['scenario']=='gabriel100_proxy' and r['frequency_hz']=='100000' and r['tissue']=='lung'}
    if len(lung_values)!=1:
        raise ValueError('A unique agreed 100-kHz lung rho is required')
    lung = lung_values.pop()
    fits, fields, pulse_rows = [], [], []
    for u in ('U1','U2'):
        geometry = {s:depths[SUBJECT[u],s] for s in SIZES}
        models = {s:model(s,float(geometry[s]['median_mm'])) for s in SIZES}
        for posture in ('seated','lying'):
            o = {s:obs[u,posture,s] for s in SIZES}
            eff = o[60]['measured_Z_ohm']/(models[60].base[0]/np.pi)
            cases = [('joint_all',SIZES,None,(0,1),(2.,lung))]
            cases += [(f'joint_loo{s}',tuple(t for t in SIZES if t!=s),s,(0,1),(2.,lung)) for s in SIZES]
            cases += [('halfspace60',(60,),None,(),(eff,eff)),
                      ('layer60_fixedlung',(60,),None,(0,),(eff,lung)),
                      ('sequential60_then100140',(100,140),200,(1,),(eff,lung))]
            for name, train, held, free, fixed in cases:
                measured = np.array([o[s]['measured_Z_ohm'] for s in train])
                if free:
                    rho, details = fit([models[s] for s in train], measured, free, fixed)
                else:
                    rho = np.array(fixed)
                    details = dict(baseline_status='conditional_homogeneous_halfspace',at_numerical_bound=False,
                        optimizer_success=True, n_fitted_parameters=1, baseline_training_RMSE_ohm=0.,
                        baseline_training_condition_both_layers=None, baseline_training_rank_both_layers=1)
                info = dict(participant=u,posture=posture,model=name,train_sizes_mm=pack(train),held_size_mm=held,
                    rho_wall_ohm_m=rho[0],rho_lung_ohm_m=rho[1],rho_eff_from_Z60_ohm_m=eff,
                    fixed_lung_reference_ohm_m=lung, baseline_uses_60=(60 in train or name.startswith('sequential')),
                    numerical_search_lower_ohm_m=BOUNDS[0],numerical_search_upper_ohm_m=BOUNDS[1],
                    sequential_sizes_common_baseline_assumed=True, CT_depth_stat='median_mm', **details)
                info.update(n_total_data_estimated_parameters=2 if name=='sequential60_then100140' else details['n_fitted_parameters'],
                    wall_calibration_sizes_mm='60' if name in ('halfspace60','layer60_fixedlung','sequential60_then100140') else pack(train),
                    lung_calibration_sizes_mm='100;140' if name=='sequential60_then100140' else
                        'shared_homogeneous_rho_from60' if name=='halfspace60' else
                        'fixed_reference_not_fitted' if name=='layer60_fixedlung' else pack(train))
                case_fields = {}
                for s in SIZES:
                    z,j = models[s].evaluate(rho)
                    h = float(geometry[s]['median_mm'])
                    zmore,jmore = model(s,h,terms=1024).evaluate(rho)
                    zquad,jquad = model(s,h,radial=6,angular=24).evaluate(rho)
                    fd = np.array([(models[s].evaluate(rho*np.exp(np.eye(2)[k]*1e-5))[0][0]-
                                    models[s].evaluate(rho*np.exp(-np.eye(2)[k]*1e-5))[0][0])/2e-5 for k in range(2)])
                    np.testing.assert_allclose(j[0],fd,rtol=2e-6,atol=1e-8)
                    np.testing.assert_allclose(j.sum(),z[0],rtol=1e-12,atol=1e-11)
                    row = dict(participant=u,posture=posture,model=name,size_mm=s,pair='back_arm',channel='BEI1',
                        rho_wall_ohm_m=rho[0],rho_lung_ohm_m=rho[1],j_wall_ohm=j[0,0],j_lung_ohm=j[0,1],
                        j_common_ohm=j.sum(),predicted_Z_ohm=z[0],measured_Z_ohm=o[s]['measured_Z_ohm'],
                        residual_Z_ohm=z[0]-o[s]['measured_Z_ohm'],
                        h_ct_median_mm=h,h_ct_q1_mm=float(geometry[s]['q1_mm']),h_ct_q3_mm=float(geometry[s]['q3_mm']),
                        ct_usable_rays=int(geometry[s]['usable_rays']),ct_total_rays=int(geometry[s]['total_rays']),
                        nominal_disk_diameter_mm=5, current_arc_span_L_mm=s,voltage_arc_span_mm=s/2,
                        contact_order='A-M-N-B',contact_model='uniform_current_area_averaged_voltage_not_CEM',
                        CT_to_effective_flat_h_validated=False,posture_specific_CT=False,frequency_hz=100000,
                        baseline_status=details['baseline_status'],at_numerical_bound=details['at_numerical_bound'],
                        baseline_train_sizes_mm=pack(train),baseline_uses_60=info['baseline_uses_60'],
                        in_baseline_fit=s in train,held_size_test=s==held,
                        sequential_60_backcheck=(name=='sequential60_then100140' and s==60),
                        equal_layer_base_single_fitted_parameter=name=='halfspace60',
                        homogeneous_derivative_split_is_hypothetical=name=='halfspace60',
                        different_soft_fat_labels_same_rho_are_equivalent=True,
                        start_s=o[s]['start_s'],stop_s=o[s]['stop_s'],window=o[s]['window'],window_evidence=o[s]['window_evidence'],
                        baseline_60_alternating_interference=o[s]['baseline_60_alternating_interference'],
                        baseline_shift_1s_max_ohm=o[s]['baseline_shift_1s_max_ohm'],
                        previous_strict_common_cycles=o[s]['previous_strict_common_cycles'],
                        selected_ecg_strict_common_cycles=o[s]['selected_ecg_strict']['strict_common_cycles'],
                        selected_ecg_contrast_mohm=o[s]['selected_ecg_strict']['pulse_contrast_mohm'],
                        selected_ecg=o[s]['selected_ecg_strict']['timing_ecg'],
                        numerical_series_Z_change_ohm=abs(zmore[0]-z[0]),
                        numerical_quadrature_Z_change_ohm=abs(zquad[0]-z[0]),
                        numerical_series_J_max_change_ohm=np.max(np.abs(jmore-j)),
                        numerical_quadrature_J_max_change_ohm=np.max(np.abs(jquad-j)),
                        numerical_logJ_FD_max_error_ohm=np.max(np.abs(fd-j[0])),
                        numerical_euler_identity_error_ohm=abs(j.sum()-z[0]), **o[s]['ecg2_strict'])
                    row['numerical_convergence_status'] = ('passed_1e-4ohm_Z_and_J' if
                        max(row[k] for k in ('numerical_series_Z_change_ohm','numerical_quadrature_Z_change_ohm',
                                            'numerical_series_J_max_change_ohm','numerical_quadrature_J_max_change_ohm'))<1e-4
                        else 'increase_quadrature_or_series_not_converged')
                    case_fields[s] = row
                    fields.append(row)
                info.update(backcheck_60_predicted_ohm=case_fields[60]['predicted_Z_ohm'],
                    backcheck_60_error_ohm=case_fields[60]['residual_Z_ohm'],
                    test_200_predicted_ohm=case_fields[200]['predicted_Z_ohm'],
                    test_200_error_ohm=case_fields[200]['residual_Z_ohm'],
                    test_200_is_excluded_from_baseline_fit=(200 not in train),
                    all_sizes_RMSE_ohm=float(np.sqrt(np.mean([case_fields[s]['residual_Z_ohm']**2 for s in SIZES]))))
                fits.append(info)
                if name.startswith('joint_'):
                    for clock in ('ecg2_strict','selected_ecg_strict'):
                        pulse_rows.append(dynamic(u,posture,name,info,case_fields,o,train,held,clock))
            print('fit',u,posture,'eight model scenarios',flush=True)
    for key,path in sources.items():
        if sha(path)!=hashes[key+'_sha256']:
            raise RuntimeError('Input changed during computation: '+key)
    for rows in (fits,fields,pulse_rows):
        for row in rows:
            row.update(code_sha256=sha(Path(__file__)),archive_sha256=ARCHIVE_SHA256,
                numpy_version=np.__version__,scipy_version=scipy.__version__,**hashes)
    assert len({(r['participant'],r['posture'],r['model'],r['size_mm']) for r in fields})==len(fields)==128
    assert all(r['pulse_contrast_mohm'] is None for r in fields if r['size_mm']==60)
    write(HERE/'flat_fits.csv',fits)
    write(HERE/'flat_fields.csv',fields)
    write(HERE/'flat_joint_pulse.csv',pulse_rows)
    print(f'{len(fits)} fits, {len(fields)} fields, {len(pulse_rows)} dynamic scenarios; source and derivative checks passed')


if __name__=='__main__':
    main()
