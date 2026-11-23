"""Fixed, exploratory ECG-locked recovery protocol for the 2026-11-19 exports.

Run from the repository root (NumPy, SciPy, matplotlib):
  python -B "Colab Notebooks/exploratory/back_measurement_20261123/small_arrays/recover_pulse.py" --archive PATH

Only coherent_signals.csv and coherent_blocks.csv are written beside this file.
Protocol, diagnostic waves, null distributions and figures go ONLY to the ignored
MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/small_arrays/recover_pulse.
No AI, new breathing-window search, BEI-based cycle selection, polarity fitting,
lag optimization, clinical interpretation, or tissue inversion is performed.

Protocol fixed before inspecting the new recovery results:
* Primary family: four whole-record back_arm BEI1 signals at 60 mm, U1/U2 x
  seated/lying. Holm FWER .05 over exactly four hypotheses, including failures.
* Primary filter: centred [.25,.5,.25], then order-4 Butterworth .7--12 Hz
  forward/backward. Comparators: old .7--12 without FIR and FIR + 1--12 Hz.
  The centred FIR has H(f)=cos(pi*f/fs)**2, zero delay, zero at Nyquist;
  forward/backward Butterworth has squared magnitude response and zero phase.
* QRS and morphology use pulse_20261119._ecg_analysis, ECG ONLY. EMG2 fixed
  in back_arm; bilateral uses the previous ECG-only audit reference channel.
  That audit's morphology_usable gate is retained. Both bilateral 60-mm files
  have failed ECG and remain not_determined, with numerical ECG QC retained.
* RR .45--1.8 s; endpoints pass ECG morphology >=.8; five-second filter edge
  exclusion; complete cycles only. No target-wave quality/amplitude gate.
* Signed contrast: median across timing-accepted cycles of mean Z at 15--35%
  RR minus mean at 65--85% RR. 200 phase bins, half-open intervals; mOhm.
  Six fixed chronological blocks describe whole-record variability, four
  blocks describe the existing eight-second inspiration candidates. SD,
  min/max and quartiles of block medians are descriptive WITHIN-record spread,
  NOT standard errors, confidence intervals or independent-record uncertainty.
* Held-out evidence uses early/late halves, each filtered independently, with
  5 s excluded at both ends of each half. Each half is divided into three
  fixed time blocks. Require >=3 cycles per block and all six blocks. There
  is no time selection or target template fit. Test statistics: cross-product
  of the early/late median block waveforms (mOhm^2), and signed minimum of
  absolute early/late median block contrasts (mOhm; negative if signs differ).
* Conditional null: 4999 independent uniform circular RR-phase shifts PER
  BLOCK, shared by all cycles of that block, separately across six blocks.
  This preserves within-block phase shape and dependence, and tests stable
  phase association across blocks. No per-cycle iid null. Plus-one upper-tail
  p-values; joint p=max(shape p, contrast p), an intersection-union test.
  Gate additionally on unshifted early/late waveform r>=.5 and same sign.
  Filters are not searched for the smallest p. Holm applies only to primary.
* Alternative bands, controls and inspiration windows are descriptive.
  Eight-second inspiration windows cannot support independent half-filtered
  validation with 5-s edge guards; no inferential p-value is assigned to them.
* Low-pass <.5-Hz BEI contrasts and block association with slow baseline/slope
  describe respiratory contamination, without selecting cycles. Whole records
  mix breathing states; QRS association does not prove blood or tissue origin.

CSV contract: unique (participant,posture,pair,size_mm,window,channel). The
unsuffixed contrast and block spread refer to primary processing, ALL timing
cycles. heldout_* uses the independent halves and fewer cycles. Empty numeric
fields are unavailable, never zero. Status fields govern use; rejected numeric
estimates remain diagnostic. waveform_status separately describes waveform
repeatability using p_shape (unadjusted descriptive control); it does NOT
override status or authorize the fixed signed contrast for physical inversion.
Channel roles: BEI1 right_back; BEI2 TTRKG in
back_arm, otherwise left_back. cycle_set_sha256 and block_id match for both
channels. coherent_blocks.csv has one row per block/channel/scope, containing
only aggregate statistics, no waveforms. Window times are seconds from export
start. source_interval indices are the documented BIN packet interval.
The archive SHA and dependency hashes are saved in the local protocol JSON;
each output row carries the protocol SHA, code SHA and archive SHA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = HERE.parents[3]
LOCAL = ROOT / 'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/small_arrays/recover_pulse'
sys.path.insert(0, str(STUDY))

import numpy as np
import scipy
from scipy import signal, stats
from analyze_recordings_20261119 import ARCHIVE_SHA256, iter_exports
from pulse_20261119 import _ecg_analysis
from summarize_pulse_20261119 import review_windows

FS = 1000
PHASE = np.arange(200) / 200
POS = (PHASE >= .15) & (PHASE < .35)
NEG = (PHASE >= .65) & (PHASE < .85)
VARIANTS = {'primary': (True, (.7, 12)), 'legacy': (False, (.7, 12)),
            'second_band': (True, (1., 12))}
PROTOCOL = dict(version='recover-pulse-20261123-v1', fs_hz=FS, probe_khz=100,
    filters=VARIANTS, rr_s=[.45, 1.8], edge_s=5, phase_bins=200,
    contrast='median_cycles(mean_15_35pctRR-minus-mean_65_85pctRR)',
    whole_blocks=6, inspiration_blocks=4, heldout_blocks_per_half=3,
    null='independent_uniform_circular_RR_phase_per_block', null_replicates=4999,
    random_seed=20261123, primary_family='whole_back_arm_BEI1_60_U1_U2_seated_lying',
    multiplicity='Holm_four_joint_intersection_union_pvalues', alpha=.05,
    shape_r_min=.5, minimum_cycles_per_heldout_block=3,
    uncertainty='descriptive_between_time_block_spread_not_CI_or_SE')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: ('' if isinstance(v, (float, np.floating)) and not np.isfinite(v)
                            else float(v) if isinstance(v, np.floating)
                            else int(v) if isinstance(v, np.integer) else v)
                        for k, v in row.items()})


def condition(row):
    return row['participant'], row['posture'], row['pair'], int(row['size_mm'])


def centred(x):
    y = x.copy()
    y[1:-1] = .25*x[:-2] + .5*x[1:-1] + .25*x[2:]
    return y


def filtered(x, variant):
    fir, band = VARIANTS[variant]
    x = centred(x) if fir else x
    sos = signal.butter(4, band, btype='bandpass', fs=FS, output='sos')
    return signal.sosfiltfilt(sos, x-np.median(x), padlen=min(5*FS, len(x)-1))


def stack(x, pairs):
    if not len(pairs):
        return np.empty((0, len(PHASE)))
    locations = pairs[:, :1] + np.diff(pairs, axis=1)*PHASE
    return np.interp(locations, np.arange(len(x)), x)*1000


def contrasts(waves):
    return waves[..., POS].mean(axis=-1) - waves[..., NEG].mean(axis=-1)


def corr(a, b):
    a, b = a-np.mean(a), b-np.mean(b)
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/norm) if norm else np.nan


def cycle_hash(pairs):
    return hashlib.sha256(np.asarray(pairs, dtype='<i8').tobytes()).hexdigest()


def timing(data, key, previous):
    records = previous[key]
    channel = 2 if key[2] == 'back_arm' else int(float(records[1]['reference_ecg_channel']))
    audit = records[channel]
    peaks, good, usable, qc = _ecg_analysis(data[:, channel], FS, 5., None, (.45, 1.8))
    pairs = np.column_stack((peaks[:-1], peaks[1:]))
    valid = []
    for j, (a, b) in enumerate(pairs):
        valid.append(good[j] and good[j+1] and .45*FS <= b-a <= 1.8*FS
                     and usable[a:b+1].all())
    pairs = pairs[np.asarray(valid, dtype=bool)]
    ok = audit['morphology_usable'] == 'True'
    if key[2:] == ('bilateral', 60):
        ok = False  # Prior independent ECG audit, not BEI results.
    timing_qc = ('not_determined_prior_ecg_failed' if not ok else
                 'not_determined_no_timing_cycles' if not len(pairs) else 'pass_ecg_only')
    info = dict(timing_emg=f'EMG{channel}', timing_qc=timing_qc,
        timing_prior_morphology_usable=audit['morphology_usable'],
        timing_prior_retained_fraction=float(audit['retained_fraction']),
        timing_prior_block_corr_min=float(audit['split_corr_min']) if audit['split_corr_min'] else np.nan,
        timing_n_candidates=qc['n_candidates'], timing_n_morphology=qc['n_morphology_pass'],
        timing_filter_valid_fraction=qc['filter_valid_fraction'],
        timing_step_outlier_samples=qc['step_outlier_samples'],
        timing_median_qrs_r=qc['median_qrs_correlation'],
        timing_n_cycles_before_prior_gate=len(pairs), timing_algorithm='pulse_20261119._ecg_analysis')
    return pairs if ok else np.empty((0, 2), int), info


def summarize_blocks(waves, pairs, edges, slow_waves, base, common, scope):
    mids = pairs.mean(axis=1)/FS
    rows = []
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (mids >= a) & (mids < b)
        values = contrasts(waves[mask])
        slow = contrasts(slow_waves[mask])
        rows.append(dict(common, scope=scope, block_id=j, start_s=a, stop_s=b,
            N=int(mask.sum()), cycle_set_sha256=cycle_hash(pairs[mask]),
            contrast_mohm=np.median(values) if len(values) else np.nan,
            slow_contrast_mohm=np.median(slow) if len(slow) else np.nan,
            baseline_median_ohm=np.median(base[mask]) if mask.any() else np.nan,
            second_band_contrast_mohm=np.nan, legacy_contrast_mohm=np.nan))
    return rows


def heldout(x, pairs, variant, rng, reps):
    """No selection using x. Halves have separate filter calls and 5-s guards."""
    midpoint = len(x)//2
    blocks, selections, bounds, folded = [], [], [], np.full(len(x), np.nan)
    for first, last in [(0, midpoint), (midpoint, len(x))]:
        y = filtered(x[first:last], variant)
        folded[first:last] = y
        edges = np.linspace(first+5*FS, last-5*FS, 4)
        for lo, hi in zip(edges[:-1], edges[1:]):
            # Full cycles in the block: no cycle shared by two blocks.
            selected = pairs[(pairs[:, 0] >= lo) & (pairs[:, 1] < hi)]
            blocks.append(stack(y, selected-first))
            selections.append(selected)
            bounds.append((lo/FS, hi/FS))
    info = dict(heldout_N=sum(map(len, selections)), heldout_block_N=';'.join(str(len(p)) for p in selections),
                heldout_shape_r=np.nan, heldout_early_contrast_mohm=np.nan,
                heldout_late_contrast_mohm=np.nan, heldout_sign_reproduced=False,
                p_shape=np.nan, p_contrast=np.nan, p_joint=np.nan,
                heldout_qc='insufficient_blocks')
    diagnostic = dict(blocks=blocks, selections=selections, bounds=bounds, filtered=folded)
    # Preserve descriptive early/late numerical results even when an individual
    # block is too short for the registered randomization test. Do not relax it.
    nonempty = [j for j, w in enumerate(blocks) if len(w)]
    if not any(j < 3 for j in nonempty) or not any(j >= 3 for j in nonempty):
        return info, diagnostic
    blockwaves = np.array([np.median(blocks[j], axis=0) for j in nonempty])
    blockwaves -= blockwaves.mean(axis=1, keepdims=True)
    blockcontrasts = np.array([np.median(contrasts(blocks[j])) for j in nonempty])
    isearly = np.array(nonempty) < 3
    early, late = np.median(blockwaves[isearly], axis=0), np.median(blockwaves[~isearly], axis=0)
    early -= early.mean(); late -= late.mean()
    ce, cl = np.median(blockcontrasts[isearly]), np.median(blockcontrasts[~isearly])
    info.update(heldout_shape_r=corr(early, late), heldout_early_contrast_mohm=ce,
                heldout_late_contrast_mohm=cl, heldout_sign_reproduced=bool(ce*cl > 0))
    diagnostic.update(early=early, late=late)
    if min(map(len, blocks)) < 3:
        return info, diagnostic
    observed_shape = np.mean(early*late)
    observed_contrast = np.sign(ce*cl)*min(abs(ce), abs(cl))
    # Contrast lookup retains median-per-cycle definition for EVERY phase shift.
    lookup = np.array([[np.median(contrasts(np.roll(w, s, axis=1)))
                        for s in range(200)] for w in blocks])
    nullshape, nullcontrast = [], []
    for start in range(0, reps, 250):
        shifts = rng.integers(0, 200, size=(min(250, reps-start), 6))
        ix = (np.arange(200)[None, None, :] - shifts[..., None]) % 200
        rotated = blockwaves[np.arange(6)[None, :, None], ix]
        e = np.median(rotated[:, :3], axis=1); l = np.median(rotated[:, 3:], axis=1)
        e -= e.mean(axis=1, keepdims=True); l -= l.mean(axis=1, keepdims=True)
        nullshape.extend(np.mean(e*l, axis=1))
        bc = lookup[np.arange(6)[None, :], shifts]
        a, b = np.median(bc[:, :3], axis=1), np.median(bc[:, 3:], axis=1)
        nullcontrast.extend(np.sign(a*b)*np.minimum(abs(a), abs(b)))
    ns, nc = np.array(nullshape), np.array(nullcontrast)
    ps = (1+np.sum(ns >= observed_shape))/(reps+1)
    pc = (1+np.sum(nc >= observed_contrast))/(reps+1)
    info.update(heldout_qc='pass_six_blocks', heldout_shape_r=corr(early, late),
        heldout_early_contrast_mohm=ce, heldout_late_contrast_mohm=cl,
        heldout_sign_reproduced=bool(ce*cl > 0), p_shape=ps, p_contrast=pc,
        p_joint=max(ps, pc), heldout_crossproduct_mohm2=observed_shape,
        heldout_signed_min_mohm=observed_contrast)
    diagnostic.update(early=early, late=late, null_shape=ns, null_contrast=nc)
    return info, diagnostic


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order]*(len(values)-np.arange(len(values)))))
    return adjusted


def selfcheck():
    """Meaningful numerical controls: sign, phase response, shift null, Holm."""
    t = np.arange(60000)/FS
    sine = np.cos(2*np.pi*2*t)
    clean = centred(sine + 12*(-1.)**np.arange(len(t)))
    assert np.max(abs(clean[1:-1]-np.cos(np.pi*2/FS)**2*sine[1:-1])) < 1e-10
    pairs = np.array([[5000, 6000], [7000, 8000]])
    w = stack(.001*np.sin(2*np.pi*np.arange(60000)/FS), pairs)
    expected = np.sin(2*np.pi*PHASE[POS]).mean()-np.sin(2*np.pi*PHASE[NEG]).mean()
    assert np.allclose(contrasts(w), expected)
    assert np.allclose(contrasts(-w), -expected)
    assert np.allclose(holm([.01, .04, .03, .002]), [.03, .06, .06, .008])
    # Randomization must detect an independently repeated known waveform, and
    # reject a deterministic early/late polarity reversal without changing QC.
    pairs = np.column_stack((np.arange(1000, 58000, 1000), np.arange(2000, 59000, 1000)))
    x = .001*np.sin(2*np.pi*t)
    result, _ = heldout(x, pairs, 'primary', np.random.default_rng(1), 999)
    assert result['p_joint'] < .01 and result['heldout_shape_r'] > .99
    x[30000:] *= -1
    result, _ = heldout(x, pairs, 'primary', np.random.default_rng(1), 999)
    assert not result['heldout_sign_reproduced'] and result['heldout_shape_r'] < -.99
    return 'passed_known_FIR_gain_sign_phase_null_and_reversal'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args()
    # Privacy boundary is checked, not assumed; no user-selectable output path.
    assert LOCAL.resolve().is_relative_to((ROOT/'MATLAB_TRKG4_real_subjects/output').resolve())
    check = subprocess.run(['git', 'check-ignore', '-q', str(LOCAL/'probe.npz')], cwd=ROOT)
    if check.returncode:
        raise RuntimeError('Local diagnostic directory is not ignored by Git')
    LOCAL.mkdir(parents=True, exist_ok=True)
    deps = ['analyze_recordings_20261119.py', 'pulse_20261119.py', 'summarize_pulse_20261119.py',
            'ecg_assignment_20261119.csv', 'bin_intervals_20261119.csv', 'inspiration_windows_20261119.csv']
    code_sha = sha(Path(__file__))
    protocol_sha = hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()
    first_registration = json.loads((LOCAL/'protocol.json').read_text(encoding='utf-8')) if (LOCAL/'protocol.json').exists() else {}
    if first_registration and first_registration['protocol_sha256'] != protocol_sha:
        raise RuntimeError('Protocol changed: preserve and review the original registration before rerunning')
    registration = dict(PROTOCOL, registered_utc=first_registration.get('registered_utc', datetime.now(timezone.utc).isoformat()),
        executed_utc=datetime.now(timezone.utc).isoformat(),
        initial_code_sha256=first_registration.get('initial_code_sha256', first_registration.get('code_sha256', code_sha)),
        post_registration_changes='schema_labels_and_descriptive_insufficient_block_results_only_no_threshold_changes',
        registration_status='fixed_before_this_reanalysis_not_external_preregistration',
        code_sha256=code_sha, protocol_sha256=protocol_sha, archive_sha256=ARCHIVE_SHA256,
        dependency_sha256={name: sha(STUDY/name) for name in deps},
        numpy_version=np.__version__, scipy_version=scipy.__version__, protocol_text=__doc__)
    (LOCAL/'protocol.json').write_text(json.dumps(registration, indent=2), encoding='utf-8')
    print('Registered', protocol_sha, 'before reading exports', flush=True)
    print('Selfcheck:', selfcheck(), flush=True)
    previous = {}
    for r in load_csv(STUDY/'ecg_assignment_20261119.csv'):
        if r['row_type'] == 'record':
            previous.setdefault(condition(r), {})[int(r['channel'])] = r
    intervals = {condition(r): r for r in load_csv(STUDY/'bin_intervals_20261119.csv')}
    windows = review_windows()
    rows, blockrows, plots = [], [], []
    for ki, (key, data) in enumerate(iter_exports(args.archive)):
        u, posture, pair, size = key
        rid = f'{u}_{posture}_{pair}_{size}'
        meta = intervals[key]
        if not (len(data) == int(meta['samples']) and data[0, 0] == int(meta['first_count'])
                and data[-1, 0] == int(meta['last_count']) and int(meta['nominal_fs_hz']) == FS):
            raise ValueError(f'BIN interval mismatch: {rid}')
        pairs, timing_info = timing(data, key, previous)
        duration = len(data)/FS
        base_common = dict(participant=u, posture=posture, pair=pair, size_mm=size,
            record_id=rid, fs_hz=FS, probe_khz=100,
            timebase_qc='COUNT_contiguous_BIN_interval_match_nominal_1000Hz',
            timebase_limit='oscillator_accuracy_and_setting_unit_not_calibrated',
            source_interval_start=int(meta['start_data_index']), source_interval_stop=int(meta['end_data_index_exclusive']),
            archive_sha256=ARCHIVE_SHA256, code_sha256=code_sha, protocol_sha256=protocol_sha,
            **timing_info)
        bounds, grade = windows[key]
        selections = [('whole', (0., duration), 'mixed_respiratory_states')]
        if bounds:
            selections.append(('inspiration_candidate', bounds, grade))
        diagnostics = {'time_s': np.arange(len(data))/FS, 'ecg_mv': data[:, int(timing_info['timing_emg'][-1])],
                       'timing_pairs': pairs}
        for ch in (1, 2):
            x = data[:, ch+2]
            role = 'right_back' if ch == 1 else 'TTRKG' if pair == 'back_arm' else 'left_back'
            allfiltered = {v: filtered(x, v) for v in VARIANTS}
            slow = signal.sosfiltfilt(signal.butter(4, .5, fs=FS, output='sos'), centred(x))
            half_results, half_diag = {}, {}
            for v in VARIANTS:
                half_results[v], half_diag[v] = heldout(x, pairs, v, np.random.default_rng(20261123+ki), PROTOCOL['null_replicates'])
                if size == 60:
                    diagnostics[f'BEI{ch}_{v}_ohm'] = allfiltered[v]
                    diagnostics[f'BEI{ch}_{v}_heldout_ohm'] = half_diag[v]['filtered']
                    for name in ('early', 'late', 'null_shape', 'null_contrast'):
                        if name in half_diag[v]:
                            diagnostics[f'BEI{ch}_{v}_{name}'] = half_diag[v][name]
            for window, (lo, hi), evidence in selections:
                selected = pairs[(pairs[:, 0] >= lo*FS) & (pairs[:, 1] < hi*FS)]
                common = dict(base_common, window=window, channel=f'BEI{ch}', role=role,
                    start_s=lo, stop_s=hi, respiratory_evidence=evidence,
                    respiratory_status='mixed_states' if window == 'whole' else 'previous_candidate_not_event_marked',
                    N=len(selected), cycle_set_sha256=cycle_hash(selected),
                    contrast_definition='median_cycles(mean_15_35pctRR-minus-mean_65_85pctRR)',
                    uncertainty_scale='block_median_SD_IQR_minmax_descriptive_not_SE_not_CI',
                    primary_filter='centred_1_4_1_2_1_4_then_zero_phase_Butter4_0.7_12Hz')
                row = dict(common)
                waves = {v: stack(y, selected) for v, y in allfiltered.items()}
                sw = stack(slow, selected)
                base = sw.mean(axis=1)/1000
                edges = np.linspace(max(lo, 5), min(hi, duration-5), 7 if window == 'whole' else 5)
                br = summarize_blocks(waves['primary'], selected, edges, sw, base, common, 'whole_window' if window == 'whole' else 'inspiration_window')
                for v in VARIANTS:
                    c = contrasts(waves[v])
                    row['contrast_mohm' if v == 'primary' else v+'_contrast_mohm'] = np.median(c) if len(c) else np.nan
                    mids = selected.mean(axis=1)/FS
                    for b in br:
                        m = (mids >= b['start_s']) & (mids < b['stop_s'])
                        if v != 'primary':
                            b[v+'_contrast_mohm'] = np.median(c[m]) if m.any() else np.nan
                values = np.array([b['contrast_mohm'] for b in br if b['N']])
                row.update(n_blocks=len(values), block_min_mohm=np.min(values) if len(values) else np.nan,
                    block_max_mohm=np.max(values) if len(values) else np.nan,
                    block_q25_mohm=np.quantile(values, .25) if len(values) else np.nan,
                    block_q75_mohm=np.quantile(values, .75) if len(values) else np.nan,
                    block_sd_mohm=np.std(values, ddof=1) if len(values)>1 else np.nan,
                    block_contrasts_mohm=';'.join(f'{v:.9g}' for v in values),
                    slow_contrast_mohm=np.median(contrasts(sw)) if len(sw) else np.nan,
                    even_minus_odd_raw_mohm=np.median(np.diff(x)*np.where(data[1:, 0]%2, -1, 1))*1000,
                    even_minus_odd_after_FIR_mohm=np.median(np.diff(centred(x))[1:-1]*np.where(data[2:-1, 0]%2, -1, 1))*1000)
                if len(values) >= 3:
                    baselines = np.array([b['baseline_median_ohm'] for b in br if b['N']])
                    slopes = np.array([b['slow_contrast_mohm'] for b in br if b['N']])
                    row['block_contrast_vs_baseline_spearman'] = stats.spearmanr(values, baselines).statistic
                    row['block_contrast_vs_slow_contrast_spearman'] = stats.spearmanr(values, slopes).statistic
                if window == 'whole':
                    row.update(half_results['primary'])
                    for v in ('legacy', 'second_band'):
                        row.update({v+'_'+k: val for k, val in half_results[v].items()})
                    for j, (w, p, (a, b)) in enumerate(zip(half_diag['primary']['blocks'], half_diag['primary']['selections'], half_diag['primary']['bounds'])):
                        blockrows.append(dict(common, scope='independent_halves', block_id=j, start_s=a, stop_s=b,
                            N=len(p), cycle_set_sha256=cycle_hash(p), contrast_mohm=np.median(contrasts(w)) if len(w) else np.nan,
                            half='early' if j<3 else 'late'))
                else:
                    row.update(heldout_qc='not_testable_8s_window_with_5s_edge_guards', p_joint=np.nan)
                row['primary_family'] = window == 'whole' and size == 60 and pair == 'back_arm' and ch == 1
                row['p_holm4'] = np.nan
                row['status'] = 'pending'
                rows.append(row); blockrows.extend(br)
            if size == 60:
                plots.append((rid, ch, allfiltered, half_diag['primary'], timing_info, bounds))
        if size == 60:
            np.savez_compressed(LOCAL/(rid+'.npz'), **diagnostics)
        print(rid, 'timing cycles', len(pairs), timing_info['timing_qc'], flush=True)
    primary = [r for r in rows if r['primary_family']]
    assert len(primary) == 4
    for r, p in zip(primary, holm([r['p_joint'] if np.isfinite(r['p_joint']) else 1. for r in primary])):
        r['p_holm4'] = p
    for r in rows:
        p = r['p_holm4'] if r['primary_family'] else r['p_joint']
        r['sign_stable_across_filters'] = bool(r['N'] and r['contrast_mohm']*r['legacy_contrast_mohm'] > 0
                                             and r['contrast_mohm']*r['second_band_contrast_mohm'] > 0)
        if r['timing_qc'] != 'pass_ecg_only':
            r['status'] = 'not_determined_timing'
        elif r['window'] != 'whole':
            r['status'] = 'descriptive_candidate_window_no_independent_validation'
        elif r['heldout_qc'] != 'pass_six_blocks':
            r['status'] = 'not_determined_insufficient_heldout_blocks'
        elif p <= .05 and r['heldout_shape_r'] >= .5 and r['heldout_sign_reproduced'] and r['sign_stable_across_filters']:
            r['status'] = 'QRS_coherent_component_primary_FWER' if r['primary_family'] else 'QRS_coherent_control_unadjusted'
        else:
            r['status'] = 'not_recovered_reproducibly'
        r['physical_use'] = 'signed_impedance_only_not_tissue_or_blood_identification' if r['status'].startswith('QRS_coherent') else 'diagnostic_only_not_established_pulse'
        if r['window'] != 'whole' or r['timing_qc'] != 'pass_ecg_only' or r['heldout_qc'] != 'pass_six_blocks':
            r['waveform_status'] = 'not_testable'
        elif r['p_shape'] <= .05 and r['heldout_shape_r'] >= .5:
            r['waveform_status'] = 'QRS_shape_reproduced_unadjusted_descriptive'
        else:
            r['waveform_status'] = 'QRS_shape_not_reproduced'
    write_csv(HERE/'coherent_signals.csv', rows)
    write_csv(HERE/'coherent_blocks.csv', blockrows)
    if not args.no_plots:
        make_plots(plots, rows)
    write_csv(LOCAL/'primary_summary.csv', primary)
    for r in primary:
        print(r['record_id'], f"N={r['N']} contrast={r['contrast_mohm']:.6g} mOhm blocks=[{r['block_min_mohm']:.6g},{r['block_max_mohm']:.6g}] r={r['heldout_shape_r']:.3f} pHolm={r['p_holm4']:.4f} {r['status']}", flush=True)
    print(f'Wrote {len(rows)} signal rows and {len(blockrows)} block rows; local diagnostics: {LOCAL}', flush=True)


def make_plots(plots, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(6, 2, figsize=(13, 18), layout='constrained')
    for i, (rid, ch, traces, hd, tq, bounds) in enumerate(p for p in plots if p[1] == 1):
        t = np.arange(len(traces['primary']))/FS
        ax, bx = axes[i]
        for v, y in traces.items():
            ax.plot(t[::10], y[::10]*1000, lw=.6, alpha=.7, label=v)
        if bounds:
            ax.axvspan(*bounds, color='green', alpha=.1)
        ax.set(title=rid+' BEI1', xlabel='Time (s)', ylabel='Filtered impedance (mOhm)')
        ax.legend(fontsize=7); ax.grid(alpha=.2)
        if 'early' in hd:
            bx.plot(PHASE, hd['early'], label='Early: independent filtering')
            bx.plot(PHASE, hd['late'], label='Late: independent filtering')
            bx.legend(fontsize=7)
        else:
            bx.text(.1, .5, 'NOT DETERMINED: ECG timing failed', transform=bx.transAxes)
        bx.axvspan(.15, .35, alpha=.1, color='green'); bx.axvspan(.65, .85, alpha=.1, color='red')
        bx.set(xlabel='RR phase', ylabel='QRS-locked component (mOhm)')
        bx.grid(alpha=.2)
    fig.savefig(LOCAL/'six_60mm_overview.png', dpi=160); plt.close(fig)
    for rid, ch, traces, hd, tq, bounds in plots:
        if ch != 1:
            continue
        with np.load(LOCAL/(rid+'.npz')) as d:
            fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True, layout='constrained')
            t = d['time_s']
            for k in (1, 2):
                for v in VARIANTS:
                    axes[k-1].plot(t[::5], d[f'BEI{k}_{v}_ohm'][::5]*1000, lw=.6, label=v)
                axes[k-1].set_ylabel(f'BEI{k} (mOhm)'); axes[k-1].legend(fontsize=8)
            axes[2].plot(t[::5], d['ecg_mv'][::5], lw=.6)
            axes[2].set_ylabel(tq['timing_emg']+' (mV)')
            p = d['timing_pairs']
            if len(p):
                axes[3].plot(p[:, 0]/FS, np.diff(p, axis=1)[:, 0]/FS, '.-')
            axes[3].set(xlabel='Time from export start (s)', ylabel='Accepted RR (s)')
            for ax in axes:
                if bounds:
                    ax.axvspan(*bounds, color='green', alpha=.1)
                ax.grid(alpha=.2)
            fig.suptitle(rid+' | '+tq['timing_qc'])
            fig.savefig(LOCAL/(rid+'.png'), dpi=140); plt.close(fig)
    controls = [r for r in rows if r['window']=='whole' and r['size_mm'] != 60]
    fig, ax = plt.subplots(figsize=(12, 9), layout='constrained')
    y = np.arange(len(controls))
    for j, r in enumerate(controls):
        ax.plot([r['block_min_mohm'], r['block_max_mohm']], [j, j], color='#bbbbbb')
        ax.plot(r['contrast_mohm'], j, 'o', color='teal' if r['status'].startswith('QRS_coherent') else 'darkorange')
    ax.set_yticks(y, [r['record_id']+' '+r['channel'] for r in controls], fontsize=7)
    ax.axvline(0, color='black', lw=.6)
    ax.set(xlabel='Signed contrast (mOhm); lines: block min/max, not CI', title='100/140/200 mm controls; teal = held-out evidence, unadjusted')
    fig.savefig(LOCAL/'controls_overview.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
