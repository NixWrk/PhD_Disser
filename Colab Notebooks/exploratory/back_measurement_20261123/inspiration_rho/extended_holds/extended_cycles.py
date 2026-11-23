"""Independent posterior-channel QC, November 25-record series.

Run python -B extended_cycles.py --archive <original ZIP>.
Writes only extended_cycles.csv here; individual indices, masks and diagnostic
signals are restricted to the already ignored MATLAB output/extended_holds/cycles.
No recovery, demodulation, pulse-selected breathing windows, or changed old code.

Keys: participant,posture,pair,size_mm,variant,timing_basis,channel.
variant=primary|fixed10|fixed12|fixed15|original8. Clocks ecg2_fixed (primary),
auto_selected (original full-record ECG quality ranking), ecg1_fixed (sensitivity).
BEI1 is right posterior; BEI2 is left posterior ONLY in bilateral recordings.
Individual acceptance is the ORIGINAL per-channel timing, morphology and amplitude
QC, independent of the other BEI. Old paired acceptance is exported separately.
All events remain AUTOMATIC QRS CANDIDATES, not confirmed anatomical R waves.
Respiratory support and ECG/BEI technical QC are separate, neither validates tissue.

QRS and both RR endpoints must lie in [start,stop), absolute TXT sample indices.
Filtering and QC are imported from pulse_20261119.py unchanged. The original
201-point zero-start waveform sets pulse-morphology QC; reported C/PTP use exactly
flat_rho's 200-point RR grid without individual baseline removal. C is median
cycle contrast mean[.15,.35)-mean[.65,.85); PTP is range of pointwise median.
Report amplitudes only for >=5 individually accepted cycles, with set SHA256.
Reason counts overlap and refer to COMPLETE RR IN THE WINDOW, not whole-record
outside_interval rejections. Timing-only sets remain available even when BEI QC
rejects every wave. Manual review does not silently edit candidate indices.

16 original8 back_arm ecg2_fixed old-paired sets/C/PTP must reproduce flat_fields.
The 23 annotated original8 auto_selected sets must reproduce pulse_levels.
60-mm split-half and even/odd-sample diagnostics retain the same selected cycles;
they are sensitivity descriptions, not independent physiological validation.
External cross_lead_140 is an independent, separately named result owned elsewhere.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ROOT = STUDY.parents[2]
PRIVATE = ROOT/'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/extended_holds/cycles'
sys.path.insert(0, str(STUDY))
import numpy as np
import scipy
from scipy import signal
from analyze_recordings_20261119 import ARCHIVE_SHA256, iter_exports
from summarize_pulse_20261119 import review_windows
from pulse_20261119 import analyze_pulse, _ecg_analysis, _raw_quality, _filter_segments, _correlation

FS = 1000
PHASE = np.arange(200)/200
POS = (PHASE >= .15) & (PHASE < .35)
NEG = (PHASE >= .65) & (PHASE < .85)
BASES = ('ecg2_fixed', 'auto_selected', 'ecg1_fixed')
# Filled only after inspecting the saved actual ECG/BEI diagnostic panels.
VISUAL = {
    ('U1_lying_back_arm_60',1):('visual_ambiguous_no_manual_rescue','ECG1 noise and inconsistent snippets; no defensible manual candidate series.'),
    ('U1_lying_back_arm_60',2):('visual_candidate_train_supported','Recurrent sharp ECG2 complexes; posterior timing-pass curves lack consistent shape.'),
    ('U1_seated_back_arm_60',1):('visual_ambiguous_no_manual_rescue','ECG1 noise and inconsistent snippets; no defensible manual candidate series.'),
    ('U1_seated_back_arm_60',2):('visual_candidate_train_supported','Recurrent ECG2 complexes with early transient; posterior curves vary strongly.'),
    ('U1_seated_bilateral_60',1):('visual_ambiguous_no_manual_rescue','Both ECGs disturbed; candidate snippets do not establish a reliable QRS series.'),
    ('U1_seated_bilateral_60',2):('visual_ambiguous_no_manual_rescue','Both ECGs disturbed; candidate snippets do not establish a reliable QRS series.'),
    ('U2_lying_back_arm_60',1):('visual_ambiguous_no_manual_rescue','ECG1 noise and inconsistent snippets; no defensible manual candidate series.'),
    ('U2_lying_back_arm_60',2):('visual_candidate_train_supported','Recurrent sharp ECG2 complexes; a candidate/short RR remains rejected by timing QC.'),
    ('U2_seated_back_arm_60',1):('visual_ambiguous_no_manual_rescue','ECG1 noise and inconsistent snippets; no defensible manual candidate series.'),
    ('U2_seated_back_arm_60',2):('visual_candidate_train_supported','Recurrent ECG2 complexes; posterior timing-pass curves lack consistent shape.'),
    ('U2_seated_bilateral_60',1):('visual_ambiguous_no_manual_rescue','Both ECGs disturbed; no supported manual QRS series from the inspected interval.'),
    ('U2_seated_bilateral_60',2):('visual_ambiguous_no_manual_rescue','Both ECGs disturbed; no supported manual QRS series from the inspected interval.'),
    ('U2_lying_back_arm_100',1):('visual_candidate_train_supported','Both ECGs have consistent sharp complexes; posterior waves vary with large outliers.'),
    ('U2_lying_back_arm_100',2):('visual_candidate_train_supported','Both ECGs have consistent sharp complexes; posterior waves vary with large outliers.'),
    ('U2_lying_back_arm_140',1):('visual_candidate_train_supported','Recurrent complexes and some extraneous automatic candidates; original accepted alternative retained separately.'),
    ('U2_lying_back_arm_140',2):('visible_QRS_rejected_by_original_raw_QC','Visible recurrent sharp complexes; original raw-step QC fragments ECG2 and leaves no filterable segment. Independent cross_lead_140 remains separate.'),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def key(r):
    return r['participant'], r['posture'], r['pair'], int(r['size_mm'])


def json_default(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v))


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return None
    return v


def filtered(x, fs=FS, ecg=False):
    valid, qc = _raw_quality(x, fs, is_ecg=ecg)
    if ecg:
        sos = np.vstack([signal.tf2sos(*signal.iirnotch(h, 30, fs=fs)) for h in (50,100,150)] +
                        [signal.butter(4, [.5,40], fs=fs, btype='bandpass', output='sos')])
    else:
        sos = signal.butter(4, [.7,12], fs=fs, btype='bandpass', output='sos')
    y, usable = _filter_segments(x, valid, fs, sos, 3 if ecg else 5, 5)
    return y, usable, qc


def wave_array(y, pairs):
    return np.asarray([np.interp(a+(b-a)*PHASE, np.arange(a,b+1), y[a:b+1])
                       for a,b in pairs]).reshape(-1,200)


def amplitudes(y, pairs, minimum=5):
    if len(pairs) < minimum:
        return dict(pulse_contrast_mohm=None,pulse_median_wave_ptp_mohm=None,
                    cycle_ptp_median_mohm=None)
    waves = wave_array(y, pairs)
    assert np.isfinite(waves).all()
    c = 1000*(waves[:,POS].mean(axis=1)-waves[:,NEG].mean(axis=1))
    return dict(pulse_contrast_mohm=float(np.median(c)),
                pulse_median_wave_ptp_mohm=float(1000*np.ptp(np.median(waves,axis=0))),
                cycle_ptp_median_mohm=float(1000*np.median(np.ptp(waves,axis=1))))


def reason_counts(cycles, ch=None):
    return dict(sorted(Counter(reason for c in cycles for reason in
        (c['timing_reasons'] if ch is None else c['channels'][str(ch)]['reasons'])).items()))


def report(data, bounds, clock):
    t = np.arange(len(data))/FS
    stop = np.nextafter(bounds[1], -np.inf)
    if clock == 'auto_selected':
        return analyze_pulse(t,data[:,1],data[:,3],data[:,4],ecg2=data[:,2],
                             interval_s=(bounds[0],stop),return_cycles=True)
    ch = 2 if clock == 'ecg2_fixed' else 1
    return analyze_pulse(t,data[:,ch],data[:,3],data[:,4],
                         interval_s=(bounds[0],stop),return_cycles=True)


def small_diagnostics(data, ch, y, pairs, bounds, clock):
    out = {}
    midpoint = sum(bounds)/2
    for tag, selected in [('first_half', pairs[pairs[:,1]/FS < midpoint]),
                          ('second_half',pairs[pairs[:,0]/FS >= midpoint])]:
        out[tag+'_same_set_n'] = len(selected)
        out[tag+'_same_set_C_mohm'] = amplitudes(y,selected)['pulse_contrast_mohm']
        out[tag+'_same_set_PTP_mohm'] = amplitudes(y,selected)['pulse_median_wave_ptp_mohm']
    halves = [(bounds[0],midpoint),(midpoint,bounds[1])]
    for tag, b in zip(('first_half','second_half'),halves):
        rr = report(data,b,clock)
        out[tag+'_separate_QC_n'] = rr['channels'][str(ch)]['n_accepted_cycles']
    ma = pairs[pairs[:,1]/FS < midpoint]
    mb = pairs[pairs[:,0]/FS >= midpoint]
    out['split_wave_correlation_diagnostic'] = _correlation(
        np.median(wave_array(y,ma),axis=0),np.median(wave_array(y,mb),axis=0)) if len(ma)>=2 and len(mb)>=2 else None
    out['split_status'] = 'same_full_window_selection_not_independent_validation'
    parity_waves = []
    for parity in (0,1):
        yy,valid,_ = filtered(data[parity::2,ch+2],FS/2)
        xx = np.arange(len(yy))*2+parity
        waves = np.array([np.interp(a+(b-a)*PHASE,xx,yy) for a,b in pairs])
        ok = all(valid[max(0,int(np.ceil((a-parity)/2))):int(np.floor((b-parity)/2))+1].all() for a,b in pairs)
        if not ok or not np.isfinite(waves).all():
            parity_waves.append(None)
            continue
        m = np.median(waves,axis=0)
        parity_waves.append(m)
        out[f'raw_sample_parity{parity}_C_mohm'] = float(1000*np.median(waves[:,POS].mean(1)-waves[:,NEG].mean(1)))
        out[f'raw_sample_parity{parity}_median_PTP_mohm'] = float(1000*np.ptp(m))
    if all(w is not None for w in parity_waves):
        even,odd = parity_waves
        out['sample_parity_wave_correlation'] = _correlation(even,odd)
        out['sample_parity_difference_PTP_mohm'] = float(1000*np.ptp(even-odd))
    out['parity_status'] = 'unaveraged_decimation_aliases_alternating_envelope_diagnostic_only'
    a,b = [round(t*FS) for t in bounds]
    x = data[a:b,ch+2]
    out['raw_alternating_component_mohm'] = float(500*abs(np.median(np.diff(x)*np.where(np.arange(a,b-1)%2,-1,1))))
    return out


def review_plot(record_id, data, arrays, metadata, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    meta = metadata['windows']['primary__ecg2_fixed__']
    a,b = meta['start_s'],meta['stop_s']
    fig,axes = plt.subplots(4,2,figsize=(15,10),layout='constrained')
    t = arrays['time_s']; inside = (t>=a)&(t<b)
    for col,clock in enumerate(('ecg1_fixed','ecg2_fixed')):
        ch = col+1; prefix = 'primary__'+clock+'__'
        peaks=arrays[prefix+'qrs_indices']; good=arrays[prefix+'qrs_morphology_ok']
        ecg=arrays[f'ecg{ch}_filtered_mv']
        axes[0,col].plot(t[inside],data[inside,ch]-np.median(data[inside,ch]),color='.75',lw=.5,label='raw mV, common median removed')
        axes[0,col].plot(t[inside],ecg[inside],lw=.8,label='filtered mV')
        for p,g in zip(peaks,good):
            axes[0,col].axvline(p/FS,color='green' if g else 'red',lw=.5,alpha=.7)
        axes[0,col].set_title(f'{clock}: QRS candidates {len(peaks)}, morphology {good.sum()}')
        snippets=[]
        for p,g in zip(peaks,good):
            if p>=150 and p+150<len(ecg):
                z=ecg[p-150:p+151]; snippets.append(z)
                axes[1,col].plot(np.arange(-150,151),z,lw=.6,alpha=.65,color='green' if g else 'red')
        axes[1,col].set_title('ECG snippets; ms relative to detector candidate')
        pairs=arrays[prefix+'full_rr_pairs']; tm=arrays[prefix+'ecg_timing_pass']
        acc=arrays[prefix+'bei1_accepted']
        axes[2,col].plot(t[inside],arrays['bei1_filtered_ohm'][inside]*1000,lw=.8)
        axes[2,col].set_title(f'BEI1 mOhm; fullRR {len(pairs)}, timing {tm.sum()}, accepted {acc.sum()}')
        for pp,accepted in zip(pairs[tm],acc[tm]):
            w=wave_array(arrays['bei1_filtered_ohm'],[pp])[0]*1000
            axes[3,col].plot(PHASE,w,lw=.65,color='green' if accepted else 'red',alpha=.7)
        axes[3,col].set_title('All ECG timing-pass BEI1; green accepted, red rejected')
        for ax in axes[:,col]:
            ax.grid(alpha=.2)
    fig.suptitle(record_id+' | primary | automatic candidates, no manual correction')
    path=PRIVATE/'review';path.mkdir(exist_ok=True)
    fig.savefig(path/(record_id+'.png'),dpi=130);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--windows',type=Path,default=HERE/'extended_windows.csv')
    parser.add_argument('--review',action='store_true')
    args=parser.parse_args()
    windows=read(args.windows);assert len(windows)==100
    assert len({key(r)+(r['variant'],) for r in windows})==100
    old_windows=review_windows()
    old_levels={key(r):r for r in read(STUDY/'pulse_levels_20261119.csv') if r['window']=='inspiration_candidate'}
    flat={key(r):r for r in read(HERE.parent/'flat_fields.csv') if r['model']=='joint_all'}
    provenance=dict(code_sha256=digest(__file__),windows_sha256=digest(args.windows),archive_sha256=ARCHIVE_SHA256,
        pulse_code_sha256=digest(STUDY/'pulse_20261119.py'),flat_fields_sha256=digest(HERE.parent/'flat_fields.csv'),
        old_windows_sha256=digest(STUDY/'inspiration_windows_20261119.csv'),numpy_version=np.__version__,scipy_version=scipy.__version__)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    output=[];base_checks=0;old_checks=0
    for k,data in iter_exports(args.archive):
        u,posture,pair,size=k;rid=f'{u}_{posture}_{pair}_{size}'
        leads=(1,2) if pair=='bilateral' else (1,)
        variants=[dict(r) for r in windows if key(r)==k];assert len(variants)==4
        old_bounds,evidence=old_windows[k]
        variants.append(dict(variant='original8',start_s=old_bounds[0] if old_bounds else '',
            stop_s=old_bounds[1] if old_bounds else '',status='original_candidate' if old_bounds else 'missing_original8',
            respiratory_evidence=evidence,manual_review_complete='not_applicable'))
        arrays=dict(time_s=np.arange(len(data))/FS)
        # Exact source arithmetic matters: int(.30*fs) changes at float rounding.
        source_fs=1/float(np.median(np.diff(arrays['time_s'])))
        ecgs={}
        for ch in (1,2):
            y,valid,_=filtered(data[:,ch],source_fs,ecg=True)
            arrays[f'ecg{ch}_filtered_mv']=y
            arrays[f'ecg{ch}_filter_usable']=valid
            ecgs[ch]=_ecg_analysis(data[:,ch],source_fs,5,None,np.array([.45,1.8]))
        for ch in leads:
            y,valid,_=filtered(data[:,ch+2],source_fs)
            arrays[f'bei{ch}_filtered_ohm']=y;arrays[f'bei{ch}_filter_usable']=valid
        metadata=dict(schema_version=1,record_id=rid,fs_hz=FS,time_origin='source_record_start',
            index_base=0,interval_convention='start_inclusive_stop_exclusive',**provenance,
            filter='original_zero_phase_Butterworth4_0.7_12Hz_no_recovery',
            qrs_source='pulse_20261119._qrs_candidates_full_record',events_are_confirmed_R_waves=False,
            physiological_validation=False,reason_counts_overlap=True,source_effective_fs_hz=source_fs,windows={})
        record_rows=[]
        for w in variants:
            variant=w['variant'];bounds=tuple(float(w[x]) for x in ('start_s','stop_s')) if w['start_s']!='' else None
            reps={clock:report(data,bounds,clock) for clock in BASES} if bounds else {}
            if bounds:
                auto_ch=int(reps['auto_selected']['ecg']['selected_channel'])
                assert reps['auto_selected']['cycles']==reps[f'ecg{auto_ch}_fixed']['cycles']
            for clock in BASES:
                common=dict(participant=u,posture=posture,pair=pair,size_mm=size,variant=variant,timing_basis=clock,
                    start_s=bounds[0] if bounds else None,stop_s=bounds[1] if bounds else None,
                    duration_s=bounds[1]-bounds[0] if bounds else None,
                    respiratory_status=w['status'],respiratory_evidence=w['respiratory_evidence'],
                    respiratory_manual_review_complete=w.get('manual_review_complete'),
                    qrs_status='automatic_candidates_ecg_morphology_screened' if bounds else 'missing_window',
                    events_are_confirmed_R_waves=False,recommended_clock='ecg2_fixed',
                    r_indices_source='pulse_20261119._qrs_candidates_full_record',
                    physiological_validation=False,fs_hz=FS,time_origin='source_record_start',
                    interval_convention='start_inclusive_stop_exclusive',phase_bins=200,
                    contrast_definition='median_cycles(mean_15_35pctRR_minus_mean_65_85pctRR)',
                    PTP_definition='max_minus_min_pointwise_median_same_cycles',
                    reason_counts_overlap=True,private_npz=f'cycles/{rid}.npz',private_json=f'cycles/{rid}.json',
                    **provenance)
                if bounds is None:
                    for ch in leads:
                        record_rows.append(dict(common,channel=f'BEI{ch}',posterior_side='right' if ch==1 else 'left',
                            pulse_status='missing_window',visual_review_status='not_targeted'))
                    continue
                rep=reps[clock];selected=int(rep['ecg']['selected_channel']) if clock=='auto_selected' else (2 if clock=='ecg2_fixed' else 1)
                peaks,good,_,ecgqc=ecgs[selected]
                np.testing.assert_array_equal(peaks,rep['ecg']['r_indices'])
                within=(peaks/FS>=bounds[0])&(peaks/FS<bounds[1])
                cycles=[c for c in rep['cycles'] if bounds[0]<=c['start_s']<c['end_s']<bounds[1]]
                pairs=np.array([(c['start_index'],c['end_index']) for c in cycles],int).reshape(-1,2)
                tm=np.array([not c['timing_reasons'] for c in cycles],bool)
                paired=np.array([c['paired_accepted'] for c in cycles],bool)
                prefix=variant+'__'+clock+'__'
                arrays.update({prefix+'qrs_indices':peaks[within],prefix+'qrs_morphology_ok':good[within],
                    prefix+'full_rr_pairs':pairs,prefix+'ecg_timing_pass':tm,prefix+'old_paired_accepted':paired})
                if not within.any():common['qrs_status']='no_candidates'
                common.update(selected_ecg=f'EMG{selected}',n_qrs_candidates_in_window=int(within.sum()),
                    n_qrs_morphology_pass_in_window=int(good[within].sum()),n_complete_rr=len(pairs),
                    n_ecg_timing_pass=int(tm.sum()),n_old_paired=int(paired.sum()),
                    ecg_selection_score=ecgqc['selection_score'],
                    ecg1_selection_score=ecgs[1][3]['selection_score'],ecg2_selection_score=ecgs[2][3]['selection_score'],
                    timing_rejected_reasons_json=json.dumps(reason_counts(cycles),sort_keys=True),
                    private_array_prefix=prefix,base16_check_status='',original_auto_check_status='')
                qrs_reasons=[]
                half=round(.12*source_fs)
                for p,g in zip(peaks[within],good[within]):
                    if g:why=[]
                    elif p<half or p+half>=len(data) or not ecgs[selected][2][p-half:p+half+1].all():
                        why=['ecg_artifact_or_filter_edge_at_QRS']
                    else:why=['qrs_template_correlation_below_0.8_or_flat']
                    qrs_reasons.append(why)
                common['qrs_rejected_reasons_json']=json.dumps(dict(Counter(x for rr in qrs_reasons for x in rr)),sort_keys=True)
                common['old_paired_other_lead']='TTRKG' if pair=='back_arm' else 'left_posterior'
                sample_inside=(arrays['time_s']>=bounds[0])&(arrays['time_s']<bounds[1])
                raw_ok,raw_qc=_raw_quality(data[:,selected],source_fs,is_ecg=True)
                common.update(source_effective_fs_hz=source_fs,
                    ecg_raw_invalid_samples_in_window=int((~raw_ok[sample_inside]).sum()),
                    ecg_filtered_finite_fraction_in_window=float(np.isfinite(arrays[f'ecg{selected}_filtered_mv'][sample_inside]).mean()),
                    ecg_filter_usable_fraction_in_window=float(arrays[f'ecg{selected}_filter_usable'][sample_inside].mean()),
                    ecg_raw_QC_whole_record_json=json.dumps(raw_qc,sort_keys=True))
                common['qrs_limitation']='no_filterable_segments_after_original_raw_QC' if common['ecg_filtered_finite_fraction_in_window']==0 else 'automatic_candidates_not_individually_manually_confirmed'
                if variant=='original8' and clock=='auto_selected':
                    assert int(paired.sum())==int(old_levels[k]['common_cycles'])
                    assert str(selected)==old_levels[k]['timing_emg']
                    old_checks+=1;common['original_auto_check_status']='exact_original_counts_and_selected_ECG'
                if variant=='original8' and clock=='ecg2_fixed' and pair=='back_arm':
                    f=flat[k];assert int(paired.sum())==int(f['strict_common_cycles'])
                    aa=amplitudes(arrays['bei1_filtered_ohm'],pairs[paired])
                    for col in ('pulse_contrast_mohm','pulse_median_wave_ptp_mohm'):
                        if f[col]:np.testing.assert_allclose(aa[col],float(f[col]),rtol=0,atol=1e-7)
                        else:assert aa[col] is None
                    assert hashlib.sha256(pairs[paired].astype('<i8').tobytes()).hexdigest()==f['cycle_set_sha256']
                    base_checks+=1;common['base16_check_status']='exact_paired_indices_counts_C_PTP'
                details=[]
                for c in cycles:
                    details.append(dict(start_index=c['start_index'],end_index=c['end_index'],timing_reasons=c['timing_reasons'],
                        old_paired_accepted=c['paired_accepted'],channels={f'BEI{ch}':c['channels'][str(ch)] for ch in leads}))
                metadata['windows'][prefix]=dict(start_s=bounds[0],stop_s=bounds[1],selected_ecg=selected,
                    respiratory_status=w['status'],qrs_source=common['r_indices_source'],qrs_status=common['qrs_status'],
                    qrs_rejection_reasons=qrs_reasons,visual_review=VISUAL.get((rid,selected),('not_targeted','')),
                    counts={x:common[x] for x in ('n_qrs_candidates_in_window','n_qrs_morphology_pass_in_window',
                                                'n_complete_rr','n_ecg_timing_pass','n_old_paired')},cycles=details)
                for ch in leads:
                    selected_mask=np.array([c['channels'][str(ch)]['accepted'] for c in cycles],bool)
                    arrays[prefix+f'bei{ch}_accepted']=selected_mask
                    pp=pairs[selected_mask];y=arrays[f'bei{ch}_filtered_ohm']
                    targeted=size==60 or (u=='U2' and posture=='lying' and pair=='back_arm' and size in (100,140))
                    visual=VISUAL.get((rid,selected),('pending_targeted_review' if targeted else 'not_targeted',''))
                    morph=[c['channels'][str(ch)]['morphology_correlation'] for c in cycles]
                    row=dict(common,channel=f'BEI{ch}',posterior_side='right' if ch==1 else 'left',
                        n_channel_accepted=len(pp),
                        n_channel_pre_morphology_eligible=sum(all(rr in ('pulse_morphology','pulse_amplitude_outlier')
                            for rr in c['channels'][str(ch)]['reasons']) for c in cycles),
                        n_channel_morphology_pass=sum(bool(t) and v is not None and v>=.6 for t,v in zip(tm,morph)),
                        channel_rejected_reasons_json=json.dumps(reason_counts(cycles,ch),sort_keys=True),
                        pulse_status='technical_individual_QC_pass_not_physiological_validation' if len(pp)>=5 else 'insufficient_individual_cycles',
                        cycle_set_sha256=hashlib.sha256(pp.astype('<i8').tobytes()).hexdigest(),
                        visual_review_status=visual[0],visual_review_note=visual[1],
                        visual_review_scope='primary_ECG_panels_and_snippets_only_no_manual_indices' if targeted else 'not_targeted',
                        external_repeat_source='cross_lead_140.csv' if rid=='U2_lying_back_arm_140' else '',
                        **amplitudes(y,pp))
                    # Every-channel timing counts are independent of the OTHER impedance.
                    row['n_timing_pass_finite_back']=sum(t and np.isfinite(y[a:b+1]).all() for t,(a,b) in zip(tm,pairs))
                    if size==60 and len(pp)>=5:
                        row.update(small_diagnostics(data,ch,y,pp,bounds,clock))
                    record_rows.append(row)
        for r in record_rows:
            if r.get('n_channel_accepted') is not None:
                two=next(x for x in record_rows if x['variant']==r['variant'] and x['channel']==r['channel'] and x['timing_basis']=='ecg2_fixed')
                one=next(x for x in record_rows if x['variant']==r['variant'] and x['channel']==r['channel'] and x['timing_basis']=='ecg1_fixed')
                r['ecg1_ge5_when_ecg2_lt5']=one['n_channel_accepted']>=5 and two['n_channel_accepted']<5
        if args.review and (size==60 or (u=='U2' and posture=='lying' and pair=='back_arm' and size in (100,140))):
            review_plot(rid,data,arrays,metadata,record_rows)
        # Atomic per-record handoff prevents readers seeing partially written NPZ.
        temp=PRIVATE/(rid+'.npz.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,**arrays)
        temp.replace(PRIVATE/(rid+'.npz'))
        (PRIVATE/(rid+'.json')).write_text(json.dumps(clean(metadata),default=json_default,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        output.extend(record_rows)
        print(rid,'private ready;',len(record_rows),'rows',flush=True)
    assert base_checks==16 and old_checks==23,(base_checks,old_checks)
    assert len(output)==510,len(output)
    columns=list(dict.fromkeys(c for r in output for c in r))
    with (HERE/'extended_cycles.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(output)
    print('PASS 16 original8 fixed-EMG2 paired exact sets/C/PTP; 23 original auto counts; 510 channel/window/clock rows',flush=True)


if __name__=='__main__':
    main()
