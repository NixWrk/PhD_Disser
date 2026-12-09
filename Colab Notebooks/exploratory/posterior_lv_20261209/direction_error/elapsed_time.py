"""Compare percentage of electrical RR with actual elapsed time after electrical QRS.

Use the four original CT instants, including 14% of the first CT RR as anchor.
All samples stay inside each measured electrical beat; no time wrapping or
adjustment to match the test volumes. Run after ecg_timing.py.
"""
import argparse
from pathlib import Path

import numpy as np

from phase_direction import BASE, HERE, phase, reference, write_table
from phase_offsets import voltage_curve
from ecg_timing import rec
from phase_clocks import sample_impedance_phases


def delay_test(filtered, pairs, offsets, set_id, clock, probe_rows, lead_mark_span_ms):
    """Translate all four sampling instants together on the continuous raw timeline."""
    shifts = np.arange(-100,101)
    rr = np.diff(pairs).ravel()
    relative = offsets[:,:,None]+shifts[None,None,:]
    samples = np.interp(pairs[:,0,None,None]+relative,np.arange(len(filtered)),filtered)
    med = 1000*np.median(samples,axis=0)
    dz = med[1:]-med[0]
    before_after = np.any((relative<0) | (relative>=rr[:,None,None]),axis=(0,1))
    y,x = voltage_curve(probe_rows,set_id)
    dh = np.interp(dz,y,x,left=np.nan,right=np.nan)
    inside = np.isfinite(dh)
    decreasing = np.all(np.diff(dh,axis=0)<0,axis=0)
    # CT decreases on both held-out intervals. This is a feasibility scan
    # against the holdout, never the estimate of an instrument delay.
    lead_range = abs(shifts)<=lead_mark_span_ms
    result = dict(set_id=set_id,clock=clock,scan_min_ms=shifts[0],scan_max_ms=shifts[-1],
                  max_abs_ecg_lead_difference_ms=lead_mark_span_ms,
                  dz21_min_within_lead_span_mohm=dz[2,lead_range].min(),
                  dz21_max_within_lead_span_mohm=dz[2,lead_range].max(),
                  n_shifts_all_roots_and_directions=int(sum(decreasing)))
    for label,valid in (("phase21_in_range",inside[2]),
                        ("all_roots_and_directions",decreasing),
                        ("same_rr_all_roots_and_directions",decreasing & ~before_after)):
        candidates = np.flatnonzero(valid)
        i = min(candidates,key=lambda j:(abs(shifts[j]),shifts[j])) if len(candidates) else None
        result[label+"_nearest_shift_ms"] = shifts[i] if i is not None else None
        result[label+"_crosses_rr_boundary"] = bool(before_after[i]) if i is not None else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    train,test = phase.load_ct()
    mapping = phase.fit_map(train)
    frames = [train[0],*test]
    fraction = reference(frames,"phase_percent")/100
    rr_ct_ms = reference(frames,"rr_interval_ms")
    truth = reference(frames,"LV_volume_mL")-mapping.lv0
    signals = {s.posture:s for s in phase.november_signals() if s.size==100}
    cycles = phase.table(HERE/"ecg_rr.local.csv")
    qc = {r["posture"]:r for r in phase.table(HERE/"ecg_summary.csv")}
    params = {r["set_id"]:float(r["kv_mohm_per_ml"]) for r in phase.table(BASE/"matched_sensitivity.csv")}
    probes = phase.table(BASE/"range10_probes.csv")
    out, outcomes, landmarks, early_waves, delay_limits = [], [], [], [], []
    seen = set()
    if rec.FS != 1000:
        raise ValueError("This protocol uses one millisecond per sample")
    for (subject,pose,pair,size),data in rec.iter_exports(args.archive):
        if (subject,pair,size) != ("U1","back_arm",100):
            continue
        if pose in seen:
            raise ValueError(f"Duplicated recording {pose}")
        seen.add(pose)
        input_rows = [r for r in cycles if r["posture"]==pose]
        pairs = np.array([(int(r["rr_start_index0"]),int(r["rr_end_index0"])) for r in input_rows])
        assert {rec.cycle_hash(pairs)}=={r["cycle_set_sha256"] for r in input_rows}
        assert len(pairs)==signals[pose].n
        rr = np.diff(pairs).ravel()
        times = np.arange(len(data))
        for ch, col, ensemble in (("arm",4,signals[pose].arm),("back",3,signals[pose].rear)):
            filtered = rec.filtered(data[:,col],"primary")
            waves = rec.stack(filtered,pairs)
            np.testing.assert_allclose(np.median(waves,axis=0),ensemble,atol=1e-8,rtol=0)
            for label, fn in (("maximum",np.argmax),("minimum",np.argmin)):
                peak_pct = fn(waves,axis=1)*.5
                peak_ms = rr*peak_pct/100
                landmarks.append(dict(posture=pose,channel=ch,landmark=label,n=len(rr),
                                      median_pct=np.median(peak_pct),min_pct=min(peak_pct),max_pct=max(peak_pct),
                                      median_ms=np.median(peak_ms),min_ms=min(peak_ms),max_ms=max(peak_ms)))
            for method in ("percent_rr","ms_from_qrs"):
                offsets, samples_ohm = sample_impedance_phases(filtered, pairs, rec.FS, fraction, rr_ct_ms, method)
                samples = 1000*samples_ohm
                med = np.median(samples,axis=0)
                dz = med-med[0]
                if method=="percent_rr":
                    np.testing.assert_allclose(med,ensemble[phase.SAMPLE_BINS],rtol=0,atol=1e-9)
                elif ch=="arm":
                    ms = np.arange(0,402,2)
                    if ms[-1] >= rr.min():
                        raise ValueError("Elapsed-time preview exceeds the shortest accepted RR")
                    values = 1000*np.interp(pairs[:,:1]+ms,times,filtered)-med[0]
                    q25,q50,q75 = np.quantile(values,[.25,.5,.75],axis=0)
                    early_waves.extend(dict(posture=pose,ms_from_qrs=t,q25_mohm=a,median_mohm=b,q75_mohm=c)
                                       for t,a,b,c in zip(ms,q25,q50,q75))
                for i,j in ((0,1),(0,2),(0,3),(1,2),(2,3),(1,3)):
                    individual = samples[:,j]-samples[:,i]
                    out.append(dict(posture=pose,channel=ch,clock=method,n_beats=len(rr),
                                    from_cycle=int(i!=0),from_pct=phase.SAMPLE[i],to_cycle=1,to_pct=phase.SAMPLE[j],
                                    from_ms_median=np.median(offsets[:,i]),to_ms_median=np.median(offsets[:,j]),
                                    delta_mohm=dz[j]-dz[i],median_individual_mohm=np.median(individual),
                                    n_positive=int(sum(individual>0)),n_negative=int(sum(individual<0))))
                if ch=="arm":
                    for role in ("ref","h1p5"):
                        name=pose+"_"+role
                        lead_span = max(abs(float(qc[pose]["matched_ecg1_minus_ecg2_ms_"+k])) for k in ("min","max"))
                        delay_limits.append(delay_test(filtered,pairs,offsets,name,method,probes,lead_span))
                        y,x = voltage_curve(probes,name)
                        lv = mapping.slope*np.interp(dz[1:],y,x,left=np.nan,right=np.nan)
                        nonmissing = np.isfinite(lv)
                        exact = float(np.sqrt(np.mean((lv-truth[1:])**2))) if nonmissing.all() else None
                        linear = mapping.slope*dz[1:]/params[name]
                        outcomes.append(dict(set_id=name,clock=method,n_feasible=int(sum(nonmissing)),
                                             within_range_10pct_rmse_ml=exact,
                                             linear_rmse_ml=np.sqrt(np.mean((linear-truth[1:])**2)),
                                             linear_n_signs_match_of_two=int(sum(np.sign(np.diff(linear))==np.sign(np.diff(truth[1:])))),
                                             **{f"bounded_lv_{k}_ml":z if np.isfinite(z) else None for k,z in zip(phase.TEST,lv)}))
    if seen!=set(signals):
        raise ValueError("Missing either the seated or recumbent recording")
    write_table("clock_contrasts.csv",out,args.check)
    write_table("clock_lv_errors.csv",outcomes,args.check)
    write_table("clock_landmarks.csv",landmarks,args.check)
    write_table("clock_wave_early.local.csv",early_waves,args.check)
    write_table("delay_feasibility.csv",delay_limits,args.check)
    print("Elapsed-time and RR-fraction predictions use the same frozen beats, with all four samples in every beat.")


if __name__=="__main__":
    main()
