"""Replay the two U1 November 100 mm original8 windows. No CT or FEM inputs."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "back_measurement_20261123"
sys.path.insert(0, str(STUDY / "small_arrays"))
import recover_pulse as rec
from pulse_20261119 import _ecg_analysis, _filter_segments, _raw_quality

PRIVATE = rec.ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory" / STUDY.name
FS = rec.FS
PCT = rec.PHASE * 100
BANDS = ((.7, 12), (.5, 12), (1., 12), (.7, 20))
CONTRASTS = ((14, 1), (14, 11), (14, 21), (1, 21))
WINDOW = "inspiration_candidate"


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def stats(prefix, values):
    lo, q1, median, q3, hi = np.percentile(values, [0, 25, 50, 75, 100])
    return {f"{prefix}_{name}": v for name, v in zip(("min", "q25", "median", "q75", "max"),
                                                     (lo, q1, median, q3, hi))}


def clock_from_txt(data, channel, start, stop, masks):
    peaks, good, usable, _ = _ecg_analysis(data[:, channel], FS, 5., None, (.45, 1.8))
    inside = (peaks >= start) & (peaks < stop)
    peaks, good = peaks[inside], good[inside]
    all_pairs = np.column_stack((peaks[:-1], peaks[1:]))
    passed = good[:-1] & good[1:] & np.array([450 <= b-a <= 1800 and usable[a:b+1].all() for a, b in all_pairs])
    prefix = f"original8__ecg{channel}_fixed__"
    for suffix, value in (("qrs_indices", peaks), ("qrs_morphology_ok", good),
                          ("full_rr_pairs", all_pairs), ("ecg_timing_pass", passed)):
        np.testing.assert_array_equal(value, masks[prefix + suffix])
    return peaks, good, all_pairs[passed]


def match_events(source, other):
    # Match the electrical complexes without fitting a lag. The original
    # detector has a 300 ms refractory interval, so ±40 ms windows are disjoint.
    mapping = {}
    for p in source:
        hits = other[np.abs(other - p) <= 40]
        if len(hits) == 1:
            mapping[p] = hits[0]
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Ambiguous ECG event assignment")
    return mapping


def timing_diagnostics(pose, data, masks, start, stop, clocks, output):
    p2, g2, primary = clocks[2]
    p1, g1, alt = clocks[1]
    ref = np.unique(primary)
    all_matches = match_events(p2, p1)
    delay = np.array([all_matches[p]-p for p in ref if p in all_matches])
    summary = dict(posture=pose, start_s=start/FS, stop_s=stop/FS, record_samples=len(data),
                   ecg2_candidates=len(p2), ecg2_morphology_pass=sum(g2), ecg2_full_rr=len(p2)-1,
                   ecg2_accepted_rr=len(primary), ecg1_candidates=len(p1), ecg1_morphology_pass=sum(g1),
                   ecg1_full_rr=len(p1)-1, ecg1_accepted_rr=len(alt), all_candidate_matches=len(all_matches),
                   ecg2_frozen_endpoints=len(ref), matched_frozen_endpoints=len(delay),
                   matched_frozen_within_5ms=sum(abs(delay) <= 5),
                   **stats("matched_ecg1_minus_ecg2_ms", delay), **stats("rr_ms", np.diff(primary).ravel()))
    local2 = {}
    for channel, (peaks, good, accepted) in clocks.items():
        other = clocks[3-channel][0]
        matches = match_events(peaks, other)
        raw = data[:, channel]
        filtered = masks[f"ecg{channel}_filtered_mv"]
        smooth = np.convolve(raw, np.ones(5)/5, mode="same")
        for p, ok in zip(peaks, good):
            # Independent local readout of the raw lead: 5 ms centred mean,
            # baseline from the preceding 90..50 ms, extremum within ±30 ms.
            baseline = np.median(smooth[p-90:p-50])
            local = p-30 + np.argmax(abs(smooth[p-30:p+31]-baseline))
            if channel == 2:
                local2[p] = local
            output["events"].append(dict(posture=pose, channel=f"EMG{channel}", index0=p, time_s=p/FS,
                morphology_ok=ok, used_rr_endpoint=bool(np.any(accepted==p)),
                other_index0=matches.get(p), other_minus_this_ms=matches[p]-p if p in matches else None,
                raw_local_extremum_index0=local, local_extremum_minus_mark_ms=local-p,
                raw_local_signed_mv=smooth[local]-baseline, filtered_mv=filtered[p],
                filtered_minus_pre_qrs_mv=filtered[p]-np.median(filtered[p-90:p-50])))
        for name, col in (("EMG"+str(channel), channel), ("BEI"+str(channel), channel+2)):
            x = data[start:stop, col]
            _, qc = _raw_quality(x, FS, is_ecg=col<=2)
            summary[name+"_step_outliers"] = qc["step_outlier_samples"]
            summary[name+"_constant_run_samples"] = qc["constant_run_samples"]
            f, power = signal.welch(x, fs=FS, nperseg=FS)
            rms = np.sqrt(np.sum(power[(f >= 48) & (f <= 52)]) * (f[1]-f[0]))
            summary[name+("_48_52Hz_rms_mv" if col<=2 else "_48_52Hz_rms_mohm")] = rms if col<=2 else 1000*rms
            if col > 2:
                # Sign = even COUNT minus odd COUNT; cancel slow changes using differences.
                summary[name+"_even_minus_odd_mohm"] = 1000*np.median(np.diff(x)*(1-2*(data[start+1:stop,0]%2)))
    alt_set = set(map(tuple, alt))
    variants = {"EMG2_frozen": primary,
                "EMG2_raw_local_extrema": np.array([(local2[a],local2[b]) for a,b in primary])}
    both2, both1, mapped = [], [], []
    for a,b in primary:
        if a not in all_matches or b not in all_matches:
            continue
        mapped_pair = (all_matches[a], all_matches[b])
        mapped.append(mapped_pair)
        if mapped_pair in alt_set:
            both2.append((a,b))
            both1.append(mapped_pair)
        for phase in (1, 11, 14, 21):
            f = phase/100
            dt = (1-f)*(mapped_pair[0]-a) + f*(mapped_pair[1]-b)
            output["timing"].append(dict(posture=pose, rr_start_index0=a, rr_end_index0=b, phase_pct=phase,
                emg1_start_index0=mapped_pair[0], emg1_end_index0=mapped_pair[1], emg1_pass=mapped_pair in alt_set,
                emg1_minus_emg2_ms=dt, emg1_minus_emg2_pct_rr=100*dt/(b-a)))
    if len(mapped) == len(primary):
        variants["EMG1_same_beats_all_marks"] = np.asarray(mapped)
    if both1:
        variants["EMG1_common_accepted"] = np.asarray(both1)
        variants["EMG2_common_accepted"] = np.asarray(both2)
    # Sensitivity only: bridge a rejected internal candidate when BOTH ECG
    # leads support the boundary beats and neither accepts an intervening QRS.
    bridges = []
    for a,b in zip(primary[:-1,1], primary[1:,0]):
        if not (450 <= b-a <= 1800 and a in all_matches and b in all_matches):
            continue
        x,y = all_matches[a],all_matches[b]
        if np.any((p2>a)&(p2<b)&g2) or np.any((p1>x)&(p1<y)&g1):
            continue
        if masks["ecg2_filter_usable"][a:b+1].all() and masks["ecg1_filter_usable"][x:y+1].all():
            bridges.append((a,b))
    if bridges:
        variants["EMG2_diagnostic_with_gap_bridge"] = np.array(sorted([*map(tuple,primary), *bridges]))
    summary["diagnostic_bridged_intervals"] = len(bridges)
    summary["same_beats_matched_rr"] = len(mapped)
    summary["common_accepted_rr"] = len(both1)
    return variants, summary


def impedance_filter(raw, band):
    if band == BANDS[0]:
        return rec.filtered(raw, "primary")
    sos = signal.butter(4, band, fs=FS, btype="bandpass", output="sos")
    x = rec.centred(raw)
    return signal.sosfiltfilt(sos, x-np.median(x), padlen=min(5*FS, len(x)-1))


def contrast_rows(waves, pairs, context, output):
    med = np.median(waves, axis=0)
    for a,b in CONTRASTS:
        deltas = waves[:,2*b] - waves[:,2*a]
        main = med[2*b]-med[2*a]
        loo = []
        for i in range(len(pairs)):
            rest = np.delete(waves, i, axis=0)
            if len(rest):
                loo.append(np.median(rest[:,2*b])-np.median(rest[:,2*a]))
        output["contrasts"].append(dict(**context, n=len(pairs), from_pct=a, to_pct=b,
            difference_of_medians_mohm=main, median_cycle_delta_mohm=np.median(deltas),
            n_negative=sum(deltas<0), n_zero=sum(deltas==0), n_positive=sum(deltas>0),
            **stats("cycle_delta_mohm", deltas), loo_min_mohm=min(loo) if loo else None,
            loo_max_mohm=max(loo) if loo else None))
    for (a,b), w in zip(pairs, waves):
        dev = w-w[28]
        i = np.argmax(abs(dev))
        output["cycles"].append(dict(**context, rr_start_index0=a, rr_end_index0=b, rr_ms=b-a,
            max_abs_from14_pct=PCT[i], max_abs_from14_ms=(b-a)*i/200, signed_extreme_mohm=dev[i],
            minimum_pct=PCT[np.argmin(w)], maximum_pct=PCT[np.argmax(w)],
            **{f"delta_{x}_to_{y}_mohm":w[2*y]-w[2*x] for x,y in CONTRASTS}))
    return med


def analyze(data, key, paired_index, audit, output):
    _, pose, _, size = key
    row = paired_index[pose]
    start, stop = (round(float(row[k])*FS) for k in ("start_s", "stop_s"))
    expected_bounds = (30000,38000) if pose=="seated" else (20000,28000)
    if (start,stop) != expected_bounds:
        raise ValueError("Original window changed")
    rid = row["record_id"]
    path = PRIVATE / "ttrkg_transfer" / row["npz_filename"]
    if rec.sha(path) != row["npz_sha256"] or row["archive_sha256"] != rec.ARCHIVE_SHA256:
        raise ValueError("Source provenance mismatch")
    mask_path = PRIVATE / "inspiration_rho/extended_holds/cycles" / (rid+".npz")
    with np.load(path,allow_pickle=False) as saved, np.load(mask_path,allow_pickle=False) as masks:
        np.testing.assert_array_equal(saved["phase_rr"],rec.PHASE)
        np.testing.assert_array_equal(saved["channel"],["BEI1","BEI2"])
        if str(saved["unit"]) != "mOhm" or row["timing_emg"] != "EMG2":
            raise ValueError("Unexpected units or timing lead")
        archived = saved["median_mohm"]
        clocks = {i:clock_from_txt(data,i,start,stop,masks) for i in (1,2)}
        variants, summary = timing_diagnostics(pose,data,masks,start,stop,clocks,output)
        pairs = variants["EMG2_frozen"]
        original,_ = rec.timing(data,key,audit)
        np.testing.assert_array_equal(pairs,original[(original[:,0]>=start)&(original[:,1]<stop)])
        if rec.cycle_hash(pairs) != row["cycle_set_sha256"] or len(pairs) != int(row["N"]):
            raise ValueError("Accepted RR set differs from saved paired ensemble")
        summary.update(cycle_sha256=rec.cycle_hash(pairs), archive_sha256=rec.ARCHIVE_SHA256,
                       ensemble_npz_sha256=rec.sha(path), masks_npz_sha256=rec.sha(mask_path))
        strict = masks["original8__ecg2_fixed__full_rr_pairs"][masks["original8__ecg2_fixed__old_paired_accepted"]]
        np.testing.assert_array_equal(strict, pairs)
        summary["saved_old_paired_rr"] = len(strict)
        output["rr"].extend(dict(posture=pose, record_id=rid, rr_start_index0=a, rr_end_index0=b,
                                 rr_ms=b-a, cycle_set_sha256=rec.cycle_hash(pairs)) for a,b in pairs)
        wave_columns = {}
        # extended_cycles used this arithmetic for its full-record ECG export.
        # rec.timing and the BEI ensemble above use the nominal 1000 Hz.
        archive_fs = 1/float(np.median(np.diff(np.arange(len(data))/FS)))
        for ch in (1,2):
            valid, _ = _raw_quality(data[:,ch],archive_fs,is_ecg=True)
            notches = [signal.tf2sos(*signal.iirnotch(h,30,fs=archive_fs)) for h in (50,100,150)]
            sos = np.vstack(notches+[signal.butter(4,(.5,40),fs=archive_fs,btype="bandpass",output="sos")])
            ecg,usable = _filter_segments(data[:,ch],valid,archive_fs,sos,3,5)
            np.testing.assert_allclose(ecg,masks[f"ecg{ch}_filtered_mv"],atol=1e-10,rtol=0,equal_nan=True)
            np.testing.assert_array_equal(usable,masks[f"ecg{ch}_filter_usable"])
            for label,x in (("raw",data[:,ch]),("filtered",ecg)):
                # rec.stack scales by 1000 for impedance. ECG is already in mV.
                wave_columns[f"EMG{ch}_{label}_mv"] = np.median(rec.stack(x,pairs)/1000,axis=0)
            for band in BANDS:
                filtered = impedance_filter(data[:,ch+2],band)
                for clock,chosen in variants.items():
                    if clock != "EMG2_frozen" and band != BANDS[0]:
                        continue
                    context=dict(posture=pose,channel=f"BEI{ch}",clock=clock,band_hz=f"{band[0]:g}-{band[1]:g}")
                    waves = rec.stack(filtered,chosen)
                    med = contrast_rows(waves,chosen,context,output)
                    if clock=="EMG2_frozen" and band==BANDS[0]:
                        err = np.max(abs(med-archived[ch-1]))
                        np.testing.assert_allclose(med,archived[ch-1],atol=1e-8,rtol=0)
                        for k,q in (("q25_mohm",.25),("q75_mohm",.75)):
                            np.testing.assert_allclose(np.quantile(waves,q,axis=0),saved[k][ch-1],atol=1e-8,rtol=0)
                        wave_columns[f"BEI{ch}_primary_mohm"] = med
                        summary[f"BEI{ch}_max_replay_difference_mohm"] = err
                        summary[f"BEI{ch}_peak_deviation_from14_pct"] = PCT[np.argmax(abs(med-med[28]))]
                        summary[f"BEI{ch}_slope_at21_mohm_per_pct_rr"] = med[43]-med[41]
        for i,pct in enumerate(PCT):
            output["waves"].append(dict(posture=pose,phase_pct=pct,**{k:v[i] for k,v in wave_columns.items()}))
        output["summary"].append(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    args = parser.parse_args()
    rows = rec.load_csv(STUDY/"ttrkg_transfer/paired_arm_waves.csv")
    paired_index = {r["posture"]:r for r in rows if (r["participant"],r["pair"])==("U1","back_arm")
                    and int(r["size_mm"])==100 and r["window"]==WINDOW}
    audit = {}
    for r in rec.load_csv(STUDY/"ecg_assignment_20261119.csv"):
        if r["row_type"]=="record":
            audit.setdefault(rec.condition(r),{})[int(r["channel"])]=r
    output = {k:[] for k in ("rr","events","timing","cycles","summary","contrasts","waves")}
    for key,data in rec.iter_exports(args.archive):
        if key[0]=="U1" and key[2:]==("back_arm",100):
            analyze(data,key,paired_index,audit,output)
    if {r["posture"] for r in output["summary"]} != {"seated","lying"}:
        raise ValueError("Two posture windows are required")
    for k,rows in output.items():
        suffix=".csv" if k in ("summary","contrasts") else ".local.csv"
        write("ecg_"+k+suffix,rows)
    print("Both original RR sets, both channels' medians and quartiles verified.")


if __name__=="__main__":
    main()
