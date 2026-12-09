"""Observed right-back minus arm timing, on archived original8 EMG2 cycles."""

import argparse
from pathlib import Path

import numpy as np

import ecg_timing as ecg


SIZES = (100, 140, 200)
BANDS = ((.7, 12), (1., 12))
MAX_LAG = 150  # samples at nominal 1000 Hz
WINDOWS = (("maximum", 0, 35), ("minimum", 20, 75),
           ("correlation", 0, 100), ("correlation", 0, 50))


def lag_measure(arm, back, method, lo_pct, hi_pct):
    """Same-beat samples; positive lag compares back at a later time."""
    n = len(arm)
    lo = (lo_pct*n + 99)//100
    hi = min(hi_pct*n//100, n-1)
    if method != "correlation":
        extremum = np.argmax if method == "maximum" else np.argmin
        a = lo + int(extremum(arm[lo:hi+1]))
        b = lo + int(extremum(back[lo:hi+1]))
        return dict(lag_ms=b-a, arm_time_ms=a, back_time_ms=b,
                    at_boundary=a in (lo, hi) or b in (lo, hi))

    # Fix the number of paired samples for every candidate lag. Both
    # leads stay inside this beat and the stated window, without wrapping.
    start, stop = lo + MAX_LAG//2, hi + 1 - MAX_LAG//2
    if stop-start < 2:
        raise ValueError("Too few samples for the fixed correlation window")
    lags = np.arange(-MAX_LAG, MAX_LAG+1)
    r = np.empty(len(lags))
    for i, lag in enumerate(lags):
        x0 = start - lag//2
        y0 = x0 + lag
        x = arm[x0:x0+stop-start]
        y = back[y0:y0+stop-start]
        x = x - x.mean()
        y = y - y.mean()
        norm = np.linalg.norm(x)*np.linalg.norm(y)
        if norm == 0:
            raise ValueError("Constant signal in a correlation window")
        r[i] = (x @ y)/norm
    k = int(np.argmax(r))  # signed Pearson r, no inversion or absolute value
    return dict(lag_ms=int(lags[k]), at_boundary=abs(lags[k]) == MAX_LAG,
                r_zero=r[MAX_LAG], r_peak=r[k], n_corr_samples=stop-start)


def read_pairs(data, source):
    rid = source["record_id"]
    path = ecg.PRIVATE/"inspiration_rho/extended_holds/cycles"/(rid+".npz")
    lo, hi = (round(float(source[k])*ecg.FS) for k in ("start_s", "stop_s"))
    with np.load(path, allow_pickle=False) as masks:
        _, _, pairs = ecg.clock_from_txt(data, 2, lo, hi, masks)
        candidates = len(masks["original8__ecg2_fixed__full_rr_pairs"])
    if (source["timing_emg"] != "EMG2" or source["timing_qc"] != "pass_ecg_only"
            or ecg.rec.cycle_hash(pairs) != source["cycle_set_sha256"]
            or len(pairs) != int(source["N"])):
        raise ValueError(f"{rid}: frozen cycles differ from paired source")
    return pairs, candidates


def summarize(rows, baseline):
    lag = np.array([r["lag_ms"] for r in rows])
    diff = lag - np.array([baseline[r["rr_start_index0"]] for r in rows])
    lo, q1, med, q3, hi = np.percentile(lag, [0,25,50,75,100])
    summary = dict(n_rr=len(rows), lag_min_ms=lo, lag_q25_ms=q1, lag_median_ms=med,
                   lag_q75_ms=q3, lag_max_ms=hi, n_back_later=int(sum(lag>0)),
                   n_equal=int(sum(lag==0)), n_back_earlier=int(sum(lag<0)),
                   n_at_boundary=sum(int(r["at_boundary"]) for r in rows),
                   paired_shift_min_ms=diff.min(), paired_shift_median_ms=np.median(diff),
                   paired_shift_max_ms=diff.max(),
                   n_sign_changed_vs_primary=sum(np.sign(lag)!=np.sign(lag-diff)))
    for field in ("arm_time_ms","back_time_ms","r_zero","r_peak"):
        if field in rows[0]:
            summary[field+"_median"] = np.median([r[field] for r in rows])
    return summary


def analyze(data, source, whole, beats, summaries):
    pairs, candidates = read_pairs(data, source)
    saved_path = ecg.PRIVATE/"ttrkg_transfer"/source["npz_filename"]
    if (ecg.rec.sha(saved_path) != source["npz_sha256"]
            or source["archive_sha256"] != ecg.rec.ARCHIVE_SHA256
            or (source["arm_channel"],source["back_channel"]) != ("BEI2","BEI1")
            or int(source["fs_hz"]) != 1000):
        raise ValueError("Unexpected source, lead assignment or timebase")
    with np.load(saved_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["channel"], ["BEI1","BEI2"])
        if str(saved["unit"]) != "mOhm":
            raise ValueError("Unexpected reference waveform units")
        medians = saved["median_mohm"]
    qc = {k:source[k] for k in ("start_s","stop_s","respiratory_status","half_comparison_qc",
                                "back_half_shape_r","arm_half_shape_r","early_N","late_N",
                                "cycle_set_sha256","timebase_qc")}
    qc["n_complete_rr"] = candidates
    for lead in ("back", "arm"):
        for field in ("source_status","source_waveform_status","source_heldout_shape_r"):
            qc["whole_"+lead+"_"+field] = whole[lead+"_"+field]
    primary = {}
    for band in BANDS:
        back, arm = (ecg.impedance_filter(data[:,col], band) for col in (3,4))
        if band == BANDS[0]:
            for idx, z in enumerate((back,arm)):
                np.testing.assert_allclose(np.median(ecg.rec.stack(z,pairs),axis=0),
                                           medians[idx],rtol=0,atol=1e-8)
        for method, lo, hi in WINDOWS:
            context = {k:source[k] for k in ("record_id","posture","size_mm")}
            context.update(window=source["window"], band_hz=f"{band[0]:g}-{band[1]:g}",
                           method=method, from_pct=lo, to_pct=hi)
            rows = []
            for a,b in pairs:
                measure = lag_measure(arm[a:b],back[a:b],method,lo,hi)
                rows.append(dict(**context, rr_start_index0=a, rr_end_index0=b, rr_ms=b-a,
                                 **measure))
            if band == BANDS[0] and method not in primary:
                primary[method] = {r["rr_start_index0"]:r["lag_ms"] for r in rows}
            beats.extend(rows)
            summaries.append(dict(**context, **summarize(rows,primary[method]), **qc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    sources = ecg.rec.load_csv(ecg.STUDY/"ttrkg_transfer/paired_arm_waves.csv")
    by_key = {(r["posture"],int(r["size_mm"]),r["window"]):r for r in sources
              if (r["participant"], r["pair"]) == ("U1", "back_arm")}
    beats, summaries = [], []
    for (participant, pose, pair, size),data in ecg.rec.iter_exports(args.archive):
        if (participant,pair) == ("U1","back_arm") and size in SIZES:
            analyze(data, by_key[pose,size,ecg.WINDOW], by_key[pose,size,"whole"],
                    beats, summaries)
    if len(summaries) != 2*len(SIZES)*len(BANDS)*len(WINDOWS):
        raise ValueError("Incomplete paired series")
    ecg.write("lead_timing_beats.local.csv", beats)
    ecg.write("lead_timing_summary.csv", summaries)


if __name__ == "__main__":
    main()
