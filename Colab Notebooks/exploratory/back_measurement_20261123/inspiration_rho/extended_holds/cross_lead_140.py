"""Повторная привязка У2 лёжа, 140 мм, к совпадающим положительным комплексам двух ЭКГ.

Проверка одной записи после просмотра исходных сигналов. Это отдельная разметка,
исходный результат отбора ЭКГ2 сохранён. BEI не участвует в выборе комплексов.
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import flat_rho as flat
import summarize_rho as summary

KEY = ("U2", "lying", "back_arm", 140)
FS = 1000
OUT = summary.PRIVATE / HERE.name


def match_peaks(filtered, threshold=6, tolerance=35):
    peaks = []
    for y in filtered:
        scale = 1.4826 * np.median(np.abs(y - np.median(y)))
        indices, _ = signal.find_peaks(y, height=threshold * scale, prominence=threshold * scale,
                                       distance=350)
        peaks.append(indices)
    first, second = [], []
    for b in peaks[1]:
        nearby = peaks[0][np.abs(peaks[0] - b) <= tolerance]
        if len(nearby) == 1:
            first.append(nearby[0])
            second.append(b)
    return np.asarray(first, dtype=int), np.asarray(second, dtype=int)


def interval_peaks(peaks, a, b):
    return peaks[(peaks >= a) & (peaks < b)]


def review(archive):
    data = next(d for k, d in flat.iter_exports(archive) if k == KEY)
    t = np.arange(len(data)) / FS
    qrs_filter = signal.butter(3, [5, 25], fs=FS, btype="bandpass", output="sos")
    filtered = [signal.sosfiltfilt(qrs_filter, data[:, ch]) for ch in (1, 2)]
    peaks1, peaks2 = match_peaks(filtered)
    pulse_sos = signal.butter(4, [.7, 12], fs=FS, btype="bandpass", output="sos")
    valid, _ = flat._raw_quality(data[:, 3], FS)
    pulse, valid = flat._filter_segments(data[:, 3], valid, FS, pulse_sos, 5, 5)
    bounds, evidence = flat.review_windows()[KEY]
    ranges = [("original8", *bounds, "candidate_core", evidence)]
    with (HERE/"extended_windows.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if (r["participant"], r["posture"], r["pair"], int(r["size_mm"])) == KEY:
                ranges.append((r["variant"], float(r["start_s"]), float(r["stop_s"]), r["status"], r["respiratory_evidence"]))
    if len(ranges) != 5:
        raise ValueError("Ожидались исходное окно и четыре новых варианта")
    rows = []
    arrays = dict(qrs_emg2_samples=peaks2, qrs_emg1_samples=peaks1, raw_len=len(data), fs_hz=FS)
    for name, start, stop, status, evidence in ranges:
        a, b = round(start * FS), round(stop * FS)
        mask = (peaks2 >= a) & (peaks2 < b)
        local = peaks2[mask]
        matched_delays = np.abs(peaks1[mask]-local)
        variations = [np.array_equal(interval_peaks(match_peaks(filtered, level, tol)[1],a,b),local)
                      for level in (5,6,7) for tol in (25,35,45)]
        r = flat.analyze_pulse(t, data[:,1],data[:,3],data[:,4],ecg2=data[:,2],
                 r_indices=peaks2,interval_s=(start,stop),return_cycles=True,
                 timebase_status="bin_matched_working_1000Hz")
        old = flat.analyze_pulse(t, data[:,2],data[:,3],data[:,4], interval_s=(start,stop),
                 timebase_status="bin_matched_working_1000Hz")
        all_pairs = [c for c in r["cycles"] if a <= c["start_index"] < c["end_index"] < b]
        def pairs_where(condition):
            return np.array([(c["start_index"], c["end_index"]) for c in all_pairs if condition(c)],dtype=int).reshape(-1,2)
        pairs = pairs_where(lambda c:c["channels"]["1"]["accepted"])
        timing = pairs_where(lambda c:not c["timing_reasons"])
        assert len(all_pairs) == max(0, len(local)-1)
        arrays[name+"_back_pairs"],arrays[name+"_timing_pairs"] = pairs,timing
        contrast = amplitude = None
        if len(pairs)>=5:
            assert all(valid[i:j+1].all() for i,j in pairs)
            waves=np.array([np.interp(i+(j-i)*flat.PHASE,np.arange(i,j+1),pulse[i:j+1]) for i,j in pairs])
            contrast=float(1000*np.median(waves[:,flat.POS].mean(axis=1)-waves[:,flat.NEG].mean(axis=1)))
            amplitude=float(1000*np.ptp(np.median(waves,axis=0)))
        rows.append(dict(participant=KEY[0],posture=KEY[1],pair=KEY[2],size_mm=KEY[3],variant=name,
              start_s=start,stop_s=stop,respiratory_status=status,respiratory_evidence=evidence,
              n_qrs=len(local),n_rr=len(all_pairs),n_timing=len(timing),n_back=len(pairs),
              n_common=sum(c["paired_accepted"] for c in all_pairs),
              signed_contrast_mohm=contrast,ensemble_ptp_mohm=amplitude,
              median_abs_between_ecg_ms=float(np.median(matched_delays)) if len(local) else None,
              max_abs_between_ecg_ms=float(np.max(matched_delays)) if len(local) else None,
              threshold_tolerance_variants_matching=sum(variations),n_variants=9,
              selected_morphology_ecg=r["ecg"]["selected_channel"],
              old_emg2_n_candidates_whole=old["ecg"]["n_candidates"],
              old_emg2_timing_pass=old["qc"]["n_timing_pass_cycles"],
              old_emg2_back_accepted=old["channels"]["1"]["n_accepted_cycles"],
              back_cycle_sha256=hashlib.sha256(pairs.astype("<i8").tobytes()).hexdigest(),
              detection="posthoc_two_lead_confirmation_positive_QRS_window_checked",
              archive_sha256=flat.ARCHIVE_SHA256,source_code_sha256=flat.sha(__file__),
              windows_sha256=flat.sha(HERE/"extended_windows.csv")))
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/"cross_lead_140.npz",**arrays)
    flat.write(HERE/"cross_lead_140.csv",rows)
    for row in rows:
        print(row["variant"],row["start_s"],row["stop_s"],row["n_qrs"],row["n_rr"],row["n_back"],
              row["signed_contrast_mohm"],row["threshold_tolerance_variants_matching"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    review(parser.parse_args().archive)

