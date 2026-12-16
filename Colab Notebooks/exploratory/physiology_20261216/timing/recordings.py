"""Повторное чтение двух независимых сеансов. Новые файлы только под HERE."""
from pathlib import Path
import sys
import os
import hashlib
import zipfile

HERE = Path(__file__).resolve().parent
OUT = HERE / "private"
X = HERE.parents[1]
ES = X / "electrode_search_20261215"
V = X / "hidden_ct_20261215/inverse_series/transitions.csv"
SC = X.parent / "scorpion_v2"
BACK = X / "study_20261216/back"
sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
OUT.mkdir(exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(OUT/"fonts")
sys.path[:0] = [str(SC), str(ES/"holdout"), str(BACK)]

import numpy as np
from scipy import signal
# Сначала загрузить графическую библиотеку с локальным каталогом кэша.
import scorpion_qc as qc
import records as oct5
import signals as nov
os.environ["MPLCONFIGDIR"] = str(OUT/"fonts")
from signals import check, sha, read, table, write, dump, pulse

BANDS = {"main": (.7, 12), "low05": (.5, 12), "low10": (1., 12), "high20": (.7, 20)}
FS = 1000


def november_source():
    path = nov.source()
    intervals = nov.BACK/"bin_intervals_20261119.csv"
    # Ни одна ветвь не обновляет прежнюю проверку.
    old = BACK/"private/binary.json"
    if old.is_file():
        cert = read(old)
        check(cert["archive"] == nov.ARCHIVE_SHA256 and cert["intervals"] == sha(intervals)
              and cert["decoder"] == sha(SC/"inspect_scorpion_bin.py")
              and cert["code"] == sha(nov.BACK/"verify_exports_20261119.py"), "BIN certificate")
        report = cert["audit"]
    else:
        report = nov.verify(path, nov.read_intervals(intervals))
    err = report["maximum_residual_by_column"]
    check(report["status"] == "PASS" and report["columns_verified"] == 11 and
          report["matched_rows"] == 1719833 and report["exports"] == 25 and
          report["nominal_fs_hz"] == FS and max(err[c] for c in nov.HEADER[1:3]) < .005001
          and max(err[c] for c in nov.HEADER[3:5]) < 1.5e-14, "19.11 scale")
    with zipfile.ZipFile(path) as archive:
        hashes = {nov.identify(p): hashlib.sha256(archive.read(p)).hexdigest()
                  for p in archive.namelist() if p.lower().endswith(".txt")}
    check(set(hashes) == nov.expected_records(), "19.11 files")
    return path, hashes, report


def filter_bei(z, fs, band, november):
    sos = signal.butter(4, BANDS[band], btype="bandpass", fs=fs, output="sos")
    if november:
        valid, _ = pulse._raw_quality(z, fs)
        f, use = pulse._filter_segments(z, valid, fs, sos, 5, 5.)
        return np.where(use, f*1000, np.nan)
    f = qc.zero_phase(sos, z, fs, 5)
    if band == "main":
        check(np.allclose(f, qc.bei_filter(z, fs)[2], atol=1e-12, rtol=0), "05.10 filter")
    return 1000*f


def november_ecg(x, fs, frequencies):
    valid, _ = pulse._raw_quality(x, fs, is_ecg=True)
    sections = [signal.tf2sos(*signal.iirnotch(hz, 30, fs=fs)) for hz in frequencies]
    sections.append(signal.butter(4, [.5, 40], btype="bandpass", fs=fs, output="sos"))
    f, _ = pulse._filter_segments(x, valid, fs, np.vstack(sections), 3, 5.)
    peaks = [a+p for a,b in pulse._runs(np.isfinite(f))
             for p in pulse._qrs_candidates(f[a:b], fs)]
    return f, np.array(peaks, int)


def november(audit):
    path, hashes, report = november_source()
    bins, sessions, assignments, ecg, windows, levels, _ = nov.metadata()
    audit["nov"] = dict(archive=nov.ARCHIVE_SHA256, report=report,
                        files={nov.tag(k): v for k,v in hashes.items()})
    for k,data in nov.iter_exports(path):
        d = sessions[k]
        nov.linked(k, bins[k], d, assignments[k], ecg, hashes[k], data)
        bounds, grade = windows[k]
        check(grade == d["selection"] and bool(bounds) == (k in levels), "19.11 window")
        row = dict(trial=nov.tag(k), day="19.11", subject=k[0], posture=k[1], record=d["record"],
                   bei1=d["bei1"], bei2=d["bei2"], condition=grade, flags=d["flags"])
        if not bounds:
            check(d["pulse"] == "missing_window", "19.11 rejection")
            yield row, None
            continue
        r = levels[k]
        check(bounds == tuple(float(d[v]) for v in ("start_s", "stop_s")) ==
              tuple(float(r[v]) for v in ("start_s", "stop_s")), "19.11 window limits")
        a, b = [round(s*FS) for s in bounds]
        res = pulse.analyze_pulse(np.arange(len(data))/FS, data[:,1], data[:,3], data[:,4],
                    ecg2=data[:,2], interval_s=bounds, timebase_status="bin_matched_working_1000Hz",
                    return_cycles=True)
        fs = res["timebase"]["fs_hz"]
        e = res["ecg"]
        j = int(e["selected_channel"])
        check(abs(fs-FS)<1e-6 and str(j) == r["timing_emg"] == d["timing_emg"]
              and not e["events_are_confirmed_R_waves"], "19.11 clock or ECG")
        peaks = np.asarray(e["r_indices"])
        f, base = november_ecg(data[:,j], fs, (50,100,150))
        check(np.array_equal(base, peaks), "19.11 ECG reference")
        _, alt = november_ecg(data[:,j], fs, (50,))
        _, other = november_ecg(data[:,3-j], fs, (50,100,150))
        pairs = [(v["start_index"], v["end_index"]) for v in res["cycles"] if v["paired_accepted"]]
        check(len(pairs) == int(r["common_cycles"]) == int(d["cycles"]) and
              (len(pairs)>=5) == (d["pulse"]=="candidate") and
              "|".join(res["qc"]["warnings"]) == r["qc"] == d["flags"], "19.11 selection")
        nfull = int(np.sum((peaks[:-1]>=a) & (peaks[1:]<=b)))
        single = {i:[(v["start_index"], v["end_index"]) for v in res["cycles"]
                     if v["channels"][str(i)]["accepted"]] for i in [1,2]}
        yield row, dict(bounds=(a,b), pairs=pairs, single=single, full=nfull, j=j, fs=fs, ecg=f, ref=peaks,
                        other=other, alt=alt, z=data[:,3:5], prior=r, november=True)


def october(audit):
    records, binary, meta = oct5.sources()
    check(qc.PARAMS["bei_pulse_band_hz"] == [.7, 12.] and
          qc.PARAMS["bei_padding_s"] == 5 and qc.PARAMS["ecg_notch_hz"] == [50,100,150], "05.10 filter")
    sessions = {r["record"]:r for r in table(ES/"sessions/pairs.csv") if r["date"]=="2026-10-05"}
    windows = {(r["record"], r["window"]):r for r in table(ES/"holdout/windows.csv")}
    scores = {r["record"]:r for r in table(ES/"holdout/scores.csv") if r["model"]=="zero"}
    audit["oct"] = dict(binary=meta["B10"], files={})
    check(set(records)==set(sessions)==set(scores)==set(oct5.IDS), "05.10 coverage")
    for key,info in records.items():
        d = sessions[key]
        arm,z1 = oct5.arm_selection(binary, key, info)
        count, ecg1, ecg2, z2 = oct5.fields(info, (0,1,2,4))
        checks = oct5.check_bin(binary, info, count, ecg2, z2, 2)
        audit["oct"]["files"][key] = dict(sha=info["sha256"], n=len(count),
                max_err_mv=float(max(arm["max_ecg_error_mv"],checks["max_ecg_error_mv"])),
                max_err_ohm=float(max(arm["max_bei_error_ohm"],checks["max_bei_error_ohm"])))
        for tag,w in arm["windows"].items():
            ref = windows[key, tag]
            check(len(w["accepted"]) == int(ref["used"]) and len(w["cycles"]) == int(ref["full"])
                  and w["status"] == ref["status"], "05.10 prior windows")
        main = arm["windows"]["main"]
        a,b = main["start"],main["stop"]
        pairs = main["accepted"]
        check((a,b)==tuple(round(FS*float(d[m])) for m in ("start_s","stop_s")) and
              len(pairs)==int(d["cycles"])>=5 and d["participant"]=="U2" and d["timing_emg"]=="1"
              and (d["bei1"],d["bei2"])==("arms",f"teps{int(key)-10}"), "05.10 assignment")
        f, peaks, alt, _ = oct5.compare_notches(ecg1)
        check(peaks.tolist()==arm["emg1_qrs"], "05.10 ECG")
        other = qc.qrs_candidates(qc.ecg_filter(ecg2,FS)[1], FS)
        row = dict(trial="U2_"+key, day="05.10", subject="U2", posture=d["posture"], record=key,
                   bei1=d["bei1"], bei2=d["bei2"], condition=d["selection"], flags=d["flags"])
        yield row, dict(bounds=(a,b), pairs=pairs, full=len(main["cycles"]), j=1, fs=FS,
                        ecg=f, ref=peaks, other=other, alt=alt, z=np.column_stack([z1,z2]),
                        prior=scores[key], november=False)
