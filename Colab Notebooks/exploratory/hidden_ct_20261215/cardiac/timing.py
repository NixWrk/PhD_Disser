"""СКТ2.1: temporal metadata audit, omission diagnostics and selection sensitivity."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from intervals import validate
from phases import HERE, PRIVATE, STATUS, js, read, require, sha, timeline, write


def crosscheck():
    src = js(PRIVATE / "sources.json")
    files = {k: Path(src[k]["path"]) for k in ("timing", "conversion")}
    require(all(sha(f) == src[k]["sha256"] for k, f in files.items()), "Timing input drift")
    time = timeline(files)
    subject = time[0][2]["subject"]
    base = files["timing"].parent
    files.update(gating=base / "cardiac_gating_source_data.csv",
                 metadata=base / "cardiac_dicom_metadata_by_subject.csv",
                 summary=base / "rr_and_subtraction_summary.json")
    (case,) = [t for t in js(files["summary"])["subjects"] if t["subject"] == subject]
    (met,) = [t for t in read(files["metadata"]) if t["subject"] == subject]
    require(met["digital_waveform_sequence_available"] == "False", "Recheck ECG status")
    rot = case["center_view_angle_cross_check"]
    rev = float(rot["revolution_time_ms"])
    # Gating export is one-based, unlike chamber_volumes_by_rr.csv.
    gates = {int(t["cycle_index"]): t for t in read(files["gating"]) if t["subject"] == subject}
    require(set(gates) == {1, 2}, "Two intervals expected")
    result = []
    for rr in (1, 2):
        gate = gates[rr]
        require(gate["source_tag"] == "GE RpeakTimeStamps (0049,100C)", "Trigger source")
        seq = [(stamp, t) for stamp, ph, t in time if stamp["rr"] == rr]
        elapsed = np.array([s["t_ms"] for s, t in seq])
        angle = np.array([float(t["temporal_center_view_angle_degrees"]) for s,t in seq])*rev/360
        local = angle-elapsed
        local -= np.median(local)
        for i, (s,t) in enumerate(seq):
            np.testing.assert_allclose([s["rr_ms"], s["resolution_ms"], float(t["rpeak_start_s"]),
                float(t["rpeak_end_s"])], [float(gate["rr_interval_ms"]),
                1000*float(met["ge_temporal_resolution_s"]), float(gate["rpeak_start_s"]),
                float(gate["rpeak_end_s"])], rtol=0, atol=1e-7)
            recorded = angle[i]-float(t["derived_time_from_R0_ms"])-rot["median_constant_offset_ms"]
            dt = elapsed[i] - elapsed[i-1] if i else None
            da = angle[i] - angle[i-1] if i else None
            result.append(dict(**s, revolution_ms=rev, angle_minus_nominal_ms=local[i],
                published_offset_residual_ms=recorded,
                prev_interval_ms=dt, prev_angle_interval_ms=da,
                prev_angle_minus_nominal_ms=da-dt if i else None,
                rectangular_overlap_ms=max(0., s["resolution_ms"]-dt) if i else None,
                crosses_R_in_rectangular_scenario=int(s["t_ms"] < s["resolution_ms"]/2 or
                                    s["rr_ms"]-s["t_ms"] < s["resolution_ms"]/2),
                waveform=met["digital_waveform_sequence_available"], status=STATUS))
    np.testing.assert_allclose(max(abs(r["published_offset_residual_ms"]) for r in result),
                               float(met["center_view_angle_max_residual_ms"]), rtol=0, atol=1e-7)
    write("timing.csv", result)
    return files


def omit(seq):
    validate(seq)
    results = []
    for a,b,c in zip(seq,seq[1:],seq[2:]):
        x, y, z = [float(i["t_ms"]) for i in (a,b,c)]
        row = dict(version=b["version"], rr=b["rr"], start=a["pct"], omit=b["pct"],
                   stop=c["pct"], dt_ms=z-x)
        for key in ("H", "LV", "RV", "LA", "RA", "M", "residual"):
            lo, actual, hi = [float(r[key + "_ml"]) for r in (a,b,c)]
            estimate = lo + (hi-lo)*(y-x)/(z-x)
            row[key + "_linear_minus_observed_ml"] = estimate-actual
        results.append(dict(**row, status=STATUS))
    return results


def one_frame(seq):
    """Move either endpoint by one available sample. No order reversal or wrapping."""
    validate(seq)

    def delta(a, b):
        return float(b["LV_ml"]) - float(a["LV_ml"])

    results = []
    for i, j in combinations(range(len(seq)), 2):
        for di,dj in ((0,0), (-1,0), (1,0), (0,-1), (0,1)):
            if not (0 <= i+di < j+dj < len(seq)):
                continue
            x, y = seq[i+di], seq[j+dj]
            dt = float(y["t_ms"])-float(x["t_ms"])
            ref = delta(seq[i], seq[j])
            value = delta(x,y)
            results.append(dict(version=x["version"], rr=x["rr"],
                ref_start=seq[i]["pct"], ref_stop=seq[j]["pct"], start=x["pct"], stop=y["pct"],
                dt_ms=dt, below_resolution=int(dt < float(x["resolution_ms"])),
                dLV_ml=value, minus_ref_ml=value-ref, opposite=int(value*ref<0), status=STATUS))
    return results


def main():
    files = crosscheck()
    keyfile = PRIVATE / "timing_sha256.json"
    hashes = {k: sha(f) for k,f in files.items()}
    if keyfile.exists():
        require(js(keyfile) == hashes, "Timing sources changed")
    else:
        keyfile.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    rows = read(HERE / "phases.csv")
    omitted, sensitivity = [], []
    for rr in ("1", "2"):
        for v in ("v1","v2"):
            seq = [r for r in rows if r["rr"] == rr and r["version"] == v]
            omitted.extend(omit(seq))
            sensitivity.extend(one_frame(seq))
    write("omitted.csv", omitted)
    write("endpoint_shift.csv", sensitivity)


if __name__ == "__main__":
    main()
