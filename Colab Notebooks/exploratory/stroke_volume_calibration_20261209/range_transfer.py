"""Transfer a constant gain between two incomplete CT phase windows.

The positional input is the results.json of the archived single-phase analysis.
Optional --model-intervals and --model-participant test a dimensionless scale
on the archived physical volume estimate. Neither calculation estimates stroke
volume. Prints JSON, or saves it with --output. Requires NumPy and local inputs.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sampled_range(values):
    return float(np.ptp(values))


def extrema(phases, values):
    return {"minimum_at_percent": float(phases[np.argmin(values)]),
            "maximum_at_percent": float(phases[np.argmax(values)])}


def load_inputs(receipt_path):
    record = read_json(receipt_path)
    base = receipt_path.resolve().parents[2]
    paths = {}
    for relative, expected in record["input_sha256"].items():
        path = base / relative.replace("\\", "/")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archived input changed: {relative}")
        paths[path.name] = path
    with np.load(paths[f"{record['record_id']}_timing.local.npz"], allow_pickle=False) as data:
        grid = data["phase_qrs_to_qrs"]
        pulses = data["tt_per_cycle_demeaned_ohm"]
    blocks = [b for b in read_json(paths["empirical_signal_manifest.json"])["blocks"]
              if (b["record_id"], b["subject_id"]) == (record["record_id"], record["subject_id"])]
    block, = blocks
    if (pulses.shape != (block["n_complete_cycles"], len(grid))
            or len(pulses) != record["n_electrical_cycles"] or block["impedance_unit"] != "ohm"
            or not np.isfinite(pulses).all() or not np.isfinite(grid).all()
            or not np.all(np.diff(grid) > 0) or record["sessions_simultaneous"]):
        raise ValueError("Unexpected electrical units, cycle grid, session or cycle count")
    rows = sorted((r for r in read_json(paths["dataset.json"])["rows"]
                   if r["subject_id"] == record["subject_id"]),
                  key=lambda r: (r["cycle_index"], r["phase_percent"]))
    phase = np.array([r["phase_percent"] for r in rows])
    cycle = np.array([r["cycle_index"] for r in rows])
    if (len(rows) != record["n_CT_points"] or list(np.unique(cycle)) != [0, 1]
            or any(np.sum(cycle == i) < 2 or not np.all(np.diff(phase[cycle == i]) > 0)
                   for i in (0, 1))
            or phase.min()/100 < grid[0] or phase.max()/100 > grid[-1]
            or not rows[0]["is_subject_anchor"] or sum(r["is_subject_anchor"] for r in rows) != 1):
        raise ValueError("Unexpected CT windows or anchor")
    z = np.median([np.interp(phase/100, grid, p) for p in pulses], axis=0)
    whole, lv = np.array([[r["whole_heart_volume_mL"], r["LV_volume_mL"]] for r in rows]).T
    if not (np.isfinite(whole).all() and np.isfinite(lv).all() and np.all(whole > lv)
            and np.all(lv > 0)):
        raise ValueError("Invalid anatomical volumes")
    return record, block, phase, cycle, z, whole, lv


def amplitude_transfer(phase, cycle, z, whole, lv):
    train = cycle == 0
    z_span, h_span, lv_span = [sampled_range(v[train]) for v in (z, whole, lv)]
    if min(z_span, h_span, lv_span) <= 0:
        raise ValueError("A zero calibration range cannot define these scales")
    heart_gain, chamber_gain = h_span/z_span, lv_span/h_span
    k = heart_gain * chamber_gain
    predicted_h = whole[0] + heart_gain*(z-z[0])
    predicted_lv = lv[0] + k*(z-z[0])
    windows = []
    for index in (0, 1):
        use = cycle == index
        err = sampled_range(predicted_lv[use]) - sampled_range(lv[use])
        windows.append(dict(cycle=index, n_phases=int(use.sum()), phases_percent=phase[use].tolist(),
                            z_range_ohm=sampled_range(z[use]), ct_whole_range_ml=sampled_range(whole[use]),
                            predicted_whole_range_ml=sampled_range(predicted_h[use]),
                            ct_lv_range_ml=sampled_range(lv[use]),
                            predicted_lv_range_ml=sampled_range(predicted_lv[use]),
                            lv_range_error_ml=err,
                            ct_lv_extrema=extrema(phase[use], lv[use]),
                            predicted_lv_extrema=extrema(phase[use], predicted_lv[use])))
    return dict(whole_gain_ml_per_ohm=heart_gain, lv_to_whole_range_ratio=chamber_gain,
                lv_gain_ml_per_ohm=k, windows=windows)


def physical_volume_transfer(path, participant, phase, cycle, lv):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted((r for r in csv.DictReader(stream) if r["participant_code"] == participant),
                      key=lambda r: int(r["CT_cycle_index"]))
    if [int(r["CT_cycle_index"]) for r in rows] != [0, 1]:
        raise ValueError("Expected one matched interval per CT window")
    intervals = []
    for i, row in enumerate(rows):
        ends = [100*float(row[col]) for col in ("start_phase_rr", "end_phase_rr")]
        a, b = [lv[(cycle == i) & np.isclose(phase, p, atol=1e-8, rtol=0)].item() for p in ends]
        reference = float(a-b)  # Signed decrease between the two prescribed phases.
        original = float(row["A0_ml"])
        if (row["CT_complete_ED_ES_confirmed"] != "False"
                or row["value_status"] != "half_partial_volume_change_not_full_SV"
                or not np.isclose(reference, float(row["CT_DL_ml"]), rtol=0, atol=1e-7)
                or not np.isclose(original, (float(row["V_start_ml"])-float(row["V_end_ml"]))/2,
                                  rtol=0, atol=1e-7)):
            raise ValueError("Incompatible CT reference, volume scenario or endpoints")
        intervals.append(dict(cycle=i, phase_percent=ends, original_ml=original, ct_lv_decrease_ml=reference))
    if intervals[0]["original_ml"] == 0:
        raise ValueError("Zero physical amplitude in the calibration interval")
    scale = intervals[0]["ct_lv_decrease_ml"] / intervals[0]["original_ml"]
    for r in intervals:
        r["scaled_ml"] = scale * r["original_ml"]
        r["error_ml"] = r["scaled_ml"] - r["ct_lv_decrease_ml"]
    return dict(scale_dimensionless=scale, intervals=intervals,
                input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--model-intervals", type=Path)
    p.add_argument("--model-participant")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if bool(args.model_intervals) != bool(args.model_participant):
        p.error("--model-intervals and --model-participant must be supplied together")
    record, block, phase, cycle, z, whole, lv = load_inputs(args.receipt)
    result = dict(status="cross_session_partial_ranges_only", stroke_volume_error_ml=None,
                  n_electrical_cycles=len(block["rr_s"]), input_sha256=record["input_sha256"],
                  signal_record=block["record_id"], probe_frequency_hz=block["probe_frequency_hz"],
                  band_hz=block["band_hz"], amplitude_transfer=amplitude_transfer(phase, cycle, z, whole, lv))
    if args.model_intervals:
        result["physical_volume_transfer"] = physical_volume_transfer(
            args.model_intervals, args.model_participant, phase, cycle, lv)
    content = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(content+"\n", encoding="utf-8")
    else:
        print(content)


if __name__ == "__main__":
    main()
