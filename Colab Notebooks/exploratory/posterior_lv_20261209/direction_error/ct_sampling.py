"""Temporal subsampling of two observed RR intervals. All inputs are local aggregate CSVs."""
import argparse
import csv
import io
import math
from dataclasses import dataclass
from itertools import combinations, pairwise
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
PHASES = ((14, 23, 33, 43, 53, 62, 72, 82, 92), (1, 11, 21))
REGIONS = {"H": "whole_heart", "LV": "LV"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sign(value):
    return int(value > 0) - int(value < 0)


def rmse(errors):
    return math.sqrt(mean(e * e for e in errors))


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass(frozen=True)
class Frame:
    rr: int
    phase: int
    t: float
    rr_ms: float
    resolution: float
    H: float
    LV: float


def load_cycles():
    times = read("ct_dicom_phases.csv")
    masks = read("ct_volumes.csv")
    volumes = {(r["phase_id"], r["region"]): r for r in masks}
    require(len(times) == 12 and len(masks) == len(volumes) == 24, "Incomplete CT input")
    cycles = ([], [])
    for i, t in enumerate(times):
        rr = int(t["rr_number"])
        phase = float(t["rr_percent"])
        require(t["phase_id"] == f"phase_{i:02}" and rr in (1, 2) and phase.is_integer()
                and int(t["matching_SOP_hashes"]) == int(t["slices"]) == 256, "Unexpected phase")
        values = {}
        for label, region in REGIONS.items():
            r = volumes[t["phase_id"], region]
            v = float(r["volume_ml"])
            require(int(r["rr_number"]) == rr and float(r["rr_percent"]) == phase
                    and v > 0 and math.isclose(v, int(r["voxels"]) * float(r["voxel_mm3"]) / 1000,
                                               abs_tol=1e-8, rel_tol=0), "Mask/phase mismatch")
            values[label] = v
        frame = Frame(rr, int(phase), float(t["after_own_trigger_ms"]), float(t["rr_ms"]),
                      float(t["GE_resolution_ms"]), **values)
        require(math.isclose(frame.t, phase * frame.rr_ms / 100, abs_tol=1e-8), "Timing mismatch")
        cycles[rr - 1].append(frame)
    for cycle, expected in zip(cycles, PHASES):
        require(tuple(p.phase for p in cycle) == expected
                and all(a.t < b.t for a, b in pairwise(cycle)), "Unexpected intra-RR order")
    return cycles


def analyze_cycle(cycle, label, tables):
    rr = cycle[0].rr
    key = dict(rr_number=rr, region=label)
    values = [getattr(f, label) for f in cycle]
    anchor = values[0]
    observed_span = max(values) - min(values)
    spacing = [b.t-a.t for a, b in pairwise(cycle)]
    tables["extrema"].append(dict(**key, frames=len(cycle), first_pct=cycle[0].phase,
        last_pct=cycle[-1].phase, rr_ms=cycle[0].rr_ms, observed_elapsed_ms=sum(spacing),
        shortest_gap_ms=min(spacing), longest_gap_ms=max(spacing), GE_resolution_ms=cycle[0].resolution,
        min_pct=cycle[values.index(min(values))].phase, min_ml=min(values),
        max_pct=cycle[values.index(max(values))].phase, max_ml=max(values), observed_span_ml=observed_span))

    for i, j in combinations(range(len(cycle)), 2):
        a, b = values[i], values[j]
        local = b - a
        anchored = b - anchor
        tables["pairs"].append(dict(**key, start_pct=cycle[i].phase, end_pct=cycle[j].phase,
            adjacent=int(j == i+1), elapsed_ms=cycle[j].t-cycle[i].t, start_ml=a, end_ml=b,
            delta_ml=local, delta_pct_of_start=100*local/a, pair_sign=sign(local),
            anchor_pct=cycle[0].phase, anchor_ml=anchor, end_minus_anchor_ml=anchored,
            end_minus_anchor_pct=100*anchored/anchor, end_anchor_sign=sign(anchored),
            delta_pct_of_anchor=100*local/anchor, pair_and_end_anchor_sign_agree=int(sign(local)==sign(anchored))))

    errors = []
    signs_correct = 0
    for i in range(1, len(cycle)-1):
        left, hidden, right = cycle[i-1:i+2]
        a, actual, b = values[i-1:i+2]
        w = (hidden.t-left.t)/(right.t-left.t)
        require(0 < w < 1 and left.rr == hidden.rr == right.rr, "Unbracketed frame")
        pred = a + w*(b-a)
        error = pred - actual
        errors.append(error)
        d1, d2 = actual-a, b-actual
        p1, p2 = pred-a, b-pred
        signs_correct += int(sign(p1) == sign(d1)) + int(sign(p2) == sign(d2))
        remaining = values[:i] + values[i+1:]
        tables["interpolation"].append(dict(**key, left_pct=left.phase, omitted_pct=hidden.phase,
            right_pct=right.phase, left_ml=a, right_ml=b, bracket_ms=right.t-left.t, weight_right=w,
            measured_ml=actual, interpolated_ml=pred, error_pred_minus_measured_ml=error,
            error_pct_of_measured=100*error/actual, measured_first_step_ml=d1,
            predicted_first_step_ml=p1, measured_second_step_ml=d2, predicted_second_step_ml=p2,
            first_sign_correct=int(sign(d1)==sign(p1)), second_sign_correct=int(sign(d2)==sign(p2)),
            measured_turn=int(sign(d1)*sign(d2)<0),
            lost_observed_span_ml=observed_span-(max(remaining)-min(remaining))))
    tables["interpolation_summary"].append(dict(**key, omitted_frames=len(errors),
        mean_error_ml=mean(errors), mae_ml=mean(map(abs, errors)), rmse_ml=rmse(errors),
        max_abs_error_ml=max(map(abs, errors)), correct_step_signs=signs_correct,
        step_signs_scored=2*len(errors)))


def training_sets(first):
    yield "all_9", first
    yield "alternate_even", first[::2]
    yield "alternate_odd_plus_anchor", [first[0], *first[1::2]]
    for i in range(1, len(first)):
        yield f"omit_{first[i].phase}", first[:i] + first[i+1:]


def fit(training):
    anchor = training[0]
    require(anchor.phase == 14 and all(f.rr == 1 for f in training), "Invalid training data")
    x = [f.H - anchor.H for f in training]
    y = [f.LV - anchor.LV for f in training]
    return sum(a*b for a, b in zip(x,y)) / sum(a*a for a in x)


def test_map(name, training, test, tables):
    slope = fit(training)
    require(tuple(f.phase for f in test) == PHASES[1] and all(f.rr == 2 for f in test),
            "Held-out set changed")
    anchor = training[0]
    errors, step_errors = [], []
    level_signs, step_signs = 0, 0
    for i, f in enumerate(test):
        predicted = anchor.LV + slope*(f.H-anchor.H)
        error = predicted - f.LV
        errors.append(error)
        level_signs += int(sign(predicted-anchor.LV) == sign(f.LV-anchor.LV))
        row = dict(fit=name, test_rr=2, phase_pct=f.phase, H_ml=f.H, measured_LV_ml=f.LV,
                   predicted_LV_ml=predicted, level_error_ml=error, prior_pct="", measured_step_ml="",
                   predicted_step_ml="", step_error_ml="", step_sign_correct="")
        if i:
            previous = test[i-1]
            actual_step = f.LV - previous.LV
            predicted_step = slope*(f.H-previous.H)
            step_error = predicted_step-actual_step
            correct = int(sign(predicted_step) == sign(actual_step))
            step_signs += correct
            step_errors.append(step_error)
            row.update(prior_pct=previous.phase, measured_step_ml=actual_step,
                       predicted_step_ml=predicted_step, step_error_ml=step_error, step_sign_correct=correct)
        tables["map_predictions"].append(row)
    tables["map_fits"].append(dict(fit=name, train_rr=1, train_phases_pct=" ".join(str(f.phase) for f in training),
        train_n=len(training), slope_ml_per_ml=slope, test_rr=2, test_level_n=3,
        test_level_rmse_ml=rmse(errors), test_level_signs_vs_training_anchor_correct=level_signs,
        test_steps_n=2, test_step_rmse_ml=rmse(step_errors), test_step_signs_correct=step_signs))


def build():
    first, second = load_cycles()
    tables = {k: [] for k in ("pairs", "extrema", "interpolation", "interpolation_summary",
                              "map_fits", "map_predictions")}
    for cycle in (first, second):
        for region in REGIONS:
            analyze_cycle(cycle, region, tables)
    for name, training in training_sets(first):
        test_map(name, training, second, tables)
    return tables


def verify(tables):
    require(len(tables["pairs"]) == 78 and len(tables["interpolation"]) == 16
            and len(tables["map_fits"]) == 11 and len(tables["map_predictions"]) == 33, "Incomplete output")
    for r in tables["pairs"]:
        require(sign(r["delta_pct_of_start"]) == sign(r["delta_pct_of_anchor"]) == r["pair_sign"]
                and math.isclose(r["end_ml"]-r["start_ml"], r["delta_ml"]), "Pair normalization")
    for r in tables["interpolation"]:
        require(math.isclose(r["predicted_first_step_ml"]-r["measured_first_step_ml"],
                             r["error_pred_minus_measured_ml"], abs_tol=1e-10)
                and math.isclose(r["predicted_second_step_ml"]-r["measured_second_step_ml"],
                                 -r["error_pred_minus_measured_ml"], abs_tol=1e-10), "Step error mismatch")
        if r["rr_number"] == 2:
            require(math.isclose(r["interpolated_ml"], (r["left_ml"]+r["right_ml"])/2, abs_tol=1e-9)
                    and r["omitted_pct"] == 11, "Incorrect second-RR interpolation")
    for model in tables["map_fits"]:
        pred = [r for r in tables["map_predictions"] if r["fit"] == model["fit"]]
        require(all(math.isclose(b["predicted_LV_ml"]-a["predicted_LV_ml"], b["predicted_step_ml"],
                                 abs_tol=1e-10) for a,b in pairwise(pred)), "Inconsistent transfer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute and compare all CSVs without writing")
    args = parser.parse_args()
    tables = build()
    verify(tables)
    for suffix, rows in tables.items():
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k,v in row.items()})
        path = HERE / f"ct_sampling_{suffix}.csv"
        if args.check:
            require(path.read_text(encoding="utf-8") == buffer.getvalue(), f"Mismatch: {path.name}")
        else:
            path.write_bytes(buffer.getvalue().encode("utf-8"))
    print("OK:", ", ".join(f"{len(rows)} {key}" for key, rows in tables.items()))


if __name__ == "__main__":
    main()
