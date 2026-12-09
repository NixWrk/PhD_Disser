"""Check phase predictions against the actually probed range of the heart FEM.

Use the five full forward solutions on the same anatomical heart and compare
with the November simultaneous rear-100 / arm waveforms. Direct interpolation
is piecewise linear in represented volume. A target outside the sampled curve,
a flat segment, or several intersections yields no unique volume. Conditional
tissue modes keep baseline tissue derivatives fixed at all five volumes.
"""
import argparse
import math

import numpy as np

import phase_transfer as phase
from lead_weights import HERE, WORK, checked_json, check_volume_point
from posterior_profile import read_csv, save_or_check


def intersections(x, y, target, atol=1e-8):
    """All distinct intersections of a measured ordinate with sampled segments."""
    roots = []
    for i, (left, right) in enumerate(zip(y, y[1:])):
        a, b = left-target, right-target
        if abs(a) <= atol and abs(b) <= atol:
            return "flat_segment", []
        if abs(a) <= atol:
            roots.append(x[i])
        elif abs(b) <= atol:
            roots.append(x[i+1])
        elif (a < 0) != (b < 0):
            roots.append(x[i] - a*(x[i+1]-x[i])/(b-a))
    unique = np.unique(roots)
    if not len(unique):
        return "outside_sampled_curve", []
    return ("unique" if len(unique) == 1 else "multiple_intersections"), unique


def inputs(path):
    rows = read_csv(path)
    sets = {r["set_id"]: r for r in rows}
    if len(sets) != len(rows):
        raise ValueError("Repeated material set")
    return sets


def run(sets, curves, plan):
    training, test = phase.load_ct()
    chamber = phase.fit_map(training)
    ct_delta = {r["phase_percent"]:r["LV_volume_mL"]-chamber.lv0 for r in test}
    signals = {x.posture: x for x in phase.november_signals() if x.size == 100}
    volumes = np.array(plan["represented_ml"]["4096"])[:, 3]
    centered_volume = volumes-volumes[2]
    assert np.all(np.diff(volumes) > 0) and plan["factors"][2] == 1
    phase_rows, summaries = [], []
    for name, row in sets.items():
        signal = signals[row["posture"]]
        rho = tuple(float(row["rho_"+t+"_ohm_m"]) for t in ("soft", "lung", "bone", "heart", "fat"))
        forward = {}
        for lead in ("arm", "posterior"):
            z = np.array([check_volume_point(name, rho, lead, fi, 4096, plan)["Z_ohm"] for fi in range(1,6)])
            forward[lead] = 1000*(z-z[2])
        for method, gain in (("arm_only",0.),("X1",curves[name,"soft_fat_common"]),("X2",curves[name,"lung"])):
            model = forward["arm"]-gain*forward["posterior"]
            measured = signal.arm-gain*signal.rear
            errors = []
            for p in phase.TEST:
                dz = measured[round(p*2)]-measured[round(phase.TRAIN[0]*2)]
                status, roots = intersections(centered_volume, model, dz)
                estimate = float(chamber.slope*roots[0]) if status == "unique" else None
                err = estimate-ct_delta[p] if estimate is not None else None
                if err is not None:
                    errors.append(err)
                phase_rows.append(dict(set_id=name,posture=signal.posture,method=method,phase_percent=p,
                                       target_mohm=dz,curve_min_mohm=float(min(model)),curve_max_mohm=float(max(model)),
                                       n_roots=len(roots),status=status,delta_lv_ml=estimate,
                                       ct_delta_lv_ml=ct_delta[p],error_ml=err))
            summaries.append(dict(set_id=name,posture=signal.posture,method=method,n_requested=len(test),
                                  n_unique=len(errors),rmse_all_three_ml=(
                                      math.sqrt(math.fsum(e*e for e in errors)/len(test))
                                      if len(errors)==len(test) else None)))
    return phase_rows,summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    sets = inputs(HERE / "matched_sensitivity.csv")
    curves = {(r["set_id"],r["mode"]):float(r["ratio_arm_over_back"])
              for r in read_csv(HERE / "joint_fields.csv")}
    rows,summary = run(sets, curves, checked_json(WORK/"plan.local.json"))
    save_or_check("bounded_phase_results.csv", rows, args.check)
    save_or_check("bounded_phase_coverage.csv", summary, args.check)
    print(f"{len(rows)} phase targets, {sum(r['status']=='unique' for r in rows)} unique sampled intersections")


if __name__ == "__main__":
    main()
