"""Causal, CT-seeded inverse on two measured transitions using a delayed tissue mode.

The nine earlier CT frames define a known history for this diagnostic. Only the
1% frame of the second RR initializes the sequence. Future whole-heart or LV
volumes are never inputs to solve_step. LV truth is used only for scoring.
"""
import argparse

import numpy as np

from phase_direction import BASE, HERE, phase, write_table
from bounded_volume import intersections
from delayed_volume import forward_step


def solve_step(times, volumes, stop_t, target, lag, gain, grid, signal):
    forward = forward_step(times, volumes, stop_t, grid, lag, gain, grid, signal)
    if not np.all(np.isfinite(forward)):
        raise ValueError("Starting volume lies outside the sampled arm FEM curve")
    status, roots = intersections(grid, forward, target)
    return status, float(roots[0]) if status == "unique" else None


def calculate():
    train, test = phase.load_ct()
    chamber = phase.fit_map(train)
    times = np.array([r["time_from_first_r_ms"] for r in train+test])
    h = np.array([r["whole_heart_volume_mL"]-chamber.whole0 for r in train+test])
    lv = np.array([r["LV_volume_mL"] for r in test])
    predicted_rows, totals = [], []
    probe_rows = phase.table(BASE/"range10_probes.csv")
    comparison = {(r["set_id"],r["mode"],int(r["lag_ms"]),int(r["from_pct"]),int(r["to_pct"])):r
                  for r in phase.table(HERE/"tissue_delay_contrasts.csv") if r["channel"]=="arm"}
    clock_values = {(r["posture"],int(r["from_pct"]),int(r["to_pct"])):float(r["delta_mohm"])
                    for r in phase.table(HERE/"clock_contrasts.csv")
                    if r["channel"]=="arm" and r["clock"]=="ms_from_qrs" and r["from_cycle"]=="1"}
    fits = phase.table(HERE/"tissue_delay_calibration.csv")
    zero = {(r["set_id"],r["mode"]):r for r in fits if r["lag_ms"]=="0"}
    for r in fits:
        name, mode, lag = r["set_id"], r["mode"], int(r["lag_ms"])
        pose = name.split("_")[0]
        probes = sorted((p for p in probe_rows if p["set_id"]==name and p["role"]=="curve"),
                        key=lambda p:float(p["factor"]))
        grid = np.array([float(p["represented_ml"]) for p in probes])
        signal = np.array([float(p["Z_ohm"]) for p in probes])
        mid, = np.flatnonzero([float(p["factor"])==1 for p in probes])
        grid = grid-grid[mid]
        signal = 1000*(signal-signal[mid])
        variants = [("refit_per_lag", r), ("fixed_at_zero_lag", zero[name,mode])]
        if lag == 0 and mode == "soft_fat_common":
            variants.append(("geometry_only", None))
        for amplitude, fit in variants:
            output_mode = mode if fit is not None else "none"
            gain = 1000*float(fit["j_arm_ohm"])*float(fit["dlnrho_per_ml"]) if fit is not None else 0.
            history = list(h[:len(train)+1])
            signs, errors = [], []
            total = None
            for step, (a,b) in enumerate(zip(phase.TEST,phase.TEST[1:])):
                i = len(train)+step
                target = clock_values[pose,a,b]
                # Check that the independent direct experiment is reproduced at the
                # measured CT endpoint. These reference values never enter the root-finder.
                known = forward_step(times[:i+1],h[:i+1],times[i+1],h[i+1],lag,gain,grid,signal)
                key = {"refit_per_lag":"predicted_mohm", "fixed_at_zero_lag":"fixed_beta0_predicted_mohm",
                       "geometry_only":"geometry_mohm"}[amplitude]
                np.testing.assert_allclose(known,float(comparison[name,mode,lag,a,b][key]),rtol=0,atol=1e-8)
                ct_delta = lv[step+1]-lv[step]
                status, root = "prior_endpoint_unavailable", None
                start = history[-1] if len(history)==i+1 else None
                if start is not None:
                    status, root = solve_step(times[:i+1],history,times[i+1],target,lag,gain,grid,signal)
                change = error = agrees = None
                if root is not None:
                    replay = forward_step(times[:i+1],history,times[i+1],root,lag,gain,grid,signal)
                    np.testing.assert_allclose(replay,target,atol=1e-7,rtol=0)
                    change = chamber.slope*(root-start)
                    error = change-ct_delta
                    agrees = bool(change*ct_delta>0)
                    history.append(root)
                    signs.append(agrees)
                    errors.append(error)
                    if step == 1:
                        total = chamber.slope*(root-h[len(train)])
                predicted_rows.append(dict(set_id=name,mode=output_mode,lag_ms=lag,amplitude=amplitude,
                                    from_pct=a,to_pct=b,start_h_minus14_ml=start,end_h_minus14_ml=root,
                                    status=status,observed_arm_delta_mohm=target,ct_delta_lv_ml=ct_delta,
                                    estimated_delta_lv_ml=change,error_ml=error,sign_agrees=agrees))
            totals.append(dict(set_id=name,mode=output_mode,lag_ms=lag,amplitude=amplitude,n_unique_steps=len(signs),
                               n_correct_signs=sum(signs),n_steps_requested=2,
                               both_steps_rmse_ml=np.sqrt(np.mean(np.square(errors))) if len(errors)==2 else None,
                               total_1_to_21_lv_ml=total,total_error_ml=total-(lv[-1]-lv[0]) if total is not None else None))
    return predicted_rows, totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    steps, summary = calculate()
    write_table("tissue_inverse_steps.csv", steps, args.check)
    write_table("tissue_inverse_summary.csv", summary, args.check)
    print(f"{len(steps)} bounded steps, {len(summary)} sequences with withheld endpoints.")
