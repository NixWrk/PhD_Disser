"""Summarize the fixed 100 mm test by material set without emitting beat arrays.

Run after phase_transfer.py --volume-results volume_results.csv --mirrored-arm
and bounded_volume.py. A positive 'decrease' denotes a fall from 1 to 21% RR.
The primary errors use the signed signals as exported; reversed polarity is a
separate diagnostic. All error values are cross-session phase differences.
"""
import argparse
import math

import numpy as np

import phase_transfer as phase
from posterior_profile import HERE, read_csv, save_or_check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    states = read_csv(HERE / "matched_sensitivity.csv")
    estimates = [r for r in read_csv(HERE / "phase_november.local.csv") if r["rear_mm"]=="100"]
    coverage = {(r["set_id"],r["method"]):r for r in read_csv(HERE / "bounded_phase_coverage.csv")}
    fits = {(r["set_id"],r["posture"]):r for r in read_csv(HERE / "volume_results.csv")}
    con = {r["method"]:r for r in read_csv(HERE/"phase_control.local.csv")+
           read_csv(HERE/"phase_oracle.local.csv") if r["metric"]=="rmse"}
    train, test = phase.load_ct()
    mapping = phase.fit_map(train)
    phases = list(phase.TEST)
    phase_delta = np.array([r["LV_volume_mL"] for r in test]) - mapping.lv0
    signals = {x.posture:x for x in phase.november_signals() if x.size==100}
    dc = {}
    for rec in phase.table(phase.BACK / "pulse_levels_20261119.csv"):
        if (rec["participant"],rec["pair"],rec["size_mm"],rec["window"]) == (
                "U1","back_arm","100","inspiration_candidate"):
            posture = rec["posture"]
            if posture in dc or int(rec["common_cycles"]) != signals[posture].n:
                raise ValueError(f"Unmatched arm impedance or recording for {posture}")
            dc[posture] = float(rec["ch2_median_Z_ohm"])
    out = []
    for state in states:
        key, posture = state["set_id"], state["posture"]
        volume = fits[key,posture]
        for col in ("kv_mohm_per_ml","kv_rear_mohm_per_ml"):
            np.testing.assert_allclose(float(volume[col]),float(state[col]),rtol=0,atol=2e-8)
        signal = signals[posture]
        # A distinct falsifiable hypothesis: a common electrical gain scales
        # both baseline and pulse. The gain uses arm DC alone, never CT targets.
        arm_dc_gain = dc[posture] / float(volume["Z0_ohm"])
        selected = [r for r in estimates if r["set_id"] == key and r["posture"]==posture]
        for method in ("arm_only","X1","X2","X3"):
            rows = [r for r in selected if r["method"]==method]
            row = dict(set_id=key,posture=posture,method=method,n_ct=3,n_electrical_cycles=signal.n,
                       matches_ref_0p03_ohm=state["matches_ref_0p03_ohm"],kv_mohm_per_ml=state["kv_mohm_per_ml"],
                       rmse_ml=None,rmse_step5_ml=None,rmse_q1024_ml=None,bias_ml=None,lv_decrease_1_to_21_ml=None,
                       ct_lv_decrease_1_to_21_ml=phase_delta[0]-phase_delta[-1],
                       error_lv_decrease_ml=None,mirror_arm_rmse_ml=None,
                       arm_dc_observed_ohm=dc[posture],arm_dc_fem_ohm=volume["Z0_ohm"],
                       arm_dc_gain=arm_dc_gain,arm_dc_scaled_rmse_ml=None,
                       heldout_outside_sampled_fem_span=None,n_bounded_unique=None,bounded_three_phase_rmse_ml=None,
                       fixed_ct_rmse_ml=con["fixed_single_CT_no_volume_change"]["rmse_anchor_delta_lv_ml"],
                       known_whole_ct_rmse_ml=con["oracle_CT_whole_to_LV_only"]["rmse_anchor_delta_lv_ml"],
                       status=None)
            if method == "X3":
                status, = rows
                assert status["status"]=="volume_not_identifiable" and int(status["tissue_rank"])==2
                assert max(abs(float(status[k])) for k in ("null_arm_residual_mohm","null_rear_residual_mohm")) < 1e-8
                row["status"] = status["status"]
                out.append(row)
                continue
            primary = [r for r in rows if r["polarity_case"]=="as_exported"]
            err_case, = (r for r in primary if r["metric"]=="rmse")
            mirror, = (r for r in rows if r["polarity_case"]=="mirrored_arm_diagnostic" and r["metric"]=="rmse")
            pair, = (r for r in primary if r["metric"]=="pair")
            # Independently solve the two actual linear equations by elimination
            # and compare all three phase errors with the SVD-based reconstruction.
            za, zb = np.array([signal.arm[2*x]-signal.arm[28] for x in phases]), np.array(
                [signal.rear[2*x]-signal.rear[28] for x in phases])
            if method=="arm_only":
                gain=0.
            else:
                modes = ("soft","fat") if method=="X1" else ("lung",)
                gain = sum(float(volume[f"J_{t}_ohm"]) for t in modes)/sum(float(volume[f"J_rear_{t}_ohm"]) for t in modes)
            obs = za-gain*zb
            dh = obs/(float(state["kv_mohm_per_ml"])-gain*float(state["kv_rear_mohm_per_ml"]))
            prediction = mapping.slope*dh
            if method == "arm_only":
                dc_errors = prediction / arm_dc_gain - phase_delta
                row["arm_dc_scaled_rmse_ml"] = math.sqrt(float(dc_errors @ dc_errors)/len(dc_errors))
            errors = prediction-phase_delta
            frames = sorted((r for r in primary if r["metric"]=="frame"),key=lambda r:int(r["to_pct"]))
            assert [int(r["to_pct"]) for r in frames]==phases
            np.testing.assert_allclose(errors,[float(r["error_pred_minus_ct_ml"]) for r in frames],rtol=2e-9,atol=1e-7)
            rmse = math.sqrt(float(errors@errors)/len(errors))
            decrease = float(prediction[0]-prediction[-1])
            np.testing.assert_allclose([rmse, decrease], [float(err_case["rmse_anchor_delta_lv_ml"]),
                                   -float(pair["delta_lv_pred_ml"])],rtol=2e-9,atol=1e-7)
            bounded = coverage[key,method]
            for label,arm_key,rear_key in (
                    ("rmse_step5_ml","kv_5pct_mohm_per_ml","rear_kv_5pct_mohm_per_ml"),
                    ("rmse_q1024_ml","kv_q1024_mohm_per_ml","rear_kv_q1024_mohm_per_ml")):
                sensitivity=float(state[arm_key])-gain*float(state[rear_key])
                if sensitivity:
                    check_errors = mapping.slope*obs/sensitivity-phase_delta
                    row[label] = math.sqrt(float(check_errors @ check_errors)/len(check_errors))
            row.update(rmse_ml=rmse,bias_ml=float(np.mean(errors)),lv_decrease_1_to_21_ml=decrease,
                       error_lv_decrease_ml=decrease-row["ct_lv_decrease_1_to_21_ml"],
                       mirror_arm_rmse_ml=float(mirror["rmse_anchor_delta_lv_ml"]),
                       heldout_outside_sampled_fem_span=err_case["outside_fem_span_if_centered_at_v0"],
                       n_bounded_unique=bounded["n_unique"],bounded_three_phase_rmse_ml=bounded["rmse_all_three_ml"],
                       status="conditional_cross_session")
            out.append(row)
    save_or_check("lv_error_100.csv",out,args.check)
    # Apply the previously published sign and amplitude gain from the October
    # arm recording to November without a fit to these electrical or CT frames.
    october = phase.read_json(HERE.parent/"stroke_volume_calibration_20261209/result.json")
    old_gain = float(october["amplitude_transfer"]["lv_gain_ml_per_ohm"])
    fixed_rows = []
    for posture in ("seated","lying"):
        wave = signals[posture]
        predicted = old_gain*(wave.arm[2*np.array(phases)]-wave.arm[28])/1000
        err = predicted-phase_delta
        fixed_rows.append(dict(posture=posture,n_electrical_cycles=wave.n,n_ct=len(phases),
                               october_gain_ml_per_ohm=old_gain,
                               rmse_ml=math.sqrt(float(err@err)/len(err)),
                               bias_ml=float(np.mean(err)),
                               decrease_1_to_21_ml=float(predicted[0]-predicted[-1]),
                               ct_decrease_1_to_21_ml=float(phase_delta[0]-phase_delta[-1]),
                               status="cross_session_and_lead_transfer"))
    save_or_check("fixed_gain.csv",fixed_rows,args.check)
    print(f"{len(out)} comparisons; three tested CT phases for each identifiable model")


if __name__=="__main__":
    main()
