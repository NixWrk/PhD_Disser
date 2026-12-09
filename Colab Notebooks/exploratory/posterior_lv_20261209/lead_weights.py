"""Verify the paired FEM fields and compute tissue weights for each electrode lead.

Run after posterior_profile, rear_driver and volume_driver. Inputs are exact
archived or new full CEM solves. The 100 mm joint inverse uses the same STL
for both ports. For other posterior sizes only voxel-model weights are given.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from effective_sensitivity import baseline_balance, shared_mode
from posterior_profile import HERE, ROOT, SIZES, TISSUES, read_csv, save_or_check


WORK = ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory/posterior_lv_20261209/volume"
CALIBRATION = (60, 140, 200)


def tissue_vector(row):
    return tuple(float(row[f"rho_{t}_ohm_m"]) for t in TISSUES)


def checked_json(path, expected_sha=None):
    data = path.read_bytes()
    if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return json.loads(data)


def read_states():
    states = {r["set_id"]: (r["posture"], tissue_vector(r)) for r in read_csv(HERE / "profile_sets.csv")}
    for r in read_csv(HERE / "rear_sets.csv"):
        key = r["state_id"]
        values = r["posture"], tissue_vector(r)
        if key in states:
            np.testing.assert_allclose(states[key][1], values[1], rtol=0, atol=1e-12)
        states[key] = values
    fields = {}
    for name in ("profile_fields.csv", "rear_fields.csv", "rear_lung12_60.csv"):
        for r in read_csv(HERE / name):
            cached = name == "profile_fields.csv"
            key = (r["set_id"] if cached else r["state_id"], int(r["size_mm"]))
            file = ROOT / (r["source_json"] if cached else r["source"])
            source = checked_json(file, r["source_sha256"] if cached else r["sha256"])
            z = float(r["predicted_ohm"] if cached else r["F_ohm"])
            j = [float(r[f"j_{t}_ohm"] if cached else r[f"J_logrho_{t}_ohm"]) for t in TISSUES]
            measured = float(r["measured_ohm"] if cached else r["Z_obs_ohm"])
            np.testing.assert_allclose(source["rho_ohm_m"], states[key[0]][1], rtol=0, atol=1e-12)
            np.testing.assert_allclose([source["Z_ohm"], *source["J_logrho_ohm"]], [z, *j], rtol=0, atol=1e-8)
            if (source["qc"]["system_relative_residual"] > 1e-7 or
                    abs(source["qc"]["reciprocity_ohm"]) > 1e-7):
                raise ValueError(f"Failed posterior forward QC: {key}")
            entry = (measured, z, *j)
            if key in fields:
                np.testing.assert_allclose(fields[key], entry, rtol=0, atol=1e-8)
            fields[key] = entry
    return states, fields


def weight_row(state, posture, lead, geometry, z, j):
    if not z > 0 or len(j) != len(TISSUES) or not np.isfinite(j).all():
        raise ValueError(f"Invalid transfer or tissue field for {state}/{lead}")
    fractions, contact = baseline_balance(z, j)
    return dict(set_id=state, posture=posture, lead=lead, geometry=geometry, Z_ohm=z,
                **{f"j_{t}_ohm":x for t,x in zip(TISSUES,j)},
                **{f"weight_{t}_pct":100*x for t,x in zip(TISSUES,fractions)},
                signed_contact_balance_ohm=contact, signed_contact_weight_pct=100*contact/z)


def check_volume_point(state, rho, lead, fi, q, plan):
    row = checked_json(WORK / f"{state}_{lead}_q{q}_f{fi}.local.json")
    np.testing.assert_allclose(row["rho_ohm_m"], rho, rtol=0, atol=1e-12)
    assert (row["set_id"], row["lead"], row["q"], row["volume_factor"]) == (
        state, lead, q, plan["factors"][fi-1])
    assert row["geometry_sha256"] == plan["geometry_sha256"]
    assert row["qc"]["system_relative_residual"] < 1e-7 and abs(row["qc"]["reciprocity_ohm"]) < 1e-7
    return row


def volume_comparison(state, rho, plan):
    by_lead = {}
    fine_volumes = np.array(plan["represented_ml"]["4096"])[:, 3]
    coarse_volumes = np.array(plan["represented_ml"]["1024"])[:, 3]
    for lead in ("arm", "posterior"):
        fine = [check_volume_point(state, rho, lead, fi, 4096, plan) for fi in range(1,6)]
        coarse = [check_volume_point(state, rho, lead, fi, 1024, plan) for fi in (2,4)]
        def slope(left, right, span):
            return 1000*(right["Z_ohm"]-left["Z_ohm"])/span
        by_lead[lead] = dict(z=fine[2]["Z_ohm"], j=fine[2]["J_logrho_ohm"],
                             kv=slope(fine[1], fine[3], fine_volumes[3]-fine_volumes[1]),
                             kv_five=slope(fine[0], fine[4], fine_volumes[4]-fine_volumes[0]),
                             kv_q1024=slope(*coarse, coarse_volumes[3]-coarse_volumes[1]))
        if "contact_ln_zc_fd_ohm" in fine[2]:
            error = fine[2]["contact_ln_zc_fd_ohm"]-(by_lead[lead]["z"]-math.fsum(by_lead[lead]["j"]))
            assert abs(error)<1e-7, (state, lead, error)
    return by_lead


def calculate(states, fields, plan, selected):
    weights, sets, modes, transfers = [], [], [], []
    for state in selected:
        posture, rho = states[state]
        target = f"{posture}_ref"
        predictions, residuals = {}, {}
        for size in SIZES:
            measured, z, *jac = fields[state, size]
            ref_observed, ref_z, *_ = fields[target, size]
            assert abs(measured-ref_observed) < 1e-9
            predictions[size] = z-ref_z
            residuals[size] = z-measured
            weights.append(weight_row(state, posture, f"rear_{size}", "original_voxel", z, jac))
        pair = math.sqrt(sum(residuals[s]**2 for s in (140,200))/2)
        max_delta = max(abs(predictions[s]) for s in CALIBRATION)
        by_lead = volume_comparison(state, rho, plan)
        arm, rear = by_lead["arm"], by_lead["posterior"]
        voxel_arm = checked_json(WORK / f"{state}_arm_voxel.local.json")
        voxel_rear = checked_json(WORK / f"{state}_posterior_voxel.local.json")
        for original in (voxel_arm, voxel_rear):
            np.testing.assert_allclose(original["rho_ohm_m"], rho, rtol=0, atol=1e-12)
        np.testing.assert_allclose([voxel_rear["Z_ohm"], *voxel_rear["J_logrho_ohm"]],
                                   fields[state,100][1:], rtol=0, atol=1e-8)
        weights.append(weight_row(state, posture, "arm", "original_voxel",
                                  voxel_arm["Z_ohm"], voxel_arm["J_logrho_ohm"]))
        for size in SIZES:
            a = voxel_arm["J_logrho_ohm"]
            _, z_back, *b = fields[state, size]
            row = dict(set_id=state, posture=posture, size_mm=size, arm_over_back_Z0=voxel_arm["Z_ohm"]/z_back,
                       same_mesh=(size!=200), geometry="original_voxel")
            for name, ix in (("soft",(0,)), ("fat",(4,)), ("wall",(0,4)), ("lung",(1,)), ("heart_rho",(3,))):
                denominator = math.fsum(b[i] for i in ix)
                row[f"gain_{name}"] = math.fsum(a[i] for i in ix)/denominator if denominator else None
            transfers.append(row)
        for lead, values in by_lead.items():
            weights.append(weight_row(state, posture, "arm" if lead=="arm" else "rear_100", "STL",
                                      values["z"], values["j"]))
        for mode, indices in (("soft_fat_common", (0,4)), ("lung", (1,))):
            ja = math.fsum(arm["j"][i] for i in indices)
            jr = math.fsum(rear["j"][i] for i in indices)
            gain, effective_kv = shared_mode(ja, jr, arm["kv"], rear["kv"])
            modes.append(dict(set_id=state, posture=posture,size_mm=100,mode=mode,
                              kv_rear_mohm_per_ml=rear["kv"],j_arm_ohm_per_dlogrho=ja,
                              j_rear_ohm_per_dlogrho=jr,ratio_arm_over_back=gain,
                              joint_volume_sensitivity_mohm_per_ml=effective_kv))
        sets.append(dict(set_id=state,posture=posture,**{f"rho_{t}_ohm_m":x for t,x in zip(TISSUES,rho)},
                         max_abs_back_difference_60_140_200_ohm=max_delta,
                         matches_ref_0p03_ohm=max_delta<=0.03,fit_140_200_rmse_ohm=pair,
                         **{f"residual_{s}_ohm":residuals[s] for s in SIZES},
                         arm_z0_ohm=arm["z"], rear_100_z0_ohm=rear["z"],
                         stl_minus_voxel_rear100_ohm=rear["z"]-fields[state,100][1],
                         kv_mohm_per_ml=arm["kv"],kv_5pct_mohm_per_ml=arm["kv_five"],
                         kv_q1024_mohm_per_ml=arm["kv_q1024"],kv_rear_mohm_per_ml=rear["kv"],
                         rear_kv_5pct_mohm_per_ml=rear["kv_five"],
                         rear_kv_q1024_mohm_per_ml=rear["kv_q1024"],
                         v0_ml=plan["represented_ml"]["4096"][2][3],
                         v_min_ml=plan["represented_ml"]["4096"][0][3],
                         v_max_ml=plan["represented_ml"]["4096"][4][3]))
    return weights, sets, modes, transfers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--preview", nargs="+", help="Print selected rows without changing exports")
    args = p.parse_args()
    states, fields = read_states()
    plan = checked_json(WORK / "plan.local.json")
    checked = args.preview or sorted(states)
    weights, sets, modes, transfers = calculate(states, fields, plan, checked)
    if args.preview:
        print(json.dumps(sets,indent=2,allow_nan=False))
    else:
        save_or_check("lead_weights.csv", weights, args.check)
        save_or_check("matched_sensitivity.csv", sets, args.check)
        save_or_check("joint_fields.csv", modes, args.check)
        save_or_check("gain_by_size.csv", transfers, args.check)
        thresholds = []
        for posture in ("seated","lying"):
            for tolerance in (0.01,0.02,0.025,0.03,0.05):
                admitted = [r for r in sets if r["posture"] == posture and
                            r["max_abs_back_difference_60_140_200_ohm"] <= tolerance]
                kk = [r["kv_mohm_per_ml"] for r in admitted]
                thresholds.append(dict(posture=posture,tolerance_ohm=tolerance,
                                       n_sets=len(kk),set_ids="|".join(r["set_id"] for r in admitted),
                                       min_kv_mohm_per_ml=min(kk),max_kv_mohm_per_ml=max(kk)))
        save_or_check("posterior_tolerance.csv", thresholds, args.check)
        print(f"{len(sets)} states, {len(weights)} sets of tissue weights, {len(modes)} joint tissue modes")


if __name__ == "__main__":
    main()
