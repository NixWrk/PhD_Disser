"""Compare the fixed-fat and merged-tissue FEM fits for the nine recordings."""

import json

import numpy as np

from compare import HERE, PILOT, SIZES, WORK, digest, load_measurements, load_scenarios, predict, read


MAIN = (50000, "blood_proxy")


def load_merged():
    pilot = read(PILOT / "cpu_one.local.json")
    plan_hash = digest(WORK / "merged_fat_plan.local.json")
    rows = []
    for worker in (1, 2):
        result = read(WORK / f"merged_fat_{worker}.local.json")
        assert result["mesh_sha256"] == pilot["identity"]["mesh_sha256"]
        assert result["pilot_plan_sha256"] == pilot["identity"]["plan_sha256"]
        assert result["control_sha256"] == plan_hash
        rows.extend(result["rows"])
    rows.sort(key=lambda row: row["L_mm"])
    assert [row["L_mm"] for row in rows] == SIZES.tolist()
    assert all((row["frequency_hz"], row["heart_scenario"]) == MAIN for row in rows)
    return rows


def fit(rows, design, baseline, pulse):
    rho = np.array(rows[0]["rho_ohm_m"])
    model_z = np.array([row["Z_ohm"] for row in rows])
    all_sizes = np.arange(len(rows))
    _, relative_delta, condition = predict(design, [0, 1], all_sizes, all_sizes, pulse)
    delta = rho[:2, None] * relative_delta
    pulse_error = design @ relative_delta - pulse
    return dict(
        rho0_ohm_m=rho.tolist(),
        Z0_modeled_ohm=model_z.tolist(),
        Z0_rmse_ohm=float(np.sqrt(np.mean((model_z - baseline)**2))),
        pulse_rmse_mohm=1000 * float(np.sqrt(np.mean(pulse_error**2))),
        pulse_rmse_by_size_mohm=(1000 * np.sqrt(np.mean(pulse_error**2, axis=1))).tolist(),
        delta_rho_range_ohm_m=np.ptp(delta, axis=1).tolist(),
        relative_rho_range_pct=(100 * np.ptp(relative_delta, axis=1)).tolist(),
        normalized_condition=condition,
        sensitivities_ohm_per_ohm_m=(design / rho[:2]).tolist(),
        delta_rho_by_phase_ohm_m=delta.tolist(),
    )


def main():
    path, _, pulse, _, _ = load_measurements()
    records = next(s["records"] for s in read(path)["subjects"] if s["subject_alias"] == "nik")
    baseline = np.array([r["Z0_ohm"] for r in sorted(records, key=lambda r: r["size_mm"])])
    fixed = load_scenarios()[MAIN]
    merged = load_merged()
    reference_rho = fixed[0]["rho_ohm_m"]
    assert all(row["rho_ohm_m"] == reference_rho[:4] + [reference_rho[0]] for row in merged)
    fixed_j = np.array([row["J_logrho_ohm"] for row in fixed])
    merged_j = np.array([row["J_logrho_ohm"] for row in merged])
    joint = np.column_stack((merged_j[:, 0] + merged_j[:, 4], merged_j[:, 1]))
    result = dict(
        subject="У1", status="exploratory_hypothesis_not_validated",
        pulse_input_sha256=digest(path), sizes_mm=SIZES.tolist(),
        phase_RR=(np.arange(pulse.shape[1]) / pulse.shape[1]).tolist(),
        Z0_observed_ohm=baseline.tolist(),
        fixed_fat=fit(fixed, fixed_j[:, :2], baseline, pulse),
        merged=fit(merged, joint, baseline, pulse),
    )
    previous = read(HERE / "two_tissue_fit.json")["scenarios"][0]["cases"][0]
    np.testing.assert_allclose(result["fixed_fat"]["delta_rho_range_ohm_m"],
                               previous["range_ohm_m"][:2], atol=1e-12, rtol=0)
    (HERE / "merged_fat_fit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for key in ("fixed_fat", "merged"):
        print(key, {k: v for k, v in result[key].items() if k != "delta_rho_by_phase_ohm_m"})


if __name__ == "__main__":
    main()
