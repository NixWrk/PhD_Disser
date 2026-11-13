"""Verify U2 results and export the five-tissue sensitivity tables."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from run import WORK, HERE

TISSUES = ["Мягкие ткани", "Лёгкие", "Кость", "Сердце", "Жир"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    plan = read(WORK / "plan.local.json")
    reference = read(plan["reference_path"])
    assert plan["subject_alias"] == reference["subject_alias"] == "georg"
    assert plan["material_order"] == ["soft_background", "lung", "bone", "heart", "fat"]
    workers = [read(WORK / f"worker_{i}.local.json") for i in (1, 2)]
    expected = {(size, s["frequency_hz"], s["heart_scenario"])
                for size in range(50, 141, 10) for s in plan["scenarios"]}
    rows = sorted([row for worker in workers for row in worker["rows"]],
                  key=lambda row: (row["frequency_hz"], row["heart_scenario"], row["L_mm"]))
    indexed = {(r["L_mm"], r["frequency_hz"], r["heart_scenario"]): r for r in rows}
    assert len(rows) == len(indexed) == 40 and set(indexed) == expected
    for worker in workers:
        assert worker["pilot_plan_sha256"] == digest(WORK / "plan.local.json")
        assert worker["mesh_sha256"] == reference["identity"]["mesh_sha256"]
    scenarios = {(s["frequency_hz"], s["heart_scenario"]): s for s in plan["scenarios"]}
    observations = {r["size_mm"]: r["observed_Z_ohm"] for r in reference["answers"]}
    sensitivity = []
    for row in rows:
        rho = np.asarray(row["rho_ohm_m"])
        j = np.asarray(row["J_logrho_ohm"])
        np.testing.assert_array_equal(rho, scenarios[row["frequency_hz"], row["heart_scenario"]]["rho"])
        assert np.isfinite(j).all() and np.isfinite(row["Z_ohm"])
        np.testing.assert_allclose(row["absolute_ohm_per_ohm_m"], j / rho)
        np.testing.assert_allclose(row["relative_elasticity"], j / row["Z_ohm"])
        assert max(abs(x) for x in row["uniform_check_ohm"]) < 1e-7
        assert row["qc"]["system_relative_residual"] < 1e-7
        assert row["qc"]["reciprocity_ohm"] < 1e-7
        for k, tissue in enumerate(TISSUES):
            sensitivity.append(dict(
                size_mm=row["L_mm"], frequency_hz=row["frequency_hz"],
                heart_scenario=row["heart_scenario"], tissue=tissue,
                rho_ohm_m=rho[k], modeled_Z_ohm=row["Z_ohm"],
                measured_Z_ohm=observations[row["L_mm"]],
                dZ_drho=j[k]/rho[k], relative=j[k]/row["Z_ohm"],
                dZ_dlogrho_ohm=j[k], linear_response_plus_one_pct_milliohm=10*j[k],
            ))
    qc = read(WORK / "derivative_qc.local.json")
    fd_error = []
    integration_z = []
    integration_j = []
    for row in qc["rows"]:
        key = row["L_mm"], row["frequency_hz"], row["heart_scenario"]
        actual = indexed[key]
        np.testing.assert_allclose(row["Z_ohm"], actual["Z_ohm"], atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(row["J_logrho_ohm"], actual["J_logrho_ohm"], atol=1e-8, rtol=1e-8)
        j = np.asarray(row["J_logrho_ohm"])
        diff = abs(np.asarray(row["finite_difference_logrho_ohm"])-j)
        assert np.all(diff <= 2e-6+1e-3*abs(j))
        fd_error.extend(diff.tolist())
        integration_z.append(abs(row["qc"]["coarse_Z_ohm"]-row["Z_ohm"]))
        integration_j.extend(abs(np.asarray(row["qc"]["coarse_J_logrho_ohm"])-j).tolist())
    conditions = []
    for key in scenarios:
        subset = [r for r in rows if (r["frequency_hz"], r["heart_scenario"]) == key]
        j = np.asarray([r["J_logrho_ohm"] for r in subset])
        conditions.append(dict(
            frequency_hz=key[0], heart_scenario=key[1],
            rank_all=int(np.linalg.matrix_rank(j)),
            condition_all_logrho=float(np.linalg.cond(j)),
            condition_all_column_normalized=float(np.linalg.cond(j/np.linalg.norm(j, axis=0))),
            condition_soft_lung_logrho=float(np.linalg.cond(j[:, :2])),
            condition_soft_lung_column_normalized=float(np.linalg.cond(j[:, :2]/np.linalg.norm(j[:, :2], axis=0))),
            condition_soft_lung_fat_logrho=float(np.linalg.cond(j[:, [0, 1, 4]])),
            condition_soft_lung_fat_column_normalized=float(np.linalg.cond(j[:, [0, 1, 4]]/np.linalg.norm(j[:, [0, 1, 4]], axis=0))),
        ))
    write_csv("sensitivity.csv", sensitivity)
    write_csv("conditioning.csv", conditions)
    with (HERE.parent / "bmstu_all_sizes_20261110/sensitivity.csv").open(encoding="utf-8-sig") as stream:
        nik = {(int(r["size_mm"]), int(r["frequency_hz"]), r["heart_scenario"], r["tissue"]): r
               for r in csv.DictReader(stream)}
    comparison = []
    for row in sensitivity:
        key = row["size_mm"], row["frequency_hz"], row["heart_scenario"], row["tissue"]
        if key not in nik:
            continue
        other = nik[key]
        assert np.isclose(row["rho_ohm_m"], float(other["rho_ohm_m"]))
        comparison.append(dict(
            size_mm=key[0], frequency_hz=key[1], heart_scenario=key[2], tissue=key[3],
            U1_dZ_dlogrho_ohm=float(other["dZ_dlogrho_ohm"]),
            U2_dZ_dlogrho_ohm=row["dZ_dlogrho_ohm"],
        ))
    assert len(comparison) == 180
    write_csv("comparison_U1_U2.csv", comparison)
    sources = [WORK / "plan.local.json", WORK / "worker_1.local.json", WORK / "worker_2.local.json",
               WORK / "derivative_qc.local.json", HERE / "run.py", Path(__file__),
               HERE.parent / "bmstu_five_tissue_pilot_20261110/prepare.py",
               HERE.parent / "bmstu_five_tissue_pilot_20261110/bmstu_five_tissue_pilot.m",
               HERE.parent / "bmstu_all_sizes_20261110/bmstu_all_sizes.m",
               HERE.parents[2] / "MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m"]
    verification = dict(
        participant="У2", verified_forward_cases=len(rows), verified_sensitivities=len(sensitivity),
        finite_difference_checked_sizes_mm=[50, 110, 140],
        finite_difference_checked_frequency_hz=50000, finite_difference_checked_heart_scenario="blood_proxy",
        finite_difference_checked_derivatives=len(fd_error),
        max_finite_difference_error_logrho_ohm=max(fd_error),
        max_quadrature_difference_Z_ohm=max(integration_z),
        max_quadrature_difference_J_logrho_ohm=max(integration_j),
        quadrature_rules=[1024, 4096], global_mesh_convergence_proven=False,
        source_sha256={str(path.relative_to(HERE.parents[2])): digest(path) for path in sources},
    )
    (HERE / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    print("Main scenario, linear mOhm response to +1% rho")
    for row in rows:
        if row["frequency_hz"] == 50000 and row["heart_scenario"] == "blood_proxy":
            print(row["L_mm"], np.array(row["J_logrho_ohm"])*10)
    print(json.dumps(conditions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
