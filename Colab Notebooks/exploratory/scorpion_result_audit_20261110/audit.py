"""Recompute only baseline and pulsatile tissue resistivities from saved data."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORT = ROOT / "Colab Notebooks/Отчёт_ГПХ_РНЦХ"
OLD = REPORT / "calculation_20261109_fem_sv"
PAIR = REPORT / "calculation_20261109_two_lateral_fem"
PINS = {}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    PINS[path.relative_to(ROOT).as_posix()] = sha(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def state(result, signal):
    job, fit = result["job"], result["fit"]
    np.testing.assert_allclose(result["phase_rr"], np.arange(200)/200, atol=1e-12, rtol=0)
    records = [next(r for r in signal if r["case_id"] == case) for case in job["case_ids"]]
    j = np.asarray([r["J_b_logrho"][:2] for r in fit["baseline"]])
    y = np.asarray([r["signal"]["lateral"]["delta_Z_from_QRS_ohm"] for r in records])
    u = np.linalg.lstsq(j, y, rcond=None)[0]
    np.testing.assert_allclose(u, result["dlogrho_FEM"], atol=1e-10, rtol=1e-9)
    rho0 = np.asarray(fit["rho_ohm_m"][:2])
    delta = rho0[:, None]*np.expm1(u)
    return dict(j=j, y=y, u=u, delta=delta, records=records)


def main():
    frozen = read(PAIR / "numeric_audit.json")
    assert sha(PAIR / "numeric_audit.json") == "8bf7bf48b9ee549984c9c2836c3c6ad89c753f4de32254ffec2e417b451567a1"
    all_signals = read(OLD / "exploratory/signals.json")["subjects"]
    pair_signals = read(PAIR / "exploratory/signals.json")["subjects"]
    with (PAIR / "scenario_comparison.csv").open(encoding="utf-8-sig") as stream:
        previous = {(r["participant"], r["scenario"]): r for r in csv.DictReader(stream)}
    PINS[(PAIR / "scenario_comparison.csv").relative_to(ROOT).as_posix()] = sha(PAIR / "scenario_comparison.csv")
    cases, phases, profiles, traces = [], [], [], []
    for subject, code in (("nik", "У1"), ("georg", "У2")):
        records = all_signals[subject]["records"]
        selected = pair_signals[subject]["records"]
        for record in selected:
            original = next(r for r in records if r["record_id"] == record["record_id"])
            assert record == original
            source = ROOT / record["source_relative_path"]
            assert sha(source) == record["source_sha256"]
            PINS[source.relative_to(ROOT).as_posix()] = sha(source)
        results = {
            "multiple_records_previous_bounds": read(OLD / f"exploratory/fem/{subject}_F2_H1.35.json"),
            "two_records_previous_bounds": read(PAIR / f"exploratory/fem/{subject}_two_lateral_narrow_H1.35.json"),
            "two_records_technical_bounds": read(PAIR / f"exploratory/fem/{subject}_two_lateral_H1.35.json"),
        }
        reference = next(s for s in frozen["subjects"] if s["participant_code"] == code)
        for name, result in results.items():
            s = state(result, records)
            fit = result["fit"]
            pred = {r["case_id"]: r["Z_b_ohm"] for r in fit["baseline"]}
            rmse = float(np.sqrt(np.mean([(pred[r["case_id"]]-r["signal"]["lateral"]["Z0_ohm"])**2 for r in selected])))
            np.testing.assert_allclose(rmse, float(previous[code, name]["RMSE_same_selected_pair_ohm"]), rtol=1e-9, atol=1e-8)
            rho0 = np.asarray(fit["rho_ohm_m"][:2])
            inv = np.linalg.pinv(s["j"])
            case = dict(participant=code, scenario=name, n_records=len(s["records"]),
                rho_soft_ohm_m=rho0[0], rho_lung_ohm_m=rho0[1],
                RMSE_same_pair_ohm=rmse,
                condition_Jb=float(np.linalg.cond(s["j"])),
                lung_column_norm_ohm=float(np.linalg.norm(s["j"][:, 1])),
                max_abs_delta_logrho=float(abs(s["u"]).max()),
                pulse_fit_RMSE_ohm=float(np.sqrt(np.mean((s["j"]@s["u"]-s["y"])**2))),
                inverse_lung_gain_l2_per_ohm=float(np.linalg.norm(inv[1])),
                validated=False)
            for k, tissue in enumerate(("soft", "lung")):
                case[f"delta_rho_{tissue}_min_ohm_m"] = s["delta"][k].min()
                case[f"delta_rho_{tissue}_max_ohm_m"] = s["delta"][k].max()
            cases.append(case)
            for idx in range(s["u"].shape[1]):
                traces.append(dict(participant=code, scenario=name, phase_rr=idx/200,
                    delta_logrho_soft=s["u"][0, idx], delta_logrho_lung=s["u"][1, idx],
                    delta_rho_soft_ohm_m=s["delta"][0, idx], delta_rho_lung_ohm_m=s["delta"][1, idx]))
            for p, idx in ((.1, 20), (.4, 80)):
                control = next(r for r in result["property_controls"] if abs(r["phase_rr"]-p) < 1e-10)
                base = fit["baseline"]
                direct_b = np.asarray([r["Z_b_ohm"]-b["Z_b_ohm"] for r, b in zip(control["rows"], base)])
                linear_b = s["j"]@s["u"][:, idx]
                phases.append(dict(participant=code, scenario=name, phase_rr=p,
                    delta_logrho_soft=s["u"][0, idx], delta_logrho_lung=s["u"][1, idx],
                    delta_rho_soft_ohm_m=s["delta"][0, idx], delta_rho_lung_ohm_m=s["delta"][1, idx],
                    max_direct_minus_linear_lateral_ohm=float(abs(direct_b-linear_b).max()),
                    max_direct_minus_measured_lateral_ohm=float(abs(direct_b-s["y"][:, idx]).max()),
                    linearization_relative_l2=float(np.linalg.norm(direct_b-linear_b)/np.linalg.norm(linear_b)),
                    example_1mOhm_l2_error_lung_linearized_ohm_m=.001*rho0[1]*np.linalg.norm(inv[1]),
                    error_example_is_not_measured_noise=True))
        for row in reference["bound_profile"]["profile"]:
            profiles.append(dict(participant=code, rho_lung_fixed_ohm_m=row["rho_lung_ohm_m"],
                fitted_rho_soft_ohm_m=row["rho_soft_ohm_m"], RMSE_ohm=row["rmse_ohm"],
                soft_lower_ohm_m=.1, soft_upper_ohm_m=100, local_not_global=True))
    for name, rows in (("case_comparison.csv", cases), ("pulse_direct_checks.csv", phases),
                       ("bound_profiles.csv", profiles), ("pulse_tissue_traces.csv", traces)):
        write_csv(name, rows)
    PINS[Path(__file__).relative_to(ROOT).as_posix()] = sha(__file__)
    (HERE / "verification.json").write_text(json.dumps(dict(
        status="saved_tissue_arithmetic_reproduced_not_physiological_validation", verified_cases=len(cases),
        fixed_raw_record_hashes_checked=4, verified_phase_controls=len(phases),
        electrode_placements_held_fixed=True, source_sha256=PINS), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(cases=cases, phase_controls=phases), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
