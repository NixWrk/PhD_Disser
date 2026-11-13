"""Compare separate and merged fat at the same fixed 50 kHz scenario."""
import json
from pathlib import Path
import numpy as np

from run import WORK, HERE
from summarize import digest, read, write_csv


def main():
    separate = [r for i in (1, 2) for r in read(WORK / f"worker_{i}.local.json")["rows"]
                if r["frequency_hz"] == 50000 and r["heart_scenario"] == "blood_proxy"]
    separate = {r["L_mm"]: r for r in separate}
    plan = read(WORK / "plan.local.json")
    reference = read(plan["reference_path"])
    observed = {r["size_mm"]: r["observed_Z_ohm"] for r in reference["answers"]}
    merged = []
    for i in (1, 2):
        result = read(WORK / f"merged_fat_{i}.local.json")
        assert result["control_sha256"] == digest(WORK / "merged_fat_plan.local.json")
        assert result["pilot_plan_sha256"] == digest(WORK / "plan.local.json")
        assert result["mesh_sha256"] == reference["identity"]["mesh_sha256"]
        merged.extend(result["rows"])
    merged.sort(key=lambda r: r["L_mm"])
    assert [r["L_mm"] for r in merged] == list(range(50, 141, 10))
    table = []
    for row in merged:
        base = separate[row["L_mm"]]
        assert row["rho_ohm_m"] == base["rho_ohm_m"][:4]+[base["rho_ohm_m"][0]]
        assert row["qc"]["system_relative_residual"] < 1e-7
        assert row["qc"]["reciprocity_ohm"] < 1e-7
        j = row["J_logrho_ohm"]
        s0 = base["absolute_ohm_per_ohm_m"][1]
        s1 = row["absolute_ohm_per_ohm_m"][1]
        table.append(dict(size_mm=row["L_mm"], measured_Z_ohm=observed[row["L_mm"]],
            separate_Z_ohm=base["Z_ohm"], merged_Z_ohm=row["Z_ohm"],
            separate_lung_dZ_drho=s0, merged_lung_dZ_drho=s1,
            lung_sensitivity_change_pct=100*(s1/s0-1),
            merged_soft_with_fat_dZ_dlogrho_ohm=j[0]+j[4],
            merged_lung_dZ_dlogrho_ohm=j[1]))
    write_csv("merged_fat_comparison.csv", table)
    sources = [WORK / f"merged_fat_{i}.local.json" for i in (1, 2)]
    sources += [WORK / "merged_fat_plan.local.json", Path(__file__)]
    result = dict(participant="У2", frequency_hz=50000, heart_scenario="blood_proxy",
        merged_common_rho_ohm_m=merged[0]["rho_ohm_m"][0], common_rho_fitted=False,
        separate_base_rmse_ohm=float(np.sqrt(np.mean([(r["separate_Z_ohm"]-r["measured_Z_ohm"])**2 for r in table]))),
        merged_base_rmse_ohm=float(np.sqrt(np.mean([(r["merged_Z_ohm"]-r["measured_Z_ohm"])**2 for r in table]))),
        lung_sensitivity_change_pct_min=min(r["lung_sensitivity_change_pct"] for r in table),
        lung_sensitivity_change_pct_max=max(r["lung_sensitivity_change_pct"] for r in table),
        source_sha256={p.relative_to(HERE.parents[2]).as_posix(): digest(p) for p in sources})
    (HERE / "merged_fat_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
