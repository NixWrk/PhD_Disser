"""Check the completed pilot and export anonymous numerical tables and figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

from prepare import WORK, core, read

HERE = Path(__file__).resolve().parent
PULSE = HERE.parent / "bmstu_pulse_20261107/delta_rho_bmstu.csv"
TISSUES = ["Мягкие ткани", "Лёгкие", "Кость", "Сердце", "Жир"]


def table(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=180)
    fig.savefig(HERE / f"{name}.svg")
    plt.close(fig)


def sensitivity_plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained")
    plots = [
        ("absolute_ohm_per_ohm_m", "Абсолютная, Ом/(Ом·м)"),
        ("relative_elasticity", "Относительная, % изменения Z на 1 % изменения ρ"),
    ]
    for ax, (key, title) in zip(axes, plots):
        values = np.array([row[key] for row in rows])
        max_value = np.max(np.abs(values))
        norm = SymLogNorm(linthresh=max_value / 1000, vmin=-max_value, vmax=max_value)
        ax.imshow(values, cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_xticks(range(5), TISSUES)
        ax.set_yticks(range(3), [f"{r['L_mm']} мм" for r in rows])
        ax.set_title(title, fontsize=11)
        for i, j in np.ndindex(values.shape):
            value = values[i, j]
            color = "white" if abs(norm(value)-.5) > .35 else "#15202b"
            digits = f"{value:.8f}".rstrip("0").rstrip(".") if abs(value) < 1e-4 else f"{value:.4g}"
            ax.text(j, i, digits.replace(".", ","), color=color, ha="center", va="center",
                    fontweight="semibold", fontsize=11)
        ax.tick_params(length=0)
    fig.suptitle("Чувствительность боковых сборок к пяти тканям\nМГТУ, У1 · 50 кГц · ρ сердца 1,35 Ом·м",
                 fontsize=14)
    save_plot(fig, "sensitivity")


def heart_plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    for ax, subset in zip(axes, (rows[:3], rows[3:6])):
        for row in subset:
            curve = sorted([(0, 0), *[(100*h["fractional_change"], 1000*h["delta_Z_ohm"])
                                    for h in row["heart"]]])
            ax.plot(*zip(*curve), marker="o", label=f"{row['L_mm']} мм")
        ax.axhline(0, color="#4b5563", linewidth=.7)
        ax.axvline(0, color="#4b5563", linewidth=.7)
        ax.set_xlabel("Изменение ρ сердца, %")
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_title(f"Базовое ρ сердца {subset[0]['rho_ohm_m'][3]:.3g}".replace(".", ",") + " Ом·м")
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Изменение бокового импеданса, мОм")
    axes[0].legend()
    fig.suptitle("Влияние ρ сердца при неизменной геометрии\nМГТУ, У1 · прямые расчёты при 50 кГц")
    save_plot(fig, "heart_response")


def main():
    p = read(WORK / "plan.local.json")
    one = read(WORK / "cpu_one.local.json")
    two = [read(WORK / f"cpu_two_{i}.local.json") for i in (1,2)]
    assert all(x["identity"] == one["identity"] for x in two)
    q = read(WORK / "derivative_qc.local.json")
    assert q["identity"] == one["identity"]
    rows = one["rows"]
    assert [r["task"] for r in rows] == list(range(1,13))
    concurrent = sorted((r for x in two for r in x["rows"]), key=lambda r: r["task"])
    assert [r["task"] for r in concurrent] == list(range(1,13))
    max_diff = 0.
    for a,b in zip(rows, concurrent):
        va = np.r_[a["Z_ohm"], a["J_logrho_ohm"], [h["delta_Z_ohm"] for h in a["heart"]]]
        vb = np.r_[b["Z_ohm"], b["J_logrho_ohm"], [h["delta_Z_ohm"] for h in b["heart"]]]
        max_diff = max(max_diff, float(np.max(abs(va-vb))))
        np.testing.assert_allclose(va,vb,atol=1e-8,rtol=1e-8)
    fd_error = 0.
    q_error_Z = 0.
    q_error_J = 0.
    for a in q["rows"]:
        fd = np.asarray(a["finite_difference_logrho_ohm"])
        j = np.asarray(a["J_logrho_ohm"])
        fd_error = max(fd_error,float(np.max(abs(fd-j))))
        q_error_Z = max(q_error_Z,abs(a["qc"]["coarse_Z_ohm"]-a["Z_ohm"]))
        q_error_J = max(q_error_J,float(np.max(abs(np.array(a["qc"]["coarse_J_logrho_ohm"])-j))))
    with PULSE.open(encoding="utf-8-sig") as stream:
        pulse = {int(r["size_mm"]): float(r["delta_Z_median_ohm"])
                 for r in csv.DictReader(stream) if r["subject_alias"]=="nik"}
    prepared = read(WORK/"prepare_stage.local.json")["workers"][0]["name"]
    base = {x["L_mm"]:x["observed_Z_ohm"] for x in read(WORK/f"{prepared}.local.json")["controls"]}
    sensitivities = []
    heart = []
    for row in rows:
        L = row["L_mm"]
        context = dict(size_mm=L, frequency_hz=row["frequency_hz"], heart_scenario=row["heart_scenario"],
                       modeled_Z_ohm=row["Z_ohm"], measured_Z_ohm=base[L])
        for k,name in enumerate(p["material_order"]):
            sensitivities.append(dict(**context, tissue=name, rho_ohm_m=row["rho_ohm_m"][k],
                dZ_drho_ohm_per_ohm_m=row["absolute_ohm_per_ohm_m"][k],
                relative_elasticity=row["relative_elasticity"][k], dZ_dlogrho_ohm=row["J_logrho_ohm"][k],
                linear_response_plus_one_pct_milliohm=row["linear_milliohm_per_plus_one_pct_rho"][k]))
        for h in row["heart"]:
            heart.append(dict(**context, rho_heart_ohm_m=row["rho_ohm_m"][3], **h,
                              measured_pulse_peak_to_peak_ohm=pulse[L],
                              percent_of_measured_pulse=100*abs(h["delta_Z_ohm"])/pulse[L]))
    gpu_final = WORK / "gpu_retry_stage.local.json"
    gpu = read(gpu_final if gpu_final.is_file() else WORK / "gpu_stage.local.json")
    for record in gpu["workers"]:
        f = WORK/f"{record['name']}.local.json"
        if record["exit_code"] != 0 or not f.exists():
            continue
        g = read(f)
        assert g["identity"] == one["identity"]
        a = g["rows"]
        if isinstance(a,list):
            a = a[0]
        b = rows[0]
        record["device"] = g["gpu"]
        record["baseline_seconds"] = a["qc"]["baseline_solve_seconds"]
        record["backslash_seconds"] = a["qc"]["gpu_backslash_seconds"]
        record["delta_Z_ohm"] = a["Z_ohm"]-b["Z_ohm"]
        record["max_delta_J_ohm"] = float(np.max(abs(np.asarray(a["J_logrho_ohm"])-b["J_logrho_ohm"])))
        record["agrees"] = bool(abs(record["delta_Z_ohm"])<=1e-7 and record["max_delta_J_ohm"]<=1e-7)
    metrics = dict(verified_cases=len(rows), verified_sensitivities=len(sensitivities),
        verified_heart_direct_cases=len(heart), max_cpu_process_difference_ohm=max_diff,
        max_central_difference_error_ohm=fd_error, max_integration_rule_difference_Z_ohm=q_error_Z,
        max_integration_rule_difference_J_ohm=q_error_J,
        cpu_one_wall_s=read(WORK/"cpu1_stage.local.json")["wall_s"],
        cpu_two_wall_s=read(WORK/"cpu2_stage.local.json")["wall_s"],
        cpu_one_solve_s=one["solve_seconds"], cpu_two_worker_solve_s=[x["solve_seconds"] for x in two],
        cpu_first_baseline_seconds=rows[0]["qc"]["baseline_solve_seconds"],
        cpu_one_peak_gib=read(WORK/"cpu_one_process.local.json")["peak_process_tree_rss_gib"],
        cpu_two_peak_gib=[read(WORK/f"cpu_two_{i}_process.local.json")["peak_process_tree_rss_gib"] for i in (1,2)],
        gpu=gpu, gpu_material_workers=p["gpu_workers"], gpu_material_sampling_s=p["gpu_sampling_wall_s"],
        material_preparation_s=p["preparation_wall_s"], material_cpu_check_elements=p["cpu_check_elements"],
        mesh_sha256=one["identity"]["mesh_sha256"], measured_pulse_csv_sha256=core.sha(PULSE))
    metrics["speedup"]=metrics["cpu_one_wall_s"]/metrics["cpu_two_wall_s"]
    table("sensitivity.csv",sensitivities)
    table("heart_response.csv",heart)
    sensitivity_plot(rows[:3])
    heart_plot(rows)
    (HERE/"verification.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
