"""Compare the sequential 3D fit with the fixed-lung 3D and sequential flat fits."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
SERIES = HERE.parent
OUTPUT = (
    HERE.parents[4] / "MATLAB_TRKG4_real_subjects" / "output" / "exploratory"
    / "back_measurement_20261123" / "inspiration_rho" / "sequential_lung"
)
GROUPS = [(p, pos) for p in ("U1", "U2") for pos in ("seated", "lying")]
SIZES = (60, 100, 140, 200)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(rows, columns):
    keyed = {tuple(r[field] for field in columns): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate records keyed by {columns}")
    return keyed


def check_profiles(fields):
    fits = indexed(records(HERE / "lung_fits.csv"), ("participant", "posture"))
    if set(fits) != set(GROUPS):
        raise ValueError("Expected four separate lung fits")
    profile = records(HERE / "lung_profile.csv")
    for group, fit in fits.items():
        if fit["result_complete"] != "True" or fit["holdout200_used_for_selection"] != "False":
            raise ValueError(f"Incomplete fit or unexpected selection data for {group}")
        fitted_rho = float(fit["rho_lung_ohm_m"])
        train = [fields[(*group, str(size))] for size in (100, 140)]
        selected_error = sum((float(row["predicted_Z_ohm"]) - float(row["measured_Z_ohm"])) ** 2 for row in train)
        knots = [row for row in profile if (row["participant"], row["posture"]) == group]
        has_selected = False
        for row in knots:
            errors = [float(row[f"Z{size}_ohm"]) - float(field["measured_Z_ohm"])
                      for size, field in zip((100, 140), train)]
            sse = sum(e ** 2 for e in errors)
            slope = 2 * sum(e * float(row[f"j_lung{size}_ohm"]) for e, size in zip(errors, (100, 140)))
            if not (math.isclose(sse, float(row["objective_ohm2"]), rel_tol=1e-9, abs_tol=1e-8)
                    and math.isclose(slope, float(row["gradient_logrho_ohm2"]), rel_tol=1e-9, abs_tol=1e-8)):
                raise ValueError(f"Profile deviates from the two-size criterion for {group}")
            rho = float(row["rho_lung_ohm_m"])
            if math.isclose(rho, fitted_rho, rel_tol=1e-10):
                has_selected = math.isclose(sse, selected_error, rel_tol=1e-9, abs_tol=1e-8)
            # At an unresolved boundary the reported reference prediction uses
            # the primary search interval. Exterior probes are diagnostics.
            if (row["outside_primary_interval"] == "False" and sse + 1e-6 < selected_error):
                raise ValueError(f"A checked primary point has a lower objective for {group}")
        if not has_selected:
            raise ValueError(f"No solved profile point reproduces the selected fields for {group}")


def compare():
    keys = ("participant", "posture", "size_mm")
    updated = indexed(records(HERE / "lung_fields.csv"), keys)
    reference = indexed(
        [r for r in records(SERIES / "fem60_fields.csv") if r["scenario"] == "common_absolute"],
        keys,
    )
    flat = indexed(
        [r for r in records(SERIES / "flat_fits.csv") if r["model"] == "sequential60_then100140"],
        keys[:2],
    )
    diagnostic_path = HERE / "lung_diagnostic_fields.csv"
    external = {}
    if diagnostic_path.exists():
        control_rows = [r for r in records(diagnostic_path) if r["size_mm"] == "200"]
        external = indexed(control_rows, keys[:2])
    expected = {(p, pos, str(size)) for p, pos in GROUPS for size in SIZES}
    if set(updated) != expected or set(reference) != expected or set(flat) != set(GROUPS):
        raise ValueError("Expected all four sizes in each of the four participant/posture groups")
    check_profiles(updated)

    residuals = {}
    summary = []
    for group in GROUPS:
        actual, initial, fitted = {}, {}, {}
        for size in SIZES:
            key = (*group, str(size))
            actual[size] = float(reference[key]["measured_Z_ohm"])
            if not math.isclose(float(updated[key]["measured_Z_ohm"]), actual[size], rel_tol=0, abs_tol=1e-7):
                raise ValueError(f"Measured impedance changed for {key}")
            for name in ("rho_soft_ohm_m", "rho_fat_ohm_m", "rho_bone_ohm_m", "rho_heart_ohm_m"):
                if float(updated[key][name]) != float(reference[key][name]):
                    raise ValueError(f"Fixed tissue property {name} changed for {key}")
            initial[size] = float(reference[key]["predicted_Z_ohm"]) - actual[size]
            fitted[size] = float(updated[key]["predicted_Z_ohm"]) - actual[size]
        original_rms = math.hypot(initial[100], initial[140]) / math.sqrt(2)
        new_rms = math.hypot(fitted[100], fitted[140]) / math.sqrt(2)
        if abs(initial[60]) > 1.01e-5 or new_rms > original_rms + 1e-6:
            raise ValueError(f"Stage 1 or stage 2 consistency failed for {group}")
        flat_error = float(flat[group]["test_200_error_ohm"])
        if not math.isclose(float(flat[group]["test_200_predicted_ohm"]) - actual[200], flat_error,
                            rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Flat-model control uses a different measurement for {group}")
        diagnostic_rho = diagnostic_prediction = diagnostic_percent = None
        if group in external:
            row = external[group]
            if float(row["measured_Z_ohm"]) != actual[200] or row["solution_role"] != "external_boundary_diagnostic":
                raise ValueError(f"Invalid external boundary control for {group}")
            diagnostic_rho = float(row["rho_lung_ohm_m"])
            diagnostic_prediction = float(row["predicted_Z_ohm"])
            diagnostic_percent = 100 * (diagnostic_prediction - actual[200]) / actual[200]
        summary.append(dict(
            participant=group[0], posture=group[1],
            rho_common_60_ohm_m=float(updated[(*group, "60")]["rho_soft_ohm_m"]),
            rho_lung_100_140_ohm_m=float(updated[(*group, "100")]["rho_lung_ohm_m"]),
            lung_fit_status=updated[(*group, "100")]["fit_status"],
            fixed_lung_fit_100_140_rmse_ohm=original_rms,
            fitted_lung_fit_100_140_rmse_ohm=new_rms,
            return_60_error_ohm=fitted[60],
            fitted_lung_100_error_ohm=fitted[100], fitted_lung_140_error_ohm=fitted[140],
            measured_200_ohm=actual[200],
            fitted_lung_predicted_200_ohm=actual[200] + fitted[200],
            fixed_lung_200_error_ohm=initial[200],
            fixed_lung_200_error_percent=100 * initial[200] / actual[200],
            fitted_lung_200_error_ohm=fitted[200],
            fitted_lung_200_error_percent=100 * fitted[200] / actual[200],
            external_diagnostic_rho_lung_ohm_m=diagnostic_rho,
            external_diagnostic_predicted_200_ohm=diagnostic_prediction,
            external_diagnostic_200_error_percent=diagnostic_percent,
            flat_sequential_200_error_ohm=flat_error,
            flat_sequential_200_error_percent=100 * flat_error / actual[200],
        ))
        residuals[group] = (initial, fitted)
    return summary, residuals


def plot(residuals, summary):
    colors = ("#737c86", "#096485")
    positions = range(len(SIZES))
    peak = max(abs(y) for pair in residuals.values() for series in pair for y in series.values())
    ylim = max(5, math.ceil(peak / 5) * 5)
    fig, panels = plt.subplots(2, 2, figsize=(8.6, 5.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=.115, right=.98, bottom=.13, top=.78, hspace=.18, wspace=.11)
    for ax, case, (participant, posture) in zip(panels.flat, summary, GROUPS):
        initial, fitted = residuals[participant, posture]
        ax.axvspan(2.66, 3.34, color="#e9f1f4", lw=0, zorder=0)
        ax.axhline(0, lw=.85, color="#56616a")
        for x, size in zip(positions, SIZES):
            ax.plot([x - .075, x + .075], [initial[size], fitted[size]], lw=1.1, color="#8e9ca4")
            ax.scatter(x - .075, initial[size], s=32, marker="o", color="white",
                       edgecolor=colors[0], linewidth=1.4, zorder=3)
            ax.scatter(x + .075, fitted[size], s=34, marker="D", color=colors[1], zorder=4)
        label = f"У{participant[-1]}, " + ("сидя" if posture == "seated" else "лёжа")
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold", pad=4)
        rho = case["rho_lung_100_140_ohm_m"]
        if case["lung_fit_status"].startswith("boundary_minimum"):
            parameter = f"граница {rho:g} Ом·м"
        else:
            parameter = f"ρ лёгких {rho:.2f} Ом·м".replace(".", ",")
        ax.set_title(parameter, loc="right", fontsize=9, color=colors[1], pad=5)
        ax.set(xlim=(-.36, 3.36), ylim=(-ylim, ylim), xticks=list(positions), xticklabels=SIZES)
        ax.grid(axis="y", color="#dce2e5", linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Отклонение расчётного импеданса от измеренного", fontsize=15, y=.98)
    fig.text(.5, .91, "Частота 100 кГц. На 200 мм проверен прогноз.", ha="center", fontsize=10)
    handles = [
        Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
               markeredgecolor=colors[0], label="Исходное ρ лёгких 9,315 Ом·м"),
        Line2D([], [], linestyle="none", marker="D", color=colors[1], label="ρ лёгких по 100 и 140 мм"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .898),
               ncol=2, frameon=False, fontsize=10)
    fig.supxlabel("Размер задней электродной сборки, мм", fontsize=11, y=.045)
    fig.supylabel("Расчёт минус измерение, Ом", fontsize=11, x=.018)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "residuals.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    summary, residuals = compare()
    with (HERE / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    plot(residuals, summary)
