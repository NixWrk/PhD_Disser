"""Check the 100/140 mm fit against the measured data, tabulate the 200 mm test and plot the profile."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
INSPIRATION = HERE.parents[1]
REPO = HERE.parents[5]
OUT = REPO / "MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/sequential_lung/bounded"
GROUPS = [(p, pose) for p in ("U1", "U2") for pose in ("seated", "lying")]
SIZES = (100, 140)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def get_profiles():
    initial = {
        (r["participant"], r["posture"], int(r["size_mm"])): r
        for r in read(INSPIRATION / "fem60_fields.csv") if r["scenario"] == "common_absolute"
    }
    profiles = {group: [] for group in GROUPS}
    for r in read(HERE / "bounded_profile.csv"):
        group = (r["participant"], r["posture"])
        rho = float(r["rho_lung_ohm_m"])
        wall = float(initial[(*group, 60)]["rho_soft_ohm_m"])
        upper = float(r["lung_upper_ohm_m"])
        if upper not in (12, 17, 30) or rho < wall - 1e-9 or rho > upper + 1e-9:
            raise ValueError(f"Out-of-range field for {group} at {rho}")
        error = [float(r[f"Z{s}_ohm"]) - float(initial[(*group, s)]["measured_Z_ohm"]) for s in SIZES]
        for e, s in zip(error, SIZES):
            if not math.isclose(e, float(r[f"residual{s}_ohm"]), abs_tol=1e-7):
                raise ValueError(f"Different experimental baseline at {group}, {s} mm")
        sse = sum(e * e for e in error)
        slope = 2 * sum(e * float(r[f"j_lung{s}_ohm"]) for e, s in zip(error, SIZES))
        if not (math.isclose(sse, float(r["objective_ohm2"]), abs_tol=1e-7, rel_tol=1e-8)
                and math.isclose(slope, float(r["gradient_logrho_ohm2"]), abs_tol=1e-7, rel_tol=1e-8)):
            raise ValueError(f"Profile differs from the 100/140 mm objective for {group}")
        if upper == 30:
            profiles[group].append((rho, *error))
    for group, points in profiles.items():
        points.sort()
        w = float(initial[(*group, 60)]["rho_soft_ohm_m"])
        for target in (w, 12, 17, 30):
            if not any(math.isclose(x[0], target, abs_tol=1e-8) for x in points):
                raise ValueError(f"Missing endpoint {target} in the profile for {group}")
    return profiles


def comparison(profiles):
    old = {
        (r["participant"], r["posture"], int(r["size_mm"])): r
        for r in read(INSPIRATION / "fem60_fields.csv") if r["scenario"] == "common_absolute"
    }
    keys = {(p, pose, u) for p, pose in GROUPS for u in (12, 17, 30)}
    cases = read(HERE / "bounded_fits.csv")
    fields = read(HERE / "bounded_fields.csv")
    idx = {(f["participant"], f["posture"], float(f["lung_upper_ohm_m"]), int(f["size_mm"])): f for f in fields}
    if len(cases) != len(keys) or len(fields) != 4 * len(keys) or len(idx) != len(fields):
        raise ValueError("Expected one four-size test for every posture and range")
    summary = []
    for fit in cases:
        p, pose = fit["participant"], fit["posture"]
        upper = float(fit["lung_upper_ohm_m"])
        keys.remove((p, pose, upper))
        rho = float(fit["rho_lung_ohm_m"])
        wall = float(old[p, pose, 60]["rho_soft_ohm_m"])
        if not (wall <= rho <= upper <= 30) or fit["result_complete"] != "True":
            raise ValueError(f"Incomplete or inadmissible solution for {(p, pose, upper)}")
        obs, pred, error = {}, {}, {}
        for s in (60, 100, 140, 200):
            row = idx[p, pose, upper, s]
            original = old[p, pose, s]
            obs[s], pred[s] = float(row["measured_Z_ohm"]), float(row["predicted_Z_ohm"])
            if not (obs[s] == float(original["measured_Z_ohm"]) and float(row["rho_lung_ohm_m"]) == rho
                    and row["mesh_sha256"] == original["mesh_sha256"]
                    and row["contacts_sha256"] == original["contacts_sha256"]):
                raise ValueError(f"Input changed for {(p, pose, upper, s)}")
            for k in ("rho_soft_ohm_m", "rho_fat_ohm_m", "rho_bone_ohm_m", "rho_heart_ohm_m"):
                if float(row[k]) != float(original[k]):
                    raise ValueError(f"Fixed property {k} differs for {(p, pose, upper, s)}")
            error[s] = pred[s] - obs[s]
        sse = error[100] ** 2 + error[140] ** 2
        if not math.isclose(sse, float(fit["objective_ohm2"]), rel_tol=1e-9, abs_tol=1e-7):
            raise ValueError(f"Selection differs from the two-size criterion for {(p, pose, upper)}")
        trial_errors = [e100 * e100 + e140 * e140 for r, e100, e140 in profiles[p, pose] if r <= upper]
        if sse > min(trial_errors) + 1e-6 or idx[p, pose, upper, 200]["role"] != "holdout":
            raise ValueError(f"Selected point or 200 mm holdout is inconsistent for {(p, pose, upper)}")
        summary.append(dict(
            participant=p, posture=pose, lung_upper_ohm_m=upper, rho_common_60_ohm_m=wall,
            rho_lung_100_140_ohm_m=rho, fit_boundary=fit["boundary"],
            rmse_100_140_ohm=math.sqrt(sse / 2), recheck_60_error_ohm=error[60],
            error_100_ohm=error[100], error_140_ohm=error[140], measured_200_ohm=obs[200],
            predicted_200_ohm=pred[200], error_200_ohm=error[200], error_200_percent=100 * error[200] / obs[200],
        ))
    summary.sort(key=lambda row: (GROUPS.index((row["participant"], row["posture"])), row["lung_upper_ohm_m"]))
    return summary


def plot(profiles):
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(8.7, 5.9))
    fig.subplots_adjust(top=.78, left=.11, right=.98, bottom=.135, hspace=.27, wspace=.13)
    peak_error = max(abs(e) for points in profiles.values() for row in points for e in row[1:])
    limit = 5 * math.ceil(peak_error / 5)
    for ax, (subject, pose) in zip(axes.flat, GROUPS):
        rhos, first, second = zip(*profiles[subject, pose])
        ax.axvspan(17, 30, facecolor="#eff2f4", zorder=0)
        ax.axvline(12, linestyle=":", color="#909aa5", lw=.85)
        ax.axvline(17, linestyle=":", color="#707d87", lw=.85)
        ax.axhline(0, lw=1, color="#46505b")
        ax.plot(rhos, first, label="100 мм", color="#175a76", marker="o", lw=1.6, ms=4.5)
        ax.plot(rhos, second, label="140 мм", color="#b14b16", marker="s", lw=1.6, ms=4)
        ax.set(xlim=(0, 31), ylim=(-limit, limit), xticks=[0, 5, 12, 17, 25, 30])
        ax.set_title("У" + subject[-1] + (", сидя" if pose == "seated" else ", лёжа"),
                     loc="left", fontsize=12, fontweight="bold")
        ax.grid(axis="y", lw=.55, color="#d9dfe3")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Невязка задних отведений при изменении ρ лёгких", y=.975, fontsize=15)
    fig.text(.5, .90, "Вертикальные линии обозначают 12 и 17 Ом·м. Серым выделена проверка до 30 Ом·м.",
             ha="center", fontsize=9.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(.5, .89), frameon=False)
    fig.supxlabel("Удельное сопротивление лёгких в расчёте, Ом·м", fontsize=11, y=.045)
    fig.supylabel("Расчёт минус измерение, Ом", fontsize=11, x=.013)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "lung_profile.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    profiles = get_profiles()
    summary = comparison(profiles)
    with (HERE / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    plot(profiles)
