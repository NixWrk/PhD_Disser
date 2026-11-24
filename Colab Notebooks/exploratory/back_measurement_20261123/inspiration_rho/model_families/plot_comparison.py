"""Plot the primary bounded lung fits and held-out 200-mm errors from comparison.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from compare_methods import METHOD_NAMES, POSITIONS, ROOT, read_csv, russian_number


SHORT_LABELS = (
    "Два слоя, общее ρ",
    "Два слоя, последовательная смесь",
    "Два слоя, параллельная смесь",
    "Три слоя, жир / мягкие ткани / лёгкое",
    "Те же слои, полная толщина стенки",
    "Три слоя, мягкие ткани / жир / лёгкое",
    "Три слоя, конечная толщина лёгкого",
    "На 60 мм однородная среда, далее два слоя",
    "FEM, общее ρ",
    "FEM, разные ρ при заданном отношении",
    "На 60 мм однородная среда, далее FEM",
)
OUTPUT = ROOT.parents[4] / "MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/model_families"


def draw():
    rows = {(r["model"], r["participant"], r["posture"]): r for r in read_csv(ROOT / "comparison.csv")
            if float(r["lung_upper_ohm_m"]) == 17}
    groups = [[rows[model, u, pos] for u, pos in POSITIONS] for model in METHOD_NAMES]
    errors = np.array([[float(r["error200_percent"]) for r in group] for group in groups])
    vmax = int(np.ceil(np.max(np.abs(errors)) / 10)) * 10
    cmap = LinearSegmentedColormap.from_list("signed_error", ("#245484", "#f8fafb", "#ac4920"))
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.9), dpi=155)
    fig.subplots_adjust(left=.34, right=.98, bottom=.19, top=.80, wspace=.13)
    fig.suptitle("Задние сборки на вдохе", x=.035, y=.973, ha="left", fontsize=19)
    for ax, title in ((left, "ρ лёгких, Ом·м"), (right, "Ошибка прогноза на 200 мм, %")):
        ax.set_title(title, fontsize=12, pad=14)
        ax.set_xticks(range(4), ("У1, сидя", "У1, лёжа", "У2, сидя", "У2, лёжа"), fontsize=9)
        ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=5)
        ax.set_ylim(len(groups)-.5, -.5)
        ax.set_xlim(-.5, 3.5)
        for border in ax.spines.values():
            border.set_visible(False)
        for y in (list(METHOD_NAMES).index("pure_fem_common") - .5, list(METHOD_NAMES).index("mixed_flat60_fem") - .5):
            ax.axhline(y, color="#68747a", linewidth=1.1)
    left.set_facecolor("#f2f4f4")
    left.set_yticks(range(len(SHORT_LABELS)), SHORT_LABELS, fontsize=9.5)
    right.set_yticks([])
    right.imshow(errors, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    for i, group in enumerate(groups):
        for j, r in enumerate(group):
            suffix = {"upper": " ↑", "lower": " ↓", "interior": ""}[r["lung_solution"]]
            left.text(j, i, russian_number(float(r["rho_lung_ohm_m"])) + suffix, ha="center", va="center", fontsize=10)
            right.text(j, i, russian_number(errors[i,j], 1, signed=True),
                       color="white" if abs(errors[i,j]) > .63*vmax else "#18212a", ha="center", va="center", fontsize=10)
    fig.text(.035, .112, "↓ Минимум на нижней границе.    ↑ Минимум на заданной верхней границе 17 Ом·м.", fontsize=10)
    fig.text(.035, .063, "Для подбора ρ лёгких использованы 100 и 140 мм. Положительная ошибка означает завышение импеданса на 200 мм.", fontsize=10)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "сравнение_ρ_и_прогноза_200мм.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
