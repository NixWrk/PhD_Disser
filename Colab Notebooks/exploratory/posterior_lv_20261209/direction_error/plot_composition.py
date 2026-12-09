"""Plot within-beat changes at the three observed CT phases. Run after composition_check.py."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent


def main():
    with (HERE/"composition_volumes.csv").open(encoding="utf-8-sig") as file:
        rows = [r for r in csv.DictReader(file) if r["rr"] == "2"]
    phase = np.array([int(r["pct"]) for r in rows])
    if tuple(phase) != (1, 11, 21):
        raise ValueError("Expected the three original holdout frames")
    plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.3))
    fig.subplots_adjust(left=.085, right=.985, bottom=.31, top=.80, wspace=.34)
    colors = ("#00677F", "#B6462D", "#575086")
    axes[0].set_title("Изменения объёмов", loc="left")
    axes[1].set_title("Изменения доли крови", loc="left")
    groups = [
        ("Изменение от кадра 1 %, мл",
         [("blood_in_heart_ml","Кровь четырёх камер"), ("myocardium_label_in_heart_ml","Размеченный миокард"),
          ("whole_ml","Целое сердце")],1),
        ("Изменение от кадра 1 %, п. п.",
         [("labelled_blood_and_myocardium","Среди крови и размеченного миокарда"),
          ("full_heart_with_effective_remainder","Во всём контуре сердца"),
          ("fixed_anchor_myocardial_label","При объёме миокарда опорного кадра")],100),
    ]
    for ax, (unit, fields, factor) in zip(axes, groups):
        ax.axhline(0, color="#727272", linewidth=.8)
        ax.grid(axis="y", alpha=.2)
        for (field, label), color, marker in zip(fields, colors, ("o", "s", "^")):
            values = np.array([float(r[field]) for r in rows])
            ax.plot(phase, factor*(values-values[0]), marker=marker, linewidth=1.8, markersize=6,
                    color=color, label=label)
        ax.set_xticks(phase)
        ax.set_xlabel("Фаза второго R–R, %")
        ax.set_ylabel(unit)
        ax.legend(loc="upper left", bbox_to_anchor=(0,-.24), frameon=False, fontsize=9)
    fig.suptitle("Начало второго R–R у Ника по трём кадрам КТ", fontsize=15, x=.085, ha="left", y=.96)
    fig.savefig(HERE/"composition_by_phase.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
