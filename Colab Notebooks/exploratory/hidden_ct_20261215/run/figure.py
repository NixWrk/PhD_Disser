"""Plot of aggregate errors. All scales are fixed across the two transitions."""

from inputs import RUN, WORK, rows
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def render():
    tab = rows(RUN / "prior.csv")
    centers = rows(RUN / "transitions.csv")
    ink = "#182d42"
    accent = "#007065"
    warm = "#b34821"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "svg.fonttype": "none",
            "svg.hashsalt": "SKT1",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.975, bottom=0.22, top=0.72, wspace=0.10)
    fig.text(
        0.035,
        0.91,
        "Как граница поиска влияет на оценку изменения объёма ЛЖ",
        size=16,
        weight="bold",
    )
    fig.text(
        0.035,
        0.835,
        "Неподвижная сфера, два отведения, допуск 1 мОм. В каждой паре наблюдения одни и те же.",
        size=11,
    )
    for ax, idx in zip(axes, ["1", "11"]):
        cases = [
            x for x in tab if x["shape"] == "sphere" and x["motion"] == "0" and x["start"] == idx
        ]
        assert len(cases) == 4
        target = float(next(x["LV_ml"] for x in centers if x["start"] == idx))
        ax.set_title(f"{idx} → {cases[0]['stop']} % R–R", fontweight="bold", color=ink, size=12)
        ax.axvline(0, color="#718591", lw=1, ls="--")
        ax.axvline(target, color=warm, lw=2)
        for k, r in enumerate(cases):
            y = 3 - k
            color = accent if k == 2 else "#446887"
            ax.plot(
                [float(r["low_ml"]), float(r["high_ml"])],
                [y, y],
                color=color,
                lw=4,
                solid_capstyle="round",
            )
            ax.plot(float(r["estimate_ml"]), y, "o", mec="white", mew=1.5, ms=11, color=color)
            err = float(r["err_ml"])
            ax.text(
                28,
                y,
                f"{err:+.2f}".replace(".", ",").replace("-", "−"),
                ha="right",
                va="center",
                color=color,
                size=10,
                weight="bold",
            )
        ax.set_yticks(range(4), ["±120 мл", "±90 мл", "±60 мл", "±45 мл"])
        ax.set_xticks([-60, -40, -20, 0, 20])
        ax.set_xlim(-64, 31)
        ax.set_ylim(-0.45, 3.55)
        ax.set_xlabel("Изменение объёма ЛЖ, мл")
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Предел изменения\nобъёма сердца", labelpad=9)
    fig.legend(
        [
            Line2D([], [], lw=4, color="#446887"),
            Line2D([], [], marker="o", ms=9, lw=0, color="#446887"),
            Line2D([], [], lw=2, color=warm),
        ],
        ["Совместимый интервал", "Середина", "По маске ЛЖ"],
        loc="lower left",
        bbox_to_anchor=(0.025, 0.018),
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    fig.text(0.973, 0.053, "Справа указана ошибка середины в мл", ha="right", size=10)
    with (RUN / "intervals.svg").open("w", encoding="utf-8", newline="\n") as svg:
        fig.savefig(svg, format="svg", metadata={"Date": None})
    path = RUN / "intervals.svg"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8", newline="\n")
    fig.savefig(WORK / "figure.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    render()
