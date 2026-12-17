"""Воспроизводимые условные примеры VIII. На диске сохраняется только сводка."""

import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .pulse_inverse import STATUS, Beat, Layout, Timing, fit, ranges, split
else:
    from pulse_inverse import STATUS, Beat, Layout, Timing, fit, ranges, split


OPERATOR = np.array([[1., .7, .705], [-.3, 1., .99], [.4, -.8, 1.3]])
TRUE = Timing((.1, .2, .4), 1.5)
SWAPPED = Timing((.1, .4, .2), 1.5)
AMPLITUDES = (.6, .7, .4)
TOLERANCES = (1e-8, .001, .01)


def generate(operator=OPERATOR, timing=TRUE):
    """Независимая формула сигнала в узлах гармоники. Не вызывает design."""
    def cycle(subject, number, period, a):
        phase = np.arange(80)[:, None] / 80 - timing.seconds(period) / period
        g = np.sin(np.pi * phase) ** 2
        g = g ** timing.gamma
        g = (g - g.mean(axis=0)) / np.ptp(g, axis=0)
        return Beat(subject, "test", number, Layout(period, 0., 80, operator),
                    operator @ (g * a).T)

    return (cycle("A", 1, .8, AMPLITUDES), cycle("A", 2, 1., AMPLITUDES),
            cycle("B", 1, .8, (.55, .6, .5)))


def cases():
    first, repeat, other = generate()
    data = split(first, repeat, other, hidden=2)
    yield "known", data, [TRUE]
    yield "gamma_1", data, [replace(TRUE, gamma=1.)]
    yield "shape", data, [replace(TRUE, gamma=g) for g in (1., 1.5, 2.)]
    for name, left, right in (
        ("local", (19, 20, 21), (39, 40, 41)),
        ("free", range(0, 80, 10), range(0, 80, 10)),
    ):
        choices = [Timing((.1, i / 100, j / 100), g)
                   for i, j, g in product(left, right, (1., 1.5, 2.))]
        yield name, data, choices
    yield "fraction", data, [Timing((.125, .25, .5), 1.5, "fraction")]
    yield "swapped", data, [SWAPPED]
    yield "one_tick", data, [Timing((.1, .21, .4), 1.5)]
    shifted = replace(first, layout=replace(first.layout, mark_s=.01))
    marked = split(shifted, repeat, other, hidden=2)
    yield "mark_late", marked, [TRUE]
    yield "mark_compensated", marked, [Timing((.09, .19, .39), 1.5)]

    twin = OPERATOR.copy()
    twin[:2, 2] = twin[:2, 1]
    # Неверная перестановка идёт первой, чтобы проверить разбор равных минимумов.
    yield "twins", split(*generate(twin), hidden=2), [SWAPPED, TRUE]
    common = Timing((.1, .1, .1), 1.5)
    yield "common", split(*generate(twin, common), hidden=2), [common]


def summarize(name, data, choices):
    result = fit(data.visible, choices)
    best = result.best
    held = data.hidden
    summary = dict(
        case=name, options=len(choices), rank=best.rank, s_min=best.singular_min,
        gamma=best.timing.gamma, mode=best.timing.mode,
        **{f"lag{i}_ms": t * 1000 for i, t in enumerate(
            best.timing.seconds(data.visible.layout.period_s), 1)},
        **{f"a{i}": a for i, a in enumerate(best.amplitudes, 1)},
        edge=" ".join(str(i + 1) for i in best.boundary) or "-",
        fit=best.error, hidden=best.error_on(held),
        repeat=best.error_on(data.repeat), external=best.error_on(data.external))
    for eps in TOLERANCES:
        intervals = ranges(result, held.layout, eps)
        flags = []
        if not intervals:
            flags.append("incompatible")
        if len(intervals) > 1:
            flags.append("multiple_timings")
        if any(c.rank < len(c.amplitudes) for c in result.accepted(eps)):
            flags.append("rank_deficient")
        row = dict(**summary, tolerance=eps, accepted=len(intervals),
                   state="+".join(flags) or "feasible", status=STATUS)
        if intervals:
            low = np.min([limits.low for _, limits in intervals], axis=0)
            high = np.max([limits.high for _, limits in intervals], axis=0)
            for i in range(3):
                row[f"a{i + 1}_min"], row[f"a{i + 1}_max"] = low[i], high[i]
            row["max_hidden_width"] = np.max(high[3:] - low[3:])
            y = held.pulse()
            row["outside"] = np.count_nonzero((y < low[3:] - 1e-10) | (y > high[3:] + 1e-10))
        yield row


def rows():
    return [row for args in cases() for row in summarize(*args)]


def write_summary(stream):
    table = rows()
    writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})


if __name__ == "__main__":
    with Path(__file__).with_name("summary.csv").open("w", newline="", encoding="utf-8") as file:
        write_summary(file)
