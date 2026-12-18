# ruff: noqa: E402
"""ОЗ3.2. Расширение области поиска. Только геометрия и сохранённые отклики."""

import os, sys
from itertools import pairwise
from pathlib import Path
from parents import N, BASE, OUT, rows, read, require, sha, emit, SUMMARY

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(N))
sys.path.insert(0, str(N / "size"))
import geometry6 as g
import numpy as np
from inverse9 import intervals as inv


def screen():
    out = []
    for anchor in list(g.ANCHORS)[:4]:
        model = g.Size(anchor)
        st = model.static
        for h in sorted({0, 3, -3, 6, -6, *range(-120, 121, 12)}):
            item = g.v.geometry(model.h, model.aff, model.center, "V", h)
            for z in (0, -0.5, 0.5):
                mat = model.transform(0, item)
                mat[2, 3] += z
                raw = g.project(
                    model.h, np.linalg.solve(st["affine"], mat), st["labels"]
                )
                ml = raw * abs(np.linalg.det(st["affine"][:3, :3])) / 1000
                require(abs(ml.sum() - model.volume - h) < 1.0e-6, "volume")
                ok = max(ml[g.m.BONE], ml[g.m.OUT]) <= 1.0e-9
                if z == 0 and abs(h) <= 24:
                    require(ok, "VI")
                out.append(
                    dict(
                        anchor=anchor,
                        h=h,
                        z=z,
                        clear=bool(ok),
                        bone=ml[g.m.BONE],
                        outside=ml[g.m.OUT],
                        transform=mat.tolist(),
                        mask=model.info["phase"]["mask"],
                    )
                )
        print(anchor, sum(r["clear"] for r in out if r["anchor"] == anchor), flush=True)
        del model
    require(len(out) == 300, "screen")
    emit(
        OUT / "wide.json",
        dict(states=out, electrical_release=False, code=sha(Path(__file__))),
    )


def interval(table, obs, steps):
    result = []
    for a, b in pairwise(steps):
        ab = ((a, 0.0), (b, 0.0))
        part = ab
        for lead, y in obs.items():
            slope, _, offset = inv.plane(ab, table[lead])
            part = inv.clip(part, slope, 0, offset - y - 1.0)
            if part:
                part = inv.clip(part, -slope, 0, y - offset - 1.0)
            if not part:
                break
        if part:
            result.append((min(x[0] for x in part), max(x[0] for x in part)))
    return inv.merge(result)


def compare():
    require(
        sha(BASE / "summary.json") == SUMMARY
        and sha(BASE / "responses.csv")
        == read(BASE / "summary.json")["tables"]["responses.csv"],
        "VI",
    )
    table = {}
    for x in rows(BASE / "responses.csv"):
        k = x["batch_id"]
        if (
            x["held"] != "0"
            or x["role"] not in ("main", "numerical_control")
            or x["level"] != "2"
            or k[:2] == "U3"
        ):
            continue
        table.setdefault(k, {}).setdefault(x["lead"], {})[int(x["step_ml"]), 0.0] = (
            float(x["dz_mohm"])
        )
    data = []
    for k, t in table.items():
        if not k.endswith("Q4096"):
            continue
        obs = table[k.replace("Q4096", "Q1024")]
        require(t.keys() == obs.keys(), "channels")
        for h in sorted(g.STEPS):
            y = {key: v[h, 0.0] for key, v in obs.items()}
            a = interval(t, y, [-6, -3, 0, 3, 6])
            b = interval(t, y, sorted(g.STEPS))
            require(inv.merge(a + b) == b, "monotonicity")
            data.append(dict(batch_id=k, truth=h, narrow=a, wide=b))
    require(len(data) == 284 * 9, "coverage")
    for group in [data, [d for d in data if abs(d["truth"]) <= 6]]:
        for s in ("narrow", "wide"):
            print(
                len(group),
                s,
                sum(inv.contains(x[s], x["truth"]) for x in group),
                sum(not x[s] for x in group),
                sum(inv.length(x[s]) for x in group) / len(group),
            )
    emit(OUT / "compare.json", data)


if __name__ == "__main__":
    compare()
    screen()
