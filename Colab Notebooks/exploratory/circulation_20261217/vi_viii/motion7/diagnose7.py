"""Размер выхода за границы рабочей области VI. Не выпускает пакеты."""
import csv
import math

from api7 import HERE, PRIVATE, states, np, p, check
from geometry7 import Motion, d, nib, m
from verify7 import old_key, old_volumes
from threadpoolctl import threadpool_limits


def outside(model, transform, xyz):
    """Без DLL. Сначала барицентрические координаты в мм, затем переход к маске."""
    inverse = np.linalg.inv(transform)
    static = np.linalg.inv(model.static["affine"])
    vol = np.linalg.det(xyz[:, 1:] - xyz[:, :1])/6000
    check((vol > 0).all(), "outside_volume")
    counts = np.zeros((len(xyz), 2), np.int32)
    for start in range(0, len(xyz), 16):
        pts = model.weights @ xyz[start:start+16]
        index = np.floor(nib.affines.apply_affine(inverse, pts)+.5).astype(int)
        inside = ((index >= 0) & (index < model.h.shape)).all(2)
        inside[inside] = model.h[tuple(index[inside].T)] == 1
        static_ijk = np.floor(nib.affines.apply_affine(static, pts[inside])+.5).astype(int)
        labels = model.static["labels"]
        check((static_ijk >= 0).all() and (static_ijk < labels.shape).all()
              and not np.isin(labels[tuple(static_ijk.T)], [m.OUT, m.BONE]).any(), "collision")
        for j, q in enumerate(p.POINTS):
            counts[start:start+len(pts), j] = inside[:, :q].sum(1)
    return counts, vol


def audit(anchor):
    folder = PRIVATE / anchor
    payload = p.read(folder / "xy.json")["payload"]
    model = Motion(anchor, folder)
    prior = old_volumes(anchor)
    for spec in states("xy"):
        key = spec["key"]
        if key not in payload["rejected"]:
            continue
        check(payload["rejected"][key] == "outside_VI_support", "unexpected_issue")
        transform = model.transform(0, model.items[key][2])
        out = model.sample(transform, model.xyz, model.lookup)
        check(not out[:, :, 6:8].any(), "inside_conflict")
        counts, volumes = outside(model, transform, model.extra)
        i = 0
        for tag, record in model.grids.items():
            sl = slice(i, i+record["candidates"])
            i = sl.stop
            for j, q in enumerate(p.POINTS):
                inner = math.fsum(model.vol*out[:, j, :3].sum(1))/q
                extra = math.fsum(volumes[sl]*counts[sl, j])/q
                diff = ""
                if q == 4096:
                    diff = inner + extra - prior[old_key(spec)]
                    check(abs(diff) < 1.e-8, "extended_volume_V")
                row = dict(anchor=anchor, grid=tag, points=q, key=key, x_mm=spec["x_mm"],
                           y_mm=spec["y_mm"], candidates=record["candidates"],
                           cells=int(np.count_nonzero(counts[sl, j])), hits=int(counts[sl, j].sum()),
                           inside_ml=inner, omitted_ml=extra, extended_minus_V_ml=diff,
                           status="outside_VI_support")
                print(anchor, tag, key, q, row["cells"], row["hits"], extra, diff, flush=True)
                yield row
        check(i == len(model.extra) and counts.sum() > 0, "missing_failure")


if __name__ == "__main__":
    with threadpool_limits(limits=1), d.q.lock(PRIVATE):
        rows = [r for anchor in ("U1_R1", "U1_R2") for r in audit(anchor)]
        with (HERE / "outside.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
