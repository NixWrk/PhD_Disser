"""Повторное чтение VII. Геометрические сравнения VI и V, без электрических данных."""
import csv
import math
from collections import defaultdict

from api7 import (PRIVATE, HERE, VI, BLOCKS, states, p, source, check, prepare7, np, loadmat)
from geometry7 import kernel, src
from pair7 import read_xy, REJECTED
from threadpoolctl import threadpool_limits


def old_volumes(anchor):
    if not anchor.startswith("U1_"):
        return {}
    rr = int(anchor[-1])
    path = src.v.ROOT / src.BASES[rr-1] / "ready.json"
    old = p.pinned(path, src.READY[rr-1])
    check(old["settings"]["rr"] == rr, "cycle_V")
    return {(r["column"], r["step"]): r["ml"] for r in old["qc"] if "ml" in r}


def old_key(spec):
    fields = dict(dh_ml="V", x_mm="x", y_mm="y", z_mm="z",
                  rx_rad="rx", ry_rad="ry", rz_rad="rz", log_strain="D")
    active = [(name, spec[key]) for key, name in fields.items() if spec[key]]
    if not active:
        return "anchor", 0
    return active[0] if len(active) == 1 else None


def reference(anchor, level, group, q):
    grid = p.read(VI / "private/nested" / f"{anchor[:2]}_{group}_L{level}" / "parts.json")
    folder, record, _ = kernel.resolve(anchor, level, grid)
    original = folder / "region.mat"
    ref = {}
    for step in record["steps"]:
        h = step["step_ml"]
        if h in (0, -6, 6):
            row, = [v for v in step["integrations"] if v["points"] == q]
            path = folder / row["file"]
            check(p.sha(path) == row["sha"], "VI_sha")
            ref[h] = (path, row)
    return original, ref


def volume(vol, counts, q):
    return math.fsum(vol * counts[:, 0, 3]) / q


def verify(anchor, q):
    old = old_volumes(anchor) if q == 4096 else {}
    grids = [(int(r["level"]), r["group"]) for r in source("mesh_checks.csv")
             if r["anchor"] == anchor and int(r["points"]) == q]
    reference_files = [reference(anchor, *grid, q) for grid in grids]
    seen = {}
    for block in BLOCKS:
        packets = [read_xy(anchor, *grid, q) if block == "xy" else prepare7(anchor, *grid, q, block)
                   for grid in grids]
        for pack, (region, _) in zip(packets, reference_files, strict=True):
            check(pack["region"]["sha"] == p.sha(region), "region_VI")
            check(pack["steps"] == packets[0]["steps"], "grid_differences")
        region = loadmat(packets[0]["region"]["path"])
        vol = region["volume"].ravel()
        data = p.read(PRIVATE / anchor / (block + ".json"))["payload"]
        specs = [s for s in states(block) if s["key"] not in REJECTED.get(anchor, {})]
        for i, (spec, step, rec) in enumerate(zip(specs, packets[0]["steps"],
                                                  data["steps"], strict=True)):
            key = spec["key"]
            counts = loadmat(step["path"])["counts"]
            h = volume(vol, counts, q)
            metric = rec["by_q"][str(q)]
            shift_error = np.array(metric["center_error"])
            check(abs(h-metric["ml"]) < 1.e-8 and
                  np.max(np.abs(shift_error)) == metric["drift_mm"], "moments")
            if i == 0:
                baseline = h
                origin_error = shift_error
                ref = counts.astype(np.int32)
            actual = h - baseline
            s = spec["dh_ml"]
            check(abs(step["actual_ml"] - actual) < 1.e-8, "difference")
            if s:
                check(actual*s > 0, "direction")
            common = i == 0 or (block == "z6" and spec["z_mm"] == 0)
            if common:
                for _, other in reference_files:
                    path, control = other[s]
                    before = loadmat(path)["counts"]
                    check(step["sha"] == control["sha"] and np.array_equal(before, counts)
                          and volume(vol, before, q) == h and abs(control["ml"]-h) < 1.e-8,
                          "VI_zero_or_size")
            if key in seen:
                check(i == 0 and step == seen[key], "zero_between_blocks")
                continue
            seen[key] = step
            change = counts - ref
            transfers = np.einsum("i,ijk->jk", vol/q, change)
            check(np.max(np.abs(transfers.sum(1))) < 1.e-8 and
                  np.max(np.abs(transfers[:, 3]-actual)) < 1.e-8, "tissue_balance")
            v_diff = ""
            if old_key(spec) in old:
                v_diff = h - old[old_key(spec)]
                check(abs(v_diff) < 1.e-8, "volume_V")
            dxyz = shift_error - origin_error
            row = dict(anchor=anchor, points=q, block=block, **spec, cells=len(vol),
                       grids=len(grids), matched_VI=int(common), diff_V_ml=v_diff,
                       volume_ml=h, actual_ml=actual, error_ml=actual-s,
                       drift_mm=metric["drift_mm"], step_error_mm=max(abs(dxyz)),
                       z_actual_mm=spec["z_mm"]+dxyz[2], changed_cells=int(np.any(change, (1, 2)).sum()))
            for j, rule in enumerate(p.POLICIES):
                for k, field in ((0, "soft"), (1, "lung"), (4, "fat")):
                    row[f"{rule}_delta_{field}_ml"] = transfers[j, k]
            yield row


def verify_all():
    table = []
    for anchor in p.ANCHORS:
        groups = [list(verify(anchor, q)) for q in p.POINTS]
        for left, right in zip(*groups, strict=True):
            check(left["key"] == right["key"] and left["cells"] == right["cells"], "quadratures")
        for group in groups:
            check(len(group) == 39-len(REJECTED.get(anchor, {})), "state_count")
            table.extend(group)
    return table


def save(table):
    with (HERE / "checks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow({k: f"{v:.12g}" if isinstance(v, float) else v for k, v in row.items()})
    grouped = defaultdict(list)
    for row in table:
        grouped[row["points"], row["block"]].append(row)
    for key, rows in grouped.items():
        errors = [max(abs(r[f]) for r in rows) for f in ("error_ml", "drift_mm", "step_error_mm")]
        print(*key, len(rows), *(f"{e:.9g}" for e in errors))
    common = [r for r in table if r["diff_V_ml"] != ""]
    print("V", len(common), max(abs(r["diff_V_ml"]) for r in common))
    print("VI", sum(r["matched_VI"]*r["grids"] for r in table))
    print("SHA-256", p.sha(HERE / "checks.csv"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        save(verify_all())
