"""СКТ3.1. Независимое чтение подготовленных долей и сверка геометрии V. Поля не нужны."""
import csv
import numpy as np
from scipy.io import loadmat
import kernel
import protocol6 as p

BASE = p.CT / "inverse_series/electric/private/operators"
V_SHA = ("80861c1bf12a84c53b34b101fc3f686d1e4602ad9fd4dc9cc4566a50158cae2a",
         "eaaf6d79a855feee0ae9757d3b64d59807aa43c4c7f4fdf37eecb36774e6c51c")


def save(name, table):
    with (p.HERE / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow({k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def match_v(rr, region, counts, steps):
    """На общей части совпадают доли, на разности областей отсутствуют изменения."""
    receipt, = [f for f in BASE.glob("*/ready.json") if p.sha(f) == V_SHA[rr-1]]
    data = p.read(receipt)
    p.check(data["settings"]["rr"] == rr and data["settings"]["rho"] == kernel.RHO,
            "V_conditions")
    for name in ("support.mat", "basis.mat"):
        p.check(p.sha(receipt.with_name(name)) == data["files"][name], "V_digest")
    prior = loadmat(receipt.with_name("support.mat"))
    before = loadmat(receipt.with_name("basis.mat"), variable_names=["delta"])["delta"]
    g = prior["G"].tocsr()
    p.check(np.all(np.diff(g.indptr) == 4), "V_tetrahedra")
    indices = np.sort(prior["nodes"].ravel()[g.indices.reshape(-1, 3, 4)], axis=2)
    p.check((indices == indices[:, :1]).all(), "V_node_order")
    lookup = {tuple(a): j for j, a in enumerate(indices[:, 0])}
    p.check(len(lookup) == len(before), "V_unique_tetrahedra")
    new = np.sort(region["elem"], axis=1)
    common = [(i, lookup[tuple(a)]) for i, a in enumerate(new) if tuple(a) in lookup]
    i, j = np.asarray(common).T
    delta = counts/4096 - region["original"][:, None, :]
    np.testing.assert_array_equal(prior["original"][j], region["original"][i])
    np.testing.assert_array_equal(before[j], delta[i])
    p.check(not np.any(np.delete(before, j, axis=0)) and not np.any(np.delete(delta, i, axis=0)),
            "changed_cells_outside_common_support")
    prior_h = {int(row["step"]): row["ml"] for row in data["qc"]
               if row["column"] in ("anchor", "V")}
    p.check(set(prior_h) == {0, -6, 6, -12, 12}, "V_steps")
    diff = max(abs(prior_h[k]-steps[k]) for k in prior_h)
    p.check(diff < 1.e-8, "V_volume")
    return len(i), len(prior_h), diff


def verify(anchor):
    folder, record = kernel.geometry(anchor)
    p.check(p.sha(folder / "region.mat") == record["region_sha"], "region_digest")
    region = loadmat(folder / "region.mat")
    grid = next(iter(record["grids"].values()))
    p.check(p.sha(grid["mesh"]) == grid["mesh_sha"], "mesh_digest")
    x = loadmat(grid["mesh"], variable_names=["nodes_mm"])["nodes_mm"]
    a, b, c, e = x[region["elem"] - 1].transpose(1, 0, 2)
    vol = np.einsum("ij,ij->i", b-a, np.cross(c-a, e-a))/6000
    np.testing.assert_allclose(vol, region["volume"].ravel(), rtol=0, atol=1.e-12)
    out = []
    idx = {item["step_ml"]: item for item in record["steps"]}
    for q in p.POINTS:
        # Пересчитываем по целочисленным попаданиям. Проверяем каждую принятую строку.
        checkrows, issues = kernel.describe(record["steps"], q)
        for level in (1, 2):
            r = kernel.prepare(anchor, level, "nearest", None, points=q)
            p.check(r["status"] == "blocked" and r["request"] is None and
                    "contacts_missing" in r["reasons"] and r["steps"] == checkrows, "no_autostart")
        by_step = {}
        for step in p.STEPS:
            spec = idx[step]
            data, = [item for item in spec["integrations"] if item["points"] == q]
            row = dict(anchor=anchor, points=q, step_ml=step, target_ml=spec["target_ml"],
                       scale=spec["scale"], volume_ml=None, error_ml=None, realized_step_ml=None,
                       step_error_ml=None, symmetry_ml=None, drift_mm=data.get("drift_mm"),
                       bone_ml=spec["exact_ml"][2], outside_ml=spec["exact_ml"][5],
                       bone_hits=data["bone"], outside_hits=data["outside"],
                       status="|".join(spec["reasons"]) or "geometry_ok")
            for rule in p.POLICIES:
                for name in ("soft", "lung", "fat"):
                    row[rule + "_delta_" + name + "_ml"] = None
            out.append(row)
            if spec["reasons"]:
                continue
            p.check(not data["bone"] and not data["outside"] and
                    max(row["bone_ml"], row["outside_ml"]) <= 1.e-9, "retained_conflict")
            mat = folder / data["file"]
            p.check(p.sha(mat) == data["sha"], "fraction_digest")
            counts = loadmat(mat)["counts"]
            p.check(counts.shape == (len(vol), 2, 5) and counts.dtype == np.uint16 and
                    np.all(counts.sum(2) == q) and np.array_equal(counts[:, 0, 3], counts[:, 1, 3]),
                    "saved_partition")
            totals = np.array([vol @ block/q for block in counts.transpose(1, 0, 2)])
            np.testing.assert_allclose(totals, data["tissues_ml"], rtol=0, atol=1.e-7)
            h = float(totals[0, 3])
            p.check(abs(h-data["ml"]) < 1.e-8, "saved_volume")
            row.update(volume_ml=h, error_ml=h-row["target_ml"])
            if step == 0:
                baseline = totals
                bone = counts[:, :, 2].copy()
                if q == 4096:
                    baseline_counts = counts
                    np.testing.assert_array_equal(bone[:, 0]/q, region["original"][:, 2])
            if not idx[0]["reasons"]:
                np.testing.assert_array_equal(counts[:, :, 2], bone)
                delta = totals - baseline
                np.testing.assert_allclose(delta.sum(1), 0., rtol=0, atol=1.e-7)
                row.update(realized_step_ml=delta[0, 3], step_error_ml=delta[0, 3]-step)
                for k, rule in enumerate(p.POLICIES):
                    for j, name in [(0, "soft"), (1, "lung"), (4, "fat")]:
                        row[rule + "_delta_" + name + "_ml"] = delta[k, j]
            by_step[step] = h
        for row in out:
            step = row["step_ml"]
            if row["points"] == q and step in by_step and -step in by_step and 0 in by_step:
                row["symmetry_ml"] = (by_step[step]+by_step[-step])/2 - by_step[0]
    common = count = diff = None
    if anchor.startswith("U1") and not issues:
        common, count, diff = match_v(int(anchor[-1]), region, baseline_counts, by_step)
    summary = dict(anchor=anchor, levels="|".join(record["grids"]), source_ml=idx[0]["target_ml"],
                   voxels=record["voxels"], edge_voxel_faces=record["edge_faces"],
                   touched_faces=record["touched_faces"], cells=len(vol),
                   accepted=sum(not a["reasons"] for a in idx.values()),
                   refused=sum(bool(a["reasons"]) for a in idx.values()),
                   V_common_cells=common, V_volumes=count, V_max_diff_ml=diff,
                   geometry_sha256=p.sha(folder / "geometry.json"))
    return summary, out


def main():
    receipt, rows = [], []
    for anchor in p.ANCHORS:
        summary, table = verify(anchor)
        receipt.append(summary)
        rows.extend(table)
        print(anchor, summary["accepted"], summary["refused"], summary["V_max_diff_ml"])
    save("dry.csv", rows)
    save("anchors6.csv", receipt)


if __name__ == "__main__":
    main()
