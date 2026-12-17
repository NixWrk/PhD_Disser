"""Независимый контроль шагов до 1 мм на У1. Новая область требует отдельной приёмки."""
import csv
if __package__:
    from . import api7 as api
else:
    import api7 as api

p, check, np = api.p, api.check, api.np
ROOT = api.PRIVATE / "expanded"
ANCHORS = ("U1_R1", "U1_R2")


def extension(model, anchor):
    """Только недостающие тетраэдры с попаданиями. Одна нумерация на обеих сетках."""
    from geometry7 import src, d, loadmat, grid6
    from diagnose7 import outside
    _, folder, _, proof, _ = src.static("U1")
    _, original, zone = src.grids("U1", folder, proof)
    before = model.region
    data = None
    for level in (1, 2):
        mesh = api.VI / "private/nested" / f"U1_all_L{level}" / "mesh.mat"
        check(p.sha(mesh) == grid6(anchor, level, "all", 4096)["mesh_sha"], "grid")
        selection = d.get_mesh(dict(level=level, files=dict(mesh=dict(path=str(mesh)))),
                               model.box, original, zone)
        xyz, old, elem, parents = selection
        keep = ~np.isin(parents+1, before["parent"].ravel())
        check(not np.any(old[keep, 3]) and len(np.unique(parents)) == len(parents)
              and keep.sum() == model.grids[f"L{level}_all"]["candidates"], "unrefined_extras")
        mask = ~keep
        ids = np.argsort(before["parent"].ravel())
        selected = np.searchsorted(before["parent"].ravel()[ids], parents[mask]+1)
        check(np.array_equal(before["elem"][ids[selected]], elem[mask]+1) and
              np.array_equal(before["original"][ids[selected]], old[mask]), "old_region")
        new = [a[keep] for a in selection]
        if data is None:
            data = new
        else:
            check(all(np.array_equal(u, v) for u, v in zip(data, new, strict=True)), "grid_extra")
    del original, zone
    xyz, old, elem, parents = data
    needed = np.zeros(len(xyz), dtype=bool)
    outside_log = {}
    for spec in api.states("xy"):
        key = spec["key"]
        transform = model.transform(0, model.items[key][2])
        counts, volumes = outside(model, transform, xyz)
        needed |= counts[:, 1] > 0
        outside_log[key] = {q: float(volumes @ counts[:, i]/q) for i, q in enumerate(p.POINTS)}
    check(needed.any(), "unnecessary_extension")
    extra = dict(elem=elem[needed]+1, parent=parents[needed]+1,
                 volume=volumes[needed], original=old[needed])
    n = len(model.vol)
    model.region = {k: np.concatenate((before[k].reshape((-1, *a.shape[1:])), a))
                    for k, a in extra.items()}
    model.vol = model.region["volume"]
    model.xyz = d.array(np.concatenate((model.xyz, xyz[needed])))
    model.extra = d.array(xyz[~needed])
    model.atlas()
    for level in (1, 2):
        from geometry7 import kernel
        mesh = api.VI / "private/nested" / f"U1_all_L{level}" / "mesh.mat"
        fresh = loadmat(mesh, variable_names=["nodes_mm", "elems", "parent", "changed", "frac"])
        # Для независимой сверки координат берём исходную сетку L0.
        ref = loadmat(folder / "mesh.mat", variable_names=["nodes_mm"])["nodes_mm"]
        kernel.compatible(model.region, fresh, ref, len(fresh["nodes_mm"]))
        del fresh
    return n, outside_log


def run(anchor):
    from geometry7 import Motion, d, loadmat
    from verify7 import old_key, old_volumes
    from build7 import resources
    check(anchor in ANCHORS, "u1_only")
    root = ROOT / anchor
    root.mkdir(exist_ok=True, parents=True)
    model = Motion(anchor, root)
    prior = p.read(api.PRIVATE / anchor / "xy.json")["payload"]
    check(model.geometry_sha == prior["geometry_sha"], "geometry7")
    n, log = extension(model, anchor)
    region = d.mat(root / "extended.mat", **model.region)
    v = old_volumes(anchor)
    steps, summary, bone, initial = [], [], {}, {}
    for spec in api.states("xy"):
        key = spec["key"]
        shared = key not in prior["rejected"]
        by_q = {}
        for q, counts, metrics in model.evaluate7(spec):
            path = root / f"{key}_{q}.mat"
            stamp = d.mat(path, counts=counts)
            read = loadmat(path)["counts"]
            check(np.array_equal(read, counts), "extended_read")
            ml = api.validate_counts(read, model.region, q, bone.get(q))
            if key == "zero":
                bone[q] = read[:, 0, 2].copy()
                initial[q] = ml
            if shared:
                prev, = [s for s in prior["steps"] if s["spec"] == spec]
                old = api.file_info(api.PRIVATE / anchor / path.name, prev["by_q"][str(q)]["sha"])
                check(np.array_equal(loadmat(old["path"])["counts"], read[:n]), "shared_prefix")
            added = float(model.vol[n:] @ read[n:, 0, 3]/q)
            check(abs(added-log[key][q]) < 1.e-10 and (added > 0) != shared, "extra_volume")
            error = float(np.max(np.abs(read[n:]/q-model.region["original"][n:, None, :])))
            diff = ""
            if q == 4096:
                diff = ml - v[old_key(spec)]
                check(abs(diff) < 1.e-8 and (not shared or error == 0.), "V_or_extra_baseline")
            by_q[q] = dict(metrics, sha=stamp, actual_ml=ml-initial[q])
            summary.append(dict(anchor=anchor, points=q, key=key, base_cells=n, extra_cells=len(read)-n,
                volume_ml=ml, actual_ml=ml-initial[q], shared_prefix=int(shared), extra_heart_ml=added,
                max_extra_fraction_change=error, diff_V_ml=diff, status="adapter_review"))
        steps.append(dict(spec=spec, by_q=by_q))
    data = dict(anchor=anchor, status="adapter_review", serial=model.dll, grids=model.grids,
                region_sha=region, program=p.sha(__file__), steps=steps,
                source=p.sha(api.PRIVATE / anchor / "xy.json"))
    d.write(root / "expanded.json", p.encode(dict(payload=data, sha=p.digest(data))))
    for level in (1, 2):
        for q in p.POINTS:
            load_extended7(anchor, level, "all", q)
    print(anchor, "expanded", len(model.vol)-n, "added", resources(), "MB peak", flush=True)
    return summary


def load_extended7(anchor, level, group, points):
    """Чтение для проверки новой области. Запрос общей очереди не формируется."""
    check(anchor in ANCHORS, "u1_only")
    mesh = api.grid6(anchor, level, group, points)
    root = ROOT / anchor
    note = p.read(root / "expanded.json")
    data = note["payload"]
    check(p.digest(data) == note["sha"] and data["anchor"] == anchor and
          data["program"] == p.sha(__file__) and data["status"] == "adapter_review"
          and data["source"] == p.sha(api.PRIVATE / anchor / "xy.json")
          and data["grids"][f"L{level}_{group}"]["mesh_sha"] == mesh["mesh_sha"]
          and [s["spec"] for s in data["steps"]] == api.states("xy"), "extended_origin")
    region = api.file_info(root / "extended.mat", data["region_sha"])
    reg = api.loadmat(region["path"])
    steps = []
    bone = None
    for i, row in enumerate(data["steps"]):
        spec = row["spec"]
        item = row["by_q"][str(points)]
        file = api.file_info(root / f"{spec['key']}_{points}.mat", item["sha"])
        counts = api.loadmat(file["path"])["counts"]
        ml = api.validate_counts(counts, reg, points, bone)
        if i == 0:
            baseline, bone = ml, counts[:, 0, 2].copy()
        check(abs(ml-item["ml"]) < 1.e-8 and abs(ml-baseline-item["actual_ml"]) < 1.e-8
              and abs(ml-item["target_ml"]) < 2 and 0 <= item["drift_mm"] < .5, "extended_volume")
        steps.append(dict(spec, **file, actual_ml=item["actual_ml"]))
    return dict(block="xy", scale_mm=.5, anchor=anchor, level=level, group=group, points=points,
                mesh_sha=mesh["mesh_sha"], region=region, steps=steps,
                status="hold", reasons=["extended_region_needs_review"])


if __name__ == "__main__":
    from geometry7 import d
    from threadpoolctl import threadpool_limits
    with d.q.lock(ROOT), threadpool_limits(limits=1):
        table = [row for a in ANCHORS for row in run(a)]
        with (api.HERE / "extended.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
