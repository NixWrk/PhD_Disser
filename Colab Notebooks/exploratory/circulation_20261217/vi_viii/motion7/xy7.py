"""VII. Отдельная серия x и y на прежних ячейках с явным малым шагом в мм."""
if __package__:
    from . import api7 as api
else:
    import api7 as api

p, check, np = api.p, api.check, api.np
ROOT = api.PRIVATE / "xy7"


def design(scale_mm):
    check(type(scale_mm) in (float, int) and scale_mm in (.25, .5), "scale_mm")
    steps = api.states("xy")
    if scale_mm == .25:
        for s in steps[1:]:
            axis = "x_mm" if s["x_mm"] else "y_mm"
            s[axis] /= 2
            s["key"] = f"{axis}_{s[axis]:+.2f}"
    return steps


def prepare_xy7(anchor, level, group, points, scale_mm=.25):
    """Ноль и по две пары с каждой стороны. Никакой автоматической смены масштаба."""
    specs = design(scale_mm)
    if scale_mm == .5:
        return dict(api.prepare7(anchor, level, group, points, "xy"), scale_mm=.5)
    zero = api.prepare7(anchor, level, group, points, "z6")
    root = ROOT / anchor
    doc = p.read(root / "small.json")
    data = doc["payload"]
    check(doc["sha"] == p.digest(data) and data["anchor"] == anchor and data["scale_mm"] == scale_mm
          and data["program"] == p.sha(__file__) and data["status"] == p.STATUS
          and data["z6"] == p.sha(api.PRIVATE / anchor / "z6.json")
          and data["xy"] == p.sha(api.PRIVATE / anchor / "xy.json"), "xy7_origin")
    tag = f"L{level}_{group}"
    check(data["grids"][tag]["mesh_sha"] == zero["mesh_sha"] and
          data["grids"][tag]["region_sha"] == zero["region"]["sha"], "xy7_grid")
    region = api.file_info(root / (tag + ".mat"), zero["region"]["sha"])
    reg = api.loadmat(region["path"])
    check([s["spec"] for s in data["steps"]] == specs, "xy7_incomplete")
    rows = []
    bone = None
    for i, row in enumerate(data["steps"]):
        spec = row["spec"]
        info = row["by_q"][str(points)]
        file = api.file_info(root / f"{spec['key']}_{points}.mat", info["sha"])
        counts = api.loadmat(file["path"])["counts"]
        ml = api.validate_counts(counts, reg, points, bone)
        if i == 0:
            check(file["sha"] == zero["steps"][0]["sha"], "xy7_zero")
            initial = ml
            bone = counts[:, 0, 2].copy()
        check(abs(ml-info["ml"]) < 1.e-8 and abs(ml-info["target_ml"]) < 2 and
              abs(ml-initial-info["actual_ml"]) < 1.e-8 and 0 <= info["drift_mm"] < .5, "xy7_volume")
        rows.append(dict(spec, **file, actual_ml=info["actual_ml"]))
    return dict(zero, block="xy", steps=rows, scale_mm=scale_mm, region=region)


def build_small(anchor):
    from build7 import Motion, d, evaluate
    root = ROOT / anchor
    root.mkdir(exist_ok=True, parents=True)
    model = Motion(anchor, root)
    existing = p.read(api.PRIVATE / anchor / "xy.json")["payload"]
    check(existing["geometry_sha"] == model.geometry_sha, "reference7")
    baseline, steps = {}, []
    for spec in design(.25):
        if spec["key"] != "zero":
            # Переносам ±0,25 отвечают внутренние точки отрезков [0, ±1].
            # Отбор ячеек для всего отрезка уже проверен при построении Motion.
            matrix = model.items["zero"][2]["source_lps_to_static_lps"].copy()
            delta = np.array([spec["x_mm"], spec["y_mm"], 0.])
            matrix[:3, 3] += delta
            model.items[spec["key"]] = (0, None, dict(form="native", source=0,
                source_lps_to_static_lps=matrix, center=model.center+delta))
        row = evaluate(model, spec, root, baseline)
        if max(abs(spec["x_mm"]), abs(spec["y_mm"])) == .5:
            ref, = [v for v in existing["steps"] if v["spec"]["x_mm"] == spec["x_mm"]
                    and v["spec"]["y_mm"] == spec["y_mm"]]
            for q in p.POINTS:
                check(row["by_q"][q]["sha"] == ref["by_q"][str(q)]["sha"], "half_step")
        steps.append(row)
    data = dict(program=p.sha(__file__), anchor=anchor, scale_mm=.25, status=p.STATUS,
                z6=p.sha(api.PRIVATE / anchor / "z6.json"), xy=p.sha(api.PRIVATE / anchor / "xy.json"),
                grids=model.grids, serial=model.dll, steps=steps)
    d.write(root / "small.json", p.encode(dict(payload=data, sha=p.digest(data))))
    for tag in model.grids:
        for q in p.POINTS:
            prepare_xy7(anchor, int(tag[1]), tag[3:], q, .25)
    print(anchor, "small_xy_verified", flush=True)


if __name__ == "__main__":
    import argparse
    from threadpoolctl import threadpool_limits
    from geometry7 import d
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=p.ANCHORS, nargs="+")
    with d.q.lock(ROOT), threadpool_limits(limits=1):
        for a in parser.parse_args().anchor:
            build_small(a)
