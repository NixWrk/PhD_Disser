"""Общий для пяти опор опыт сдвига ±0,5 мм по x или y. Полный xy не переопределяет."""
if __package__:
    from . import api7 as api
else:
    import api7 as api

p, check, np = api.p, api.check, api.np
REJECTED = {"U1_R1": {"y_mm_-2": "outside_VI_support"},
            "U1_R2": {"x_mm_-2": "outside_VI_support", "y_mm_+2": "outside_VI_support"}}


def read_xy(anchor, level, group, points):
    """Диагностика всех сохранившихся шагов, включая пробы без пары."""
    args = (anchor, level, group, points)
    if anchor not in REJECTED:
        return api.prepare7(*args, "xy")
    root = api.PRIVATE / anchor
    base = api.prepare7(*args, "z6")
    note = p.read(root / "xy.json")
    body = note["payload"]
    check(p.digest(body) == note["sha"] and body["block"] == "xy"
          and body["rejected"] == REJECTED[anchor], "xy_receipt")
    source = p.read(root / "z6.json")["payload"]
    check(all(body[k] == source[k] for k in ("anchor", "grids", "geometry_sha", "generator",
          "geometry7", "status", "protocol", "serial", "policies")), "xy_origin")
    specs = [s for s in api.states("xy") if s["key"] not in REJECTED[anchor]]
    check([s["spec"] for s in body["steps"]] == specs, "xy_sequence")
    zero = base["steps"][0]
    check(body["steps"][0]["by_q"][str(points)]["sha"] == zero["sha"], "xy_zero")
    region = api.loadmat(base["region"]["path"])
    initial = api.loadmat(zero["path"])["counts"]
    ml = api.validate_counts(initial, region, points)
    rows = [zero]
    for s in body["steps"][1:]:
        spec = s["spec"]
        item = s["by_q"][str(points)]
        file = api.file_info(root / f"{spec['key']}_{points}.mat", item["sha"])
        counts = api.loadmat(file["path"])["counts"]
        actual = api.validate_counts(counts, region, points, initial[:, 0, 2])
        check(abs(actual-item["ml"]) < 1.e-8 and abs(actual-item["target_ml"]) < 2 and
              abs(actual-ml-item["actual_ml"]) < 1.e-8 and 0 <= item["drift_mm"] < .5, "xy_moments")
        rows.append(dict(spec, **file, actual_ml=item["actual_ml"]))
    return dict(base, steps=rows, block="xy", status="hold", reasons=list(body["rejected"]))


def prepare_xy7(anchor, level, group, points):
    """Для runner7. Ровно ноль и две пары ±0,5 мм, одинаковые на каждой опоре."""
    packet = read_xy(anchor, level, group, points)
    steps = [s for s in packet["steps"] if abs(s["x_mm"])+abs(s["y_mm"]) <= .5]
    check(len(steps) == 5 and steps[0]["key"] == "zero" and
          {(s["x_mm"], s["y_mm"]) for s in steps} ==
          {(0., 0.), (-.5, 0.), (.5, 0.), (0., -.5), (0., .5)}, "xy_pairs")
    return dict(steps=steps, **{k: packet[k] for k in
                ("region", "block", "anchor", "level", "points", "group", "mesh_sha")})
