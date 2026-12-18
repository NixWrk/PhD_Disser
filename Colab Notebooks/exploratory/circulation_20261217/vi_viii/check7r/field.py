"""Сверка файлов VI и field7. Читаются только JSON и контрольные суммы."""
import json
from pathlib import Path

if __package__:
    from .catalog import STATUS, close, digest, number, read, require, unique
else:
    from catalog import STATUS, close, digest, number, read, require, unique

EPS = 1e-7
RHO = [2.763585998155971]*5 + [9.315252924705511, 48.09767352557847,
                               4.648809057547718, 23.040605218284004]
KERNEL = "3ec838f002014fd8f813d40c4ddeaec85f724c391d08354d1ba36b01c47d43b4"
LINK = ("batch_id", "subject", "anchor", "policy", "level", "points", "set_id", "role")
BIND = ("mesh_sha", "parts_sha", "pads_sha", "region_sha", "zero_sha", "base_region_sha",
        "local_zero_sha", "base_cells", "domain", "index_sha", "driver_sha", "parent_id")
STEP = ("key", "zero", "pct", "index", "variant", "pair", "actual_ml", "volume_ml", "target_ml")


def json_sha(data):
    return digest((json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")) + "\n").encode())


def request_id(q):
    return json_sha({k: v for k, v in q.items() if k != "id"})


def match(a, b, names, code):
    require(all(type(a[k]) is type(b[k]) and a[k] == b[k] for k in names), code)


def protocol(q, parent):
    require(q["id"] == request_id(q), "request_id")
    require(q["device"] == "Scorpion" and q["frequency"] == 100000 and q["confirmed"] is True
            and q["status"] == STATUS and q["kernel"] == KERNEL and q["rho"] == RHO
            and q["column"] == {"soft": 1, "nearest": 2}[parent["policy"]], "protocol")
    match(q, parent, ("subject", "anchor", "policy", "level", "points", "leads", "record_id"),
          "session_or_conditions")


def quality(data, names):
    require(all(0 <= number(data[k]) < EPS for k in names), "field_quality")


def matrix(row, n, shared=True):
    t, qc = row["T"], row["qc"]
    require(len(t) == n and all(len(r) == n for r in t)
            and all(number(t[i][i]) > 0 for i in range(n))
            and all(abs(number(t[i][j])-number(t[j][i])) < EPS
                    for i in range(n) for j in range(i)), "matrix")
    quality(qc, ("system_relative_residual", "reciprocity_ohm"))
    require(qc["factorizations"] == 1 and qc["right_hand_sides"] == n, "rhs")
    if shared:
        quality(qc, ("identity",))
        require(qc["shared"] is True and type(qc["iterations"]) is int and
                1 <= qc["iterations"] <= 100 and type(qc["operator"]) is int and
                qc["operator"] >= 1, "shared_qc")
    return t


def distance(a, b):
    return max(abs(x-y) for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True))


def parent_files(parent):
    folder = Path(parent["folder"])
    require(folder.is_absolute() and folder.drive == Path(__file__).resolve().drive, "parent_folder")
    q, qh = read(folder/"request.json", parent["request_sha"])
    a, _ = read(folder/"accepted.json", parent["accepted_sha"])
    r, rh = read(folder/"response.json", a["response"])
    protocol(q, parent)
    require(q["study"] == "VI" and q["id"] == r["id"] and a["input"] == r["input_sha"] == qh
            and q["steps"][0] == r["rows"][0]["step_ml"] == 0, "parent_binding")
    quality(a, ("residual", "reciprocity"))
    zero = matrix(r["rows"][0], 2*len(q["leads"]), False)
    baseline = unique((x["lead"], x) for x in a["rows"] if x["step_ml"] == 0)
    require(set(baseline) == set(q["leads"]), "parent_leads")
    for i, lead in enumerate(q["leads"]):
        close(baseline[lead]["z_ohm"], zero[2*i+1][2*i], "parent_z", 1e-10)
        require(baseline[lead]["dz_mohm"] == 0, "parent_zero")
    return q, rh, zero


def geometry_key(parent, files, group):
    return (parent["anchor"], parent["level"], parent["points"], files["mesh"]["sha"],
            files["region"]["sha"], files["step0"]["sha"], group)


def geometries(index):
    rows, h = read(index)
    return unique(((g["anchor"], g["level"], g["points"], g["mesh_sha"], g["base_region_sha"],
                    g["zero_sha"], g["group"]), g) for g in rows), h


def check_state(item, spec, src):
    match(item, spec, ("zero", "pct", "index", "variant", "pair"), "phase_or_variant")
    require(spec["screen"] == "clear", "screen_conflict")
    match(item, src, ("key", "pct", "index", "variant", "pair"), "geometry_state")
    require(not src.get("reasons") and 0 <= number(src.get("drift_mm", 0)) < .5, "geometry_gate")
    close(item["target_ml"], spec["target_ml"], "target_ml")
    close(item["target_ml"], src["target_ml"], "geometry_target")
    close(item["actual_ml"], src["actual_ml"], "geometry_volume")
    close(item["volume_ml"], item["actual_ml"], "absolute_volume")
    close(item["target_ml"], item["actual_ml"], "volume_gate", 2.0)


def request_states(q, parent, vi, group, ctx, expected, rejected):
    """Полная проверка шагов возможна и до появления ответа."""
    q6, rh6, _ = vi
    files = q6["files"]
    index = ctx["index"]
    match(q, q6, ("ports", "nodes"), "ports")
    match(q, parent, LINK + ("source",), "request_parent")
    require(q["study"] == "VII" and q["block"] == group and q["rr"] == int(parent["anchor"][-1])
            and q["parent_request_sha"] == parent["request_sha"] and q["driver_sha"] == ctx["driver"]
            and q["parent_accepted_sha"] == parent["accepted_sha"]
            and q["parent_response_sha"] == rh6, "request_binding")
    geo = index[0][geometry_key(parent, files, group)]
    require(geo["status"] == STATUS and not geo.get("reasons")
            and geo["subject"] == parent["subject"] and geo["rr"] == int(parent["anchor"][-1])
            and geo["region"]["sha"] == q["files"]["region"]["sha"] == q["region_sha"]
            and geo["base_region_sha"] == files["region"]["sha"] == q["base_region_sha"]
            and geo["zero_sha"] == files["step0"]["sha"] == q["zero_sha"]
            and geo["new_zero_sha"] == q["local_zero_sha"]
            and geo["base_cells"] == q["base_cells"] > 0, "geometry_origin")
    for field in ("mesh", "parts", "pads"):
        require(q[field+"_sha"] == files[field]["sha"] == q["files"][field]["sha"],
                "changed_" + field)
    expanded = ctx["domain"] == "expanded"
    if not expanded:
        require(q["region_sha"] == q["base_region_sha"], "strict_region")
    lookup = unique((s["key"], s) for s in geo["steps"])
    zero = next(iter(expected))
    if group == "approx":
        anchor = index[0][geometry_key(parent, files, "real")]
        require(zero not in lookup, "duplicate_zero")
        lookup[zero] = anchor["steps"][0]
    require(lookup[zero]["sha"] == q["local_zero_sha"], "local_zero_sha")
    blocked = unique((s["key"], s["reasons"]) for s in geo["rejected"])
    require(not set(lookup).intersection(blocked) and set(lookup) | set(blocked) <= set(expected)
            and (ctx.get("geometry") == "pilot" or set(lookup) | set(blocked) == set(expected))
            and all(blocked.values()) and set(blocked) == rejected, "geometry_coverage")
    steps = q["steps"]
    if expanded:
        require(steps[0]["key"] == "VI_control" and steps[0]["zero"] is False
                and q["files"]["step0"]["sha"] == q["local_zero_sha"], "expanded_control")
    offset = int(expanded)
    require(steps[offset]["key"] == zero and len(steps) == len(lookup) + offset, "zero_order")
    require(set(s["key"] for s in steps[offset:]) == set(lookup), "query_states")
    for i, step in enumerate(steps[offset:], offset):
        key = step["key"]
        check_state(step, expected[key], lookup[key])
        require(q["files"][f"step{i}"]["sha"] == lookup[key]["sha"], "state_sha")


def verify(folder, parent, vi, group, q, qh):
    """Повторное извлечение из T после проверки запроса и его опоры."""
    q6, _, t6 = vi
    leads = q6["leads"]
    a, ah = read(folder/"accepted.json")
    r, rh = read(folder/"response.json", a["response_sha"])
    match(q, a, LINK + BIND + ("source", "group", "parents_sha", "parent_request_sha",
                               "parent_response_sha", "parent_accepted_sha", "status"), "response_origin")
    require(q["id"] == a["request_id"] == r["id"] and a["request_sha"] == r["input_sha"] == qh
            and r["shared"] is True and r["group_sha"] == a["driver_sha"], "response_binding")
    quality(a, ("residual", "reciprocity", "identity", "max_common"))
    expanded = q["domain"] == "expanded"
    n = 2*len(leads)
    steps, responses = q["steps"], r["rows"]
    zero = steps[int(expanded)]["key"]
    require(len(steps) == len(responses), "answer_length")
    accepted = unique(((row["key"], row["lead"]), row) for row in a["rows"])
    states = {}
    for i, (step, resp) in enumerate(zip(steps, responses, strict=True)):
        key = step["key"]
        require(key == resp["key"] and key not in states, "step_key")
        t = matrix(resp, n)
        if i == 0:
            control = t
            common = distance(t, t6)
            require(common < EPS, "VI_control")
            close(a["max_common"], common, "common_metric", 1e-10)
            if expanded:
                close(resp["volume_ml"], step["volume_ml"], "VI_volume")
                continue
        close(resp["volume_ml"], step["volume_ml"], "response_volume")
        if key == zero:
            local = t
            shift = distance(local, control)
            close(a["zero_shift_ohm"], shift, "shift_metric", 1e-10)
            require(a["zero_shift_ohm"] >= 0 and
                    (expanded and parent["points"] == 1024 or
                     max(shift, a["zero_shift_ohm"]) < EPS), "zero_shift")
        states[key] = {}
        for j, lead in enumerate(leads):
            row = accepted.pop((key, lead))
            match(row, q, LINK + ("domain", "source", "status"), "row_parent")
            match(row, step, STEP, "row_state")
            require(row["parent_id"] == q6["id"] and row["request_id"] == q["id"]
                    and row["phase"] == step["pct"] and type(row["rr"]) is int
                    and row["rr"] == int(parent["anchor"][-1]) and row["group"] == group, "row_id")
            z = t[2*j+1][2*j]
            close(row["z_ohm"], z, "z_ohm", 1e-10)
            close(row["dz_mohm"], 1000*(z-local[2*j+1][2*j]), "dz_mohm", 1e-8)
            require(key != zero or row["dz_mohm"] == 0, "zero_delta")
            states[key][lead] = row
    require(not accepted, "incomplete_states")
    for reported, source in (("residual", "system_relative_residual"),
                             ("reciprocity", "reciprocity_ohm"), ("identity", "identity")):
        require(a[reported] == max(x["qc"][source] for x in responses), "quality_max")
    return dict(states=states, zero=local, binding=tuple(a[k] for k in BIND),
                meta=dict(accepted_sha=ah, request_sha=qh, response_sha=rh,
                          request_id=q["id"], parent_id=q6["id"], zero_shift_ohm=shift,
                          max_common=common, local_zero_sha=a["local_zero_sha"],
                          region_sha=a["region_sha"]))


def common_zero(real, approx):
    require(real["binding"] == approx["binding"], "different_origin")
    diff = distance(real["zero"], approx["zero"])
    require(diff < EPS, "different_zero")
    return diff
