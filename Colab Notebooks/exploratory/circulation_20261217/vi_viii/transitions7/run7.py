"""Воспроизводимые таблицы VII. Только операции над геометрией КТ."""
import csv
import io
import platform
from itertools import combinations, product

import geometry7 as g
import inputs7 as src
import screen7
from inputs7 import (HERE, PRIVATE, STATUS, CARD, VOL, LPS, close, check, sha, digest, read, encode,
                     angle, mask_data, verify_prior, np, nib, ph, common)
from geometry7 import batch, evaluate, validate_pair, rot, diff, ratios, stability, token, predict
import scipy
from scipy.stats import qmc
from scipy.spatial.transform import Rotation

INPUT = "0dd438ad180fa320d1ac95c556e224d5e1f6c4b9887c6ca638a562fa60cbbe5a"
SEEDS = (20261217, 20261218)
POWER = 18
STAGES = ("V", "VT", "VTR", "VTRP")
FORMS = ("sphere", "ellipsoid")
LABELS = (*ph.LABELS, "B", "B_in", "B_out", "M_in", "residual")
N = np.count_nonzero


def write(name, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=[*rows[0], "status"], lineterminator="\n")
    writer.writeheader()
    for r in rows:
        check(r.keys() == rows[0].keys(), "mixed_schema")
        writer.writerow({**{k: format(x, ".12g") if isinstance(x, float) else x
                            for k, x in r.items()}, "status": STATUS})
    path = HERE / name
    raw = stream.getvalue().encode()
    file = PRIVATE / (name+".tmp")
    file.write_bytes(raw)
    file.replace(path)
    check(path.read_bytes() == raw, "readback")
    return sha(path)


def key(a, b):
    return token(a["subject"], a["rr"], a["pct"], b["pct"])


def meta(a, b):
    validate_pair(a, b)
    dt = float(diff(a, b, "t_ms"))
    return dict(pair=key(a, b), subject=a["subject"], rr=a["rr"], start=a["pct"], stop=b["pct"],
                t0_ms=a["t_ms"], t1_ms=b["t_ms"], dt_ms=dt, steps=b["index"]-a["index"],
                short_140=int(dt < 140))


def raw_change(a, b, x, y):
    """Точное пересечение бинарных ячеек одной фазовой решётки."""
    close(a["affine"], b["affine"])
    i, j = np.array(a["origin"]), np.array(b["origin"])
    low, high = np.maximum(i, j), np.minimum(i + x.shape, j + y.shape)

    def cut(o):
        return tuple(slice(lo, hi) for lo, hi in zip(low-o, high-o))

    n = N(x[cut(i)] & y[cut(j)]) if np.all(high > low) else 0
    unit = abs(np.linalg.det(np.array(a["affine"])[:3, :3]))/1000
    lost, gained = (a["voxels"]-n)*unit, (b["voxels"]-n)*unit
    close(gained-lost, diff(a, b, "H_ml"))
    return dict(released_ml=lost, occupied_ml=gained, mask_change_ml=lost+gained)


def corners(item, m):
    if item["form"] == "native":
        mask, aff = m
        x = np.array(list(product(*[(-.5, n-.5) for n in mask.shape])))
        return nib.affines.apply_affine(item["source_lps_to_static_lps"] @ aff, x)
    radius = np.sqrt(np.diag(np.linalg.inv(item["Q_mm_inv2"])))
    return np.array([item["center_mm"]-radius, item["center_mm"]+radius])


def domain(pairs, masks):
    bounds = []
    for pack in pairs.values():
        for name in ("native_0", "native_VTRD", "sphere_0", "sphere_VT",
                     "ellipsoid_0", "ellipsoid_VTRD", *("native_"+s for s in STAGES)):
            item = pack[name]
            bounds.extend(corners(item, masks[item["source"]]))
    return np.min(bounds, axis=0), np.max(bounds, axis=0)


def forbidden(subject, anchor):
    """Контрольные метки исходной модели. Не изменяют ни одну форму."""
    entry = common.registry()[subject][0]
    root = common.ROOT / entry["FEM_preparation_directory"]
    paths = dict(body=root / "computational_body_mask.nii.gz", bone=root / "bone_within_domain.nii.gz")
    check(all(sha(p) == anchor["static"][k] for k, p in paths.items()), "torso_version")
    body, bone = [nib.load(p) for p in paths.values()]
    close(body.affine, bone.affine)
    check(body.shape == bone.shape and body.header.get_xyzt_units()[0] == "mm", "torso_grid")
    labels = np.asarray(bone.dataobj).copy()
    check(labels.max() == 1, "bone")
    labels[np.asarray(body.dataobj) == 0] = 2
    return labels, np.linalg.inv(LPS @ body.affine)


def hits(points, static):
    labels, inv = static
    ix = np.floor(nib.affines.apply_affine(inv, points)+.5).astype(int)
    ok = ((ix >= 0) & (ix < labels.shape)).all(axis=1)
    result = np.full(len(ix), 2, np.uint8)
    result[ok] = labels[tuple(ix[ok].T)]
    return result


def compare(actual, fitted, unit):
    n = N(actual ^ fitted)
    return dict(diff_ml=n*unit, dice=1-n/(N(actual)+N(fitted)))


def combine(rows):
    a, b = rows
    check(a.keys() == b.keys(), "replica_schema")
    out = {}
    for k in a:
        if k.endswith("_hits"):
            out[k] = a[k]+b[k]
        else:
            out[k] = (a[k]+b[k])/2
            out[k+"_spread"] = abs(a[k]-b[k])
    return out


def draw(group, pairs, masks, static, bounds, seed):
    low, high = bounds
    points = qmc.scale(qmc.Sobol(3, scramble=True, seed=seed).random_base2(POWER), low, high)
    unit = float(np.prod(high-low)/1000/len(points))
    tissue = hits(points, static)
    state, phases, results = {}, {}, {}
    for a in group:
        idx = a["index"]
        if a is group[0]:
            pack = pairs[key(a, group[1])]
            codes = ("native_0", "sphere_0", "ellipsoid_0")
        else:
            pack = pairs[key(group[0], a)]
            codes = ("native_VTRD", "sphere_VT", "ellipsoid_VTRD")
        occupancy = {pack[k]["form"]: evaluate(pack[k], points, masks[idx]) for k in codes}
        state[idx] = occupancy
        h = occupancy["native"]
        out = {}
        for form, inside in occupancy.items():
            out[form+"_volume_error_ml"] = N(inside)*unit - a["H_ml"]
            out[form+"_bone_hits"] = N(inside & (tissue == 1))
            out[form+"_outside_hits"] = N(inside & (tissue == 2))
            if form != "native":
                out.update({form+"_"+k: v for k, v in compare(h, inside, unit).items()})
        phases[idx] = out
    for a, b in combinations(group, 2):
        pack = pairs[key(a, b)]
        x, y = state[a["index"]], state[b["index"]]
        delta = y["native"].astype(np.int8) - x["native"]
        out = dict(sample_change_ml=N(delta)*unit)
        for form in FORMS:
            model = y[form].astype(np.int8) - x[form]
            out[form+"_increment_error_ml"] = float(np.abs(model-delta).sum())*unit
            out[form+"_change_ml"] = N(model)*unit
        for stage in STAGES:
            item = pack["native_"+stage]
            fitted = evaluate(item, points, masks[item["source"]])
            out[stage+"_diff_ml"] = N(fitted ^ y["native"])*unit
            out[stage+"_bone_hits"] = N(fitted & (tissue == 1))
            out[stage+"_outside_hits"] = N(fitted & (tissue == 2))
        results[key(a, b)] = out
    return phases, results


def describe(a, b):
    R = rot(a, b)
    dx, dy, dz = diff(a, b)
    rx, ry, rz = np.degrees(Rotation.from_matrix(R).as_rotvec())
    la, lb, lc = np.log(ratios(b)/ratios(a))
    close(la+lb+lc, 0)
    return dict(**meta(a, b), dH_ml=diff(a, b, "H_ml"), scale=b["radius"]/a["radius"],
                dx_mm=dx, dy_mm=dy, dz_mm=dz, shift_mm=np.linalg.norm(diff(a, b)),
                rx_deg=rx, ry_deg=ry, rz_deg=rz, angle_deg=angle(R),
                log_a=la, log_b=lb, log_c=lc, **stability(a, b))


def label_delta(a, b):
    out = meta(a, b)
    for k in LABELS:
        u, v = (diff(a["labels"][version], b["labels"][version], k+"_ml") for version in src.VERSIONS)
        out.update({"d"+k+"_v1_ml": u, "d"+k+"_v2_ml": v, "diff_"+k+"_ml": v-u,
                    "opposite_"+k: int(u*v < 0)})
    return out


def frame(a, estimates):
    out = {k: a[k] for k in ("subject", "rr", "pct", "index", "t_ms", "rr_ms", "H_ml", "gap")}
    out.update(edge_faces=sum(a["faces"]), radius_mm=a["radius"],
               a_mm=a["radii"][0], b_mm=a["radii"][1], c_mm=a["radii"][2])
    for kind, q in a["perturb"].items():
        out[kind+"_angle_deg"] = angle(rot(a, q))
        out[kind+"_dH_ml"] = q["H_ml"] - a["H_ml"]
    for version, d in a["labels"].items():
        out.update({version+"_"+k+"_ml": d[k+"_ml"] for k in LABELS})
        out[version+"_B_gap"] = a["blood"][version]["gap"]
    return dict(**out, **a["agreement"], **estimates)


def forecast(cycles):
    """Фиксируем прогноз от первой фазы без индивидуальной настройки."""
    result = []
    for rr in (1, 2):
        group = cycles["U2", rr]
        first = group[0]
        anchor = {k: first[k] for k in ("subject", "pct", "H_ml", "radius", "radii", "axes", "center")}
        donor, = [c for (s, _), c in cycles.items() if s == "U1"
                  and c[0]["pct"] <= anchor["pct"] <= c[-1]["pct"]]
        predicted = {r["pct"]: predict(donor, anchor, r["pct"]) for r in group}
        for a, b in combinations(group, 2):
            ua, ub = predicted[a["pct"]], predicted[b["pct"]]
            row = dict(**meta(a, b), donor_rr=donor[0]["rr"], donor_min=donor[0]["pct"],
                       donor_max=donor[-1]["pct"], decision="outside" if ua is None or ub is None else "test")
            dh = diff(a, b, "H_ml")
            dc = diff(a, b)
            dp = np.log(ratios(b)/ratios(a))
            row.update(dH_ml=dh, fixed_error_ml=abs(dh), fixed_shift_error_mm=np.linalg.norm(dc),
                       fixed_angle_error_deg=angle(rot(a, b)), fixed_log_error=np.linalg.norm(dp))
            if row["decision"] == "test":
                pred = diff(ua, ub, "H_ml")
                row.update(predicted_dH_ml=pred, error_ml=abs(dh-pred), opposite=int(pred*dh < 0),
                           shift_error_mm=np.linalg.norm(diff(ua, ub)-dc),
                           angle_error_deg=angle(rot(ua, ub) @ rot(a, b).T),
                           log_error=np.linalg.norm(np.log(ratios(ub)/ratios(ua))-dp))
            else:
                row.update(predicted_dH_ml="", error_ml="", opposite="", shift_error_mm="",
                           angle_error_deg="", log_error="")
            result.append(row)
    return result


def crosscheck(frames, trans, deltas):
    prior = {token(r["subject"], int(r["rr"]), int(r["initial_pct"]), int(r["final_pct"])): r
             for r in ph.read(VOL / "transitions.csv")}
    modes = {(int(r["rr"]), int(r["pct"])): r for r in ph.read(CARD / "motion.csv")}
    shape = {(int(r["rr"]), int(r["pct"]), r["form"]): float(r["symmetric_diff_ml"])
             for r in ph.read(CARD / "shape.csv") if r["mode"] == "xyz"
             and r["orientation"] == ("none" if r["form"] == "sphere" else "target")}
    check(len(frames) == 27 and len(trans) == len(deltas) == 88, "totals")
    diffs = []
    for t, d in zip(trans, deltas, strict=True):
        check(t["pair"] == d["pair"], "pair_key")
        if t["steps"] == 1:
            ref = prior.pop(t["pair"])
            close([t["dt_ms"], t["dH_ml"], d["dLV_v1_ml"], d["dLV_v2_ml"]],
                  [float(ref[k]) for k in ("dt_ms", "dH_ml", "dLV_v1_ml", "dLV_v2_ml")], .000051)
            if t["subject"] == "U1":
                m = modes[t["rr"], t["stop"]]
                close([t["shift_mm"], t["angle_deg"]], [float(m[k]) for k in ("step_norm_mm", "step_angle_deg")])
        if t["subject"] == "U1" and t["start"] == src.ANCHORS[f"U1_R{t['rr']}"][1]:
            diffs.append(abs(t["VTR_diff_ml"]-shape[t["rr"], t["stop"], "native"]))
    check(not prior, "skipped_prior")
    for f in frames:
        if f["subject"] == "U1":
            for form in FORMS:
                if form == "sphere" or f["pct"] == src.ANCHORS[f"U1_R{f['rr']}"][1]:
                    diffs.append(abs(f[form+"_diff_ml"]-shape[f["rr"], f["pct"], form]))
    check(len(diffs) == 24, "coverage")
    return dict(previous_pairs=23, previous_rotations=10, previous_shapes=len(diffs),
                max_vs_previous_subgrid_ml=max(diffs))


def run():
    data = read(PRIVATE / "frames.json")
    check(data["status"] == STATUS and data["reader"] == sha(src.__file__)
          and data["input_digest"] == digest(data["sources"]) == INPUT
          and verify_prior() == data["dependencies"], "source_lock")
    groups = {(s, j): [a for a in data["frames"] if a["subject"] == s and a["rr"] == j]
              for s in ("U1", "U2") for j in (1, 2)}
    phases, transitions, deltas, packets, screen = [], [], [], {}, []
    for (s, rr), group in groups.items():
        anchor = data["anchors"][f"{s}_R{rr}"]
        masks = {r["index"]: mask_data(r) for r in group}
        packs = {key(a, b): batch(a, b, anchor["center"]+diff(group[0], a))
                 for a, b in combinations(group, 2)}
        packets.update({k: digest(v) for k, v in packs.items()})
        bounds = domain(packs, masks)
        static = forbidden(s, anchor)
        flags = screen7.classify(packs, masks, static)
        for pair, row in flags.items():
            screen.append(dict(pair=pair, **row))
        print(s, rr, "screen", sum(x != "clear" for row in flags.values() for x in row.values()), flush=True)
        samples = [draw(group, packs, masks, static, bounds, seed) for seed in SEEDS]
        for a in group:
            row = frame(a, combine([r[a["index"]] for r, _ in samples]))
            first = a is group[0]
            f = flags[key(a, group[1]) if first else key(group[0], a)]
            for form in ("native", *FORMS):
                name = form + ("_0" if first else "_VT" if form == "sphere" else "_VTRD")
                row[form+"_screen"] = f[name]
                check(f[name] != "clear" or row[form+"_bone_hits"]+row[form+"_outside_hits"] == 0,
                      "missed_frame_conflict")
            phases.append(row)
        for a, b in combinations(group, 2):
            exact = raw_change(a, b, masks[a["index"]][0], masks[b["index"]][0])
            sample = combine([r[key(a, b)] for _, r in samples])
            for stage in STAGES:
                check(flags[key(a, b)]["native_"+stage] != "clear" or
                      sample[stage+"_bone_hits"]+sample[stage+"_outside_hits"] == 0, "missed_pair_conflict")
            transitions.append(dict(**describe(a, b), **exact, **sample))
            deltas.append(label_delta(a, b))
        print(s, rr, len(packs), flush=True)
        del masks, static
    control = crosscheck(phases, transitions, deltas)
    transfer = forecast(groups)
    tables = {"frames.csv": phases, "transitions.csv": transitions,
              "chambers.csv": deltas, "transfer.csv": transfer, "screen.csv": screen}
    pub = dict(status=STATUS, input_digest=INPUT, frames_sha=sha(PRIVATE / "frames.json"),
               reader_sha=sha(src.__file__), geometry_sha=sha(g.__file__), runner_sha=sha(__file__),
               screen_sha=sha(screen7.__file__),
               versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                             nibabel=nib.__version__), seeds=SEEDS, power=POWER, control=control, packets=packets,
               tables={name: write(name, rows) for name, rows in tables.items()})
    (HERE / "checks.json").write_bytes(encode(pub))
    print(control, flush=True)


if __name__ == "__main__":
    run()
