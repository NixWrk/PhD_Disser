"""Серия VII. Входы для прямого сравнения по известным фазам. Электрических процедур нет."""
from itertools import combinations
from inputs7 import (PRIVATE, STATUS, angle, check, close, digest, mask_data, motion, np,
                     read, sha, verify_prior)
import inputs7
from scipy.spatial.transform import Rotation, Slerp

# Поднаборы V (объём), T (перенос), R (поворот), D (остальная форма).
SUBSETS = ["".join(c) or "0" for n in range(5) for c in combinations("VTRD", n)]
SCENARIOS = {"native": SUBSETS + ["P", "VTRP"], "ellipsoid": SUBSETS,
             "sphere": ["0", "V", "T", "VT"]}


def rot(a, b):
    return motion.frame_rotation(np.array(a["axes"]), np.array(b["axes"]))


def ratios(a):
    return np.array(a["radii"])/a["radius"]


def diff(a, b, field="center"):
    return np.subtract(b[field], a[field])


def validate_pair(a, b):
    check(a["subject"] == b["subject"] and a["subject"] in ("U1", "U2")
          and a["rr"] == b["rr"] and a["rr"] in (1, 2)
          and a["index"] < b["index"] and a["pct"] < b["pct"]
          and a["t_ms"] < b["t_ms"], "pair_scope")
    close(a["rr_ms"], b["rr_ms"])
    close(diff(a, b, "t_ms"), (b["pct"]-a["pct"])*a["rr_ms"]/100, 1.e-5)


def recipe(a, b, pivot, form, factors):
    """Положение первого кадра пары задано в LPS статической модели, мм."""
    validate_pair(a, b)
    check(form in SCENARIOS and factors in SCENARIOS[form], "unsupported_factors")
    target_shape = "D" in factors
    src = b if target_shape else a
    volume = (b if "V" in factors else a)["H_ml"]
    scale = np.cbrt(volume / src["H_ml"])
    center = np.array(pivot) + (diff(a, b) if "T" in factors else 0)
    # D включает остаточную форму после снятия поворота и изменения масштаба.
    basis = np.eye(3)
    if ("R" in factors) != target_shape:
        basis = rot(a, b) if "R" in factors else rot(a, b).T
    if "P" in factors:
        axes = np.array(a["axes"])
        basis = basis @ axes @ np.diag(ratios(b)/ratios(a)) @ axes.T
    linear = scale*basis
    close(np.linalg.det(linear)*src["H_ml"], volume)
    item = dict(form=form, factors=factors, volume_ml=volume, center_mm=center.tolist(),
                subject=a["subject"], rr=a["rr"], start=a["pct"], stop=b["pct"],
                source=src["index"], V="V" in factors, T="xyz" if "T" in factors else "fixed",
                R="R" in factors, D=target_shape, P="P" in factors)
    if form == "native":
        M = np.eye(4)
        M[:3, :3] = linear
        M[:3, 3] = center-linear @ src["center"]
        item.update(source_lps_to_static_lps=M.tolist(), source_sha256=src["sha"])
        close(M[:3, :3] @ src["center"] + M[:3, 3], center)
    else:
        E = np.eye(3)*src["radius"] if form == "sphere" else np.array(src["axes"])*src["radii"]
        B = linear @ E
        Q = np.linalg.inv(B @ B.T)
        close(4*np.pi/(3000*np.sqrt(np.linalg.det(Q))), volume)
        item["Q_mm_inv2"] = Q.tolist()
    return item


def batch(a, b, pivot):
    items = {f"{form}_{s}": recipe(a, b, pivot, form, s)
             for form, names in SCENARIOS.items() for s in names}
    full = items["native_VTRD"]
    M = np.array(full["source_lps_to_static_lps"])
    close(M[:3, :3], np.eye(3))
    close(M[:3, 3], np.array(pivot)-a["center"])
    close(full["center_mm"], items["sphere_VT"]["center_mm"])
    close(full["center_mm"], items["ellipsoid_VTRD"]["center_mm"])
    return items


def evaluate(item, points, data):
    """Проверка принадлежности точек N×3 в мм LPS. Массив data = (mask, affine) для native."""
    if item["form"] != "native":
        d = points - item["center_mm"]
        return np.einsum("ni,ij,nj->n", d, item["Q_mm_inv2"], d) <= 1
    mask, aff = data
    inv = np.linalg.inv(np.array(item["source_lps_to_static_lps"]) @ aff)
    ix = np.floor(points @ inv[:3, :3].T + (inv[:3, 3]+.5)).astype(np.int32)
    ok = np.logical_and(ix >= 0, ix < mask.shape).all(axis=1)
    result = np.zeros(len(ix), bool)
    result[ok] = mask[tuple(ix[ok].T)]
    return result


def stability(a, b):
    R = rot(a, b)
    delta = diff(a, b)
    out = {}
    for kind in a["perturb"]:
        x, y = a["perturb"][kind], b["perturb"][kind]
        out[kind + "_rotation_diff_deg"] = angle(rot(x, y) @ R.T)
        out[kind + "_one_end_deg"] = max(angle(rot(p, q) @ R.T) for p, q in ((a, y), (x, b)))
        out[kind + "_shift_diff_mm"] = float(np.linalg.norm(diff(x, y) - delta))
        out[kind + "_dH_diff_ml"] = diff(x, y, "H_ml") - diff(a, b, "H_ml")
    for v in ("v1", "v2"):
        x, y = a["blood"][v], b["blood"][v]
        out[f"B_{v}_angle_deg"] = angle(rot(x, y))
    b1, b2 = [rot(a["blood"][v], b["blood"][v]) for v in ("v1", "v2")]
    out["B_rotation_diff_deg"] = angle(b2 @ b1.T)
    return out


def interpolate(donor, pct):
    check(len(donor) >= 2 and all(r["subject"] == "U1" and r["rr"] == donor[0]["rr"]
                                  for r in donor), "donor_scope")
    p = [r["pct"] for r in donor]
    check(np.all(np.diff(p) > 0), "donor_order")
    if not p[0] <= pct <= p[-1]:
        return None
    j = min(len(p)-2, np.searchsorted(p, pct, side="right")-1)
    a, b = donor[j:j+2]
    u = (pct-a["pct"])/(b["pct"]-a["pct"])
    rotation = Slerp([0, 1], Rotation.from_matrix([np.eye(3), rot(a, b)]))(u).as_matrix()
    return dict(H_ml=a["H_ml"] + u*diff(a, b, "H_ml"), center=a["center"]+u*diff(a, b),
                axes=rotation @ a["axes"], log_ratio=(1-u)*np.log(ratios(a))+u*np.log(ratios(b)))


def predict(donor, anchor, pct):
    """На входе от У2 только одна опора и процент R–R. Сопоставление на уровне параметров."""
    check(anchor["subject"] == "U2" and anchor["pct"] <= pct, "recipient_scope")
    x = interpolate(donor, anchor["pct"])
    y = interpolate(donor, pct)
    if x is None or y is None:
        return None
    radius = np.cbrt(3000*x["H_ml"]/(4*np.pi))
    h = anchor["H_ml"] * y["H_ml"]/x["H_ml"]
    return dict(H_ml=h, center=anchor["center"] + anchor["radius"]*diff(x, y)/radius,
                axes=rot(x, y) @ anchor["axes"], radius=anchor["radius"]*np.cbrt(h/anchor["H_ml"]),
                radii=ratios(anchor)*np.exp(diff(x, y, "log_ratio"))*np.cbrt(3000*h/(4*np.pi)))


def token(subject, rr, start, stop):
    return f"{subject}_R{rr}_{start:02}_{stop:02}"


def packet(subject, rr, start, stop):
    """Чтение проверенных входов без записи, сеток, электродов и вызова решателя."""
    check(subject in ("U1", "U2") and rr in (1, 2) and start < stop, "scope")
    verify_prior()
    pub = read(PRIVATE.parent / "checks.json")
    path = PRIVATE / "frames.json"
    check(sha(path) == pub["frames_sha"] and sha(__file__) == pub["geometry_sha"]
          and sha(inputs7.__file__) == pub["reader_sha"], "release")
    data = read(path)
    name = f"{subject}_R{rr}"
    key = token(subject, rr, start, stop)
    check(key in pub["packets"] and data["status"] == STATUS, "unknown_pair")
    cycle = {m["pct"]: m for m in data["frames"] if (m["subject"], m["rr"]) == (subject, rr)}
    a, b = cycle[start], cycle[stop]
    ref = cycle[min(cycle)]
    vi = data["anchors"][name]
    items = batch(a, b, vi["center"] + diff(ref, a))
    check(digest(items) == pub["packets"][key], "packet_digest")
    screen = PRIVATE.parent / "screen.csv"
    check(sha(screen) == pub["tables"]["screen.csv"], "screen_digest")
    row, = [r for r in inputs7.ph.read(screen) if r["pair"] == key]
    flags = {k: row[k] for k in items}
    return dict(id=key, subject=subject, anchor=name, anchor_vi_sha=vi["sha"], status=STATUS,
                static_masks=vi["static"], dt_ms=b["t_ms"]-a["t_ms"], screen=flags,
                items={k: v for k, v in items.items() if flags[k] == "clear"},
                masks={m["index"]: mask_data(m) for m in (a, b)}, electrical_release=False)
