"""Read the locked L0 and II geometry only. All indices inside Python are zero-based."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
OUT = HERE / "private"
ARMS = HERE.parents[1]
ES = ARMS.parent
II = ES / "refinement"
VERSION = "19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36"
sys.path.insert(0, str(ARMS))

import numpy as np
import psutil
from scipy.io import loadmat

import arm_data as origin
from arm_data import FIXED, SIDES, ROOT, STATUS, near, require, series, volume, unique
from experiment import sha, pinned

LEVELS = (("U1", 1), ("U2", 1), ("U1", 2), ("U2", 2))
CHUNK = 40000


def room():
    # Keep 25 GiB available to II even if this process reaches its 5 GiB ceiling.
    require(psutil.virtual_memory().available > 30 * 2**30, "insufficient memory reserve for II")


def plan():
    p = pinned(II / "private/runs" / VERSION / "plan.json", VERSION)
    require(p["device"] == "Scorpion" and p["frequency"] == 100000
            and p["kind"] == "refinement_L1_L2", "series II source")
    return p["inputs"]


def load_root(subject):
    require(subject in ("U1", "U2"), "unexpected subject")
    room()
    for path, stamp in (
        (ARMS / "arm_data.py", "e78eebf78b98c7724dcba8e35e719e7da71ea83892f54a100490aff6d940539e"),
        (ES / "arms/scenarios.py", "8d892bfde049b13b304b89605ba96142165945d5cef1c555fc4d30b6e69b7ff1"),
        (ES / "series/queue_ctl.py", "fe222937fac1ae1bba38e0dd6a4db5a1e1c5b24786f919f2c76e564d77523a6d"),
        (ES / "series/experiment.py", "4bc5a79c0972d13c1c070e830d2c1e9fc64c833f1f1b858c3e20333c6d87de38"),
    ):
        require(sha(path) == stamp, "dependency changed: " + path.name)
    # Anatomy regenerates the support integral in memory. Give it a private III destination.
    previous = origin.PRIVATE
    try:
        origin.PRIVATE = OUT / "anchor"
        a = origin.Anatomy(subject, *origin.load_archive())
    finally:
        origin.PRIVATE = previous
    selected = np.isin(a.z, (1, 2, 3))
    for side, _, _ in SIDES:
        folder = ROOT / subject / side
        for shape in FIXED:
            with np.load(folder / (shape + "_change.npz"), allow_pickle=False) as edit:
                selected[edit["changed"]] = True
    a.ids = np.flatnonzero(selected)
    a.zones = a.z[a.ids]
    a.mesh_sha = a.files["mesh"]["sha"]
    a.level = 0
    a.soft = a.f[a.ids, 0]
    require((a.soft == 1).all(), "L0 union intersects other tissues")
    return a


def subset_positions(ids, wanted):
    loc = np.searchsorted(ids, wanted)
    require((loc < len(ids)).all() and np.array_equal(ids[loc], wanted), "missing parent in union")
    return loc


def parent_coordinates(x, e, y, f):
    """For corresponding tetrahedra, express each child vertex in its parent."""
    t = x[e]
    u = (y[f] - t[:, :1]) @ np.linalg.inv(t[:, 1:] - t[:, :1])
    w = np.concatenate((1 - u.sum(axis=2, keepdims=True), u), axis=2)
    require(np.isfinite(w).all() and w.min() >= -1e-7 and w.max() <= 1+1e-7,
            "child outside parent")
    err = np.max(np.abs(w @ t - y[f]))
    require(err <= 1e-9, "barycentric reconstruction")
    return w, float(err)


def check_sums(parent_vol, child_vol, ix):
    require(np.isfinite(parent_vol).all() and np.isfinite(child_vol).all()
            and (parent_vol > 0).all() and (child_vol > 0).all(), "volume sign")
    sums = np.bincount(ix, weights=child_vol, minlength=len(parent_vol))
    require((sums > 0).all() and np.allclose(sums, parent_vol, rtol=1e-10, atol=1e-13),
            "sum of child volumes")
    return float(np.max(np.abs(sums / parent_vol - 1)))


def batches(n):
    for i in range(0, n, CHUNK):
        yield slice(i, min(i + CHUNK, n))


def all_volumes(x, e):
    return np.concatenate([volume(x, e[k]) for k in batches(len(e))])


def check_lineage(parent, child, ix):
    unique_vertices = len(parent.x)
    require(np.array_equal(child.x[:unique_vertices], parent.x), "parent vertices changed")
    require(len(ix) == len(child.e) and ix[0] == 0 and ix[-1] == len(parent.e) - 1
            and (np.diff(ix) >= 0).all(), "invalid lineage")
    error = 0.
    count = 0
    for k in batches(len(ix)):
        a, b = parent.e[ix[k]], child.e[k]
        split = np.any(a != b, axis=1)
        if split.any():
            _, delta = parent_coordinates(parent.x, a[split], child.x, b[split])
            error = max(error, delta)
            count += int(split.sum())
    rel = check_sums(all_volumes(parent.x, parent.e), child.volume, ix)
    return error, rel, count


def pure(f):
    return (f[:, 0] == 1) & (f[:, 1:] == 0).all(axis=1)


def verify_soft(root, prev, ids, parents, immediate, changed, frac):
    """Reconstruct the q4096 rules of refinement/mesh/parts.py for the union."""
    fresh = root.f[parents[ids]].copy()
    old_idx = subset_positions(prev.ids, immediate[ids])
    common, pos, ix = np.intersect1d(ids, changed, assume_unique=True, return_indices=True)
    fresh[pos] = frac[ix]
    require(pure(fresh).all(), "non-soft II fresh cell in selected union")
    require((prev.soft[old_idx] == 1).all(), "non-soft II inherited cell in selected union")
    return fresh[:, 0].copy(), old_idx, len(common)


def contact_support(s, level, g, source, x):
    d = II / "pads/private" / f"{s}_L{level}"
    p = pinned(d / "ready.json", source["pads"])
    require(p["subject"] == s and p["level"] == level and p["roles"] == series.ROLES
            and p["leads"] == g["leads"] and p["mesh_sha"] == g["sha"]
            and p["mesh_marker_sha"] == source["grid"] and p["placement"] == g["placement"]
            and p["manifest_sha"] == series.ARCHIVE and p["contacts_sha"] == g["contacts_sha"],
            "contact origin")
    for field in ("pads", "support"):
        require(sha(d / (field + ".mat")) == p[field + "_sha"] == source["files"][field],
                "contact payload")
    pd, extra = loadmat(d / "pads.mat"), loadmat(d / "support.mat")
    require(pd["zc"].item() == .01, "contact impedance")
    geo = pinned(d / "geometry.json", p["geometry_sha"])
    groups = {}
    for lead in p["leads"]:
        for i, role in enumerate(series.ROLES, 1):
            key = lead + "_" + str(i)
            row, = [v for v in geo["rows"] if v["lead"] == lead and v["role"] == role]
            require(row["subject"] == s and row["level"] == level and row["status"] == STATUS,
                    "pole identity")
            if lead == "A":
                faces = pd["face" + str(i)] - 1
                nodes = np.unique(faces)
                a, b, c = x[faces].transpose(1, 0, 2)
                weights = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
                centroid = np.average((a + b + c) / 3, axis=0, weights=weights)
            else:
                nodes = extra["nodes" + key].ravel() - 1
                weights = extra["mass" + key].sum(axis=1) * .01 * 1e6
                centroid = np.average(x[nodes], axis=0, weights=weights)
                require(abs(weights.sum() - np.pi * 2.5**2) < 1e-4, "nominal area")
            unique(nodes, len(x))
            require(len(nodes) == row["nodes"], "support size")
            near(weights.sum(), row["area_mm2"], "patch area")
            near(centroid, geo["contacts"][key]["centre"], "patch centroid")
            groups[key] = nodes
    require(len(groups) == p["contacts"] == 4 * len(g["leads"]), "contact count")
    return groups


class Grid:
    def __init__(self, a, prev, level):
        room()
        s = self.subject = a.subject
        require((s, level) in LEVELS and prev.level + 1 == level
                and prev.subject == s, "level or participant")
        self.level = level
        self.key = f"{s}_L{level}"
        self.dest = OUT / self.key
        folder = II / "mesh/private" / self.key
        inputs = plan()
        meta = inputs[self.key + "_fresh"]
        for variant in ("fresh", "inherit"):
            v = inputs[self.key + "_" + variant]
            require(v["grid"] == meta["grid"] and v["pads"] == meta["pads"]
                    and all(v["files"][k] == meta["files"][k] for k in ("mesh", "pads", "support")),
                    "different geometry for fresh and inherit")
            parts = pinned(folder / ("parts_" + variant + ".json"), v["operator"])
            require(parts["mesh"] == meta["files"]["mesh"] and parts["variant"] == variant
                    and parts["zone"] == a.files["zones"]["sha"]
                    and parts["fraction_source"] == a.files["frac"]["sha"]
                    and parts["previous_sha"] == prev.mesh_sha, "II material source")
        g = pinned(folder / "ready.json", meta["grid"])
        self.mesh_sha = g["sha"]
        require(g["subject"] == s and g["level"] == level and g["parent_sha"] == a.mesh_sha
                and g["previous_sha"] == prev.mesh_sha and g["prep_sha"] == a.files["frac"]["sha"]
                and g["quality"]["passed"] and g["surface"]["passed"] and g["root_surface"]["passed"]
                and g["leads"] == [k for k in series.CODES if (s, k) != ("U1", "T3")]
                and g["sha"] == meta["files"]["mesh"] == sha(folder / "mesh.mat"),
                "series II mesh identity")
        m = loadmat(folder / "mesh.mat", variable_names=[
            "nodes_mm", "elems", "boundary", "parent", "immediate_parent", "changed", "frac"])
        self.x, self.e, self.boundary = m["nodes_mm"], m["elems"] - 1, m["boundary"] - 1
        require(self.x.shape == (g["nodes"], 3) and self.x.dtype == np.float64 and
                self.e.shape == (g["elements"], 4) and self.e.min() >= 0 and
                self.e.max() < len(self.x), "mesh indexing")
        self.groups = contact_support(s, level, g, meta, self.x)
        self.support = np.unique(np.concatenate(list(self.groups.values())))
        self.parent = parent = m["parent"].ravel() - 1
        self.immediate = ip = m["immediate_parent"].ravel() - 1
        require(ip.min() == 0 and ip.max() == len(prev.e) - 1, "immediate parent range")
        require(np.array_equal(parent, ip if level == 1 else prev.parent[ip]), "root chain")
        self.volume = all_volumes(self.x, self.e)
        self.root_qc = check_lineage(a, self, parent)
        self.prev_qc = self.root_qc if level == 1 else check_lineage(prev, self, ip)
        changed = m["changed"].ravel() - 1
        unique(changed, len(parent))
        require(len(changed) == self.root_qc[2] and
                np.all(np.any(self.e[changed] != a.e[parent[changed]], axis=1)), "changed lineage")
        mask = np.zeros(len(a.e), bool)
        mask[a.ids] = True
        self.ids = ids = np.flatnonzero(mask[parent])
        self.ix0 = subset_positions(a.ids, parent[ids])
        self.zones = a.z[parent[ids]]
        self.soft, self.ix_prev, self.remapped = verify_soft(
            a, prev, ids, parent, ip, changed, m["frac"])
        require(np.array_equal(prev.zones[self.ix_prev], self.zones)
                and np.array_equal(self.zones, a.zones[self.ix0]), "zone change")
        self.local = self.e[ids]
        self.dst = (self.zones >= 1) & (self.zones <= 3)
        require(np.isin(self.zones, range(5)).all(), "unknown zone")
        self.side = {side: np.isin(parent[ids], a.ref[side]["ids"]) for side, _, _ in SIDES}
        require(np.array_equal(self.side["L"] ^ self.side["R"], self.dst)
                and not (self.side["L"] & self.side["R"]).any(), "side union")
        print(self.key, "verified", len(ids), "zones", np.bincount(self.zones),
              "contacts", len(self.groups), flush=True)
