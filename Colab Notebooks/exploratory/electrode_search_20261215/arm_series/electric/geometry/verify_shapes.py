"""Reopen the delivered geometry. Independent checks of materials, coordinates and volumes."""
from importlib import import_module
from itertools import combinations

from grid import (II, VERSION, SIDES, FIXED, LEVELS, STATUS, batches, loadmat, np, require, sha,
                  near, series, room, Grid, load_root, unique)
from arm_data import BONE_MM, check_masks, read
from transfer_arms import previous
from nested import volumes
from scipy.spatial import ConvexHull

# Use the same shape quality limits and signed triple product as the mesh preparation.
quality_tool = import_module(volumes.__module__)
require(sha(quality_tool.__file__) ==
        "7892576f6d8d4fe4f53bee38c0b028868a01dd4db78ac7b1aae5e6f4d10eabe6", "mesh quality code")
KEYS = {"x", "ids", "zones", "bone", "fat", "bone_inherit", "fat_inherit"}


def original_fractions(a, grid):
    """Expand all five columns as in II, including the unmodified part of zone 4."""
    if grid.level == 0:
        return a.f
    src = II / "mesh/private" / grid.key / "mesh.mat"
    require(sha(src) == grid.mesh_sha, "source changed")
    m = loadmat(src, variable_names=["changed", "frac"])
    f = a.f[grid.parent]
    f[m["changed"].ravel() - 1] = m["frac"]
    return f


def full_zone_check(a, prev, g):
    fresh = original_fractions(a, g)
    inherited = original_fractions(a, prev)[g.immediate]
    zone = a.z[g.parent]
    prev_zones = a.z if prev.level == 0 else a.z[prev.parent]
    require(np.array_equal(zone, prev_zones[g.immediate]), "lost zone in immediate mapping")
    chosen = np.zeros(len(g.e), bool)
    chosen[g.ids] = True
    joint = zone == 4
    require(np.array_equal(zone[g.ids], g.zones), "union zone")
    changing_joint = joint & chosen
    row = dict(subject=g.subject, level=g.level, nodes=len(g.x), elements=len(g.e),
               ids=len(g.ids), extension=int(g.dst.sum()), joint_total=int(joint.sum()),
               joint_in_ids=int(changing_joint.sum()), zone0_in_ids=int((g.zones == 0).sum()),
               reintegrated_in_ids=g.remapped, contacts=len(g.groups))
    for label, f in (("fresh", fresh), ("inherit", inherited)):
        require((f >= 0).all() and (f.sum(1) == 1).all(), "incomplete original material fractions")
        nonsoft = np.any(f[:, 1:] > 0, axis=1)
        row[label + "_nonsoft_in_ids"] = int(np.sum(nonsoft & chosen))
        row[label + "_nonsoft_joint_outside"] = int(np.sum(nonsoft & joint & ~chosen))
        require(not np.any(nonsoft & chosen), "nonsoft original replacement")
    row.update(root_split=g.root_qc[2], immediate_split=g.prev_qc[2],
               root_error_mm=g.root_qc[0], immediate_error_mm=g.prev_qc[0],
               root_rel=g.root_qc[1], immediate_rel=g.prev_qc[1], status=STATUS)
    return row


def hull_fraction(values, level):
    """Independent clip on a unit reference simplex for a sample of partial cells."""
    xyz = np.vstack([np.zeros((1, 3)), np.eye(3)])
    inside = values < level
    if not inside.any():
        return 0.
    if inside.all():
        return 1.
    pts = list(xyz[inside])
    for i, j in combinations(range(4), 2):
        if inside[i] != inside[j]:
            t = (level - values[i]) / (values[j] - values[i])
            pts.append(xyz[i] + t * (xyz[j] - xyz[i]))
    return ConvexHull(pts).volume * 6


def check_p1(parent, child, values, expected):
    """Verify the affine field by its gradient, independently of barycentric inversion."""
    grad = np.linalg.solve(parent[:, 1:] - parent[:, :1], values[:, 1:] - values[:, :1])
    estimate = values[:, :1] + (child - parent[:, :1]) @ grad
    err = float(np.max(np.abs(estimate - expected)))
    require(err < 1e-9, "P1 on refined tetrahedra")
    return err


def gradient_check(prev, g, xprev, x):
    require(np.array_equal(x[:len(prev.x)], xprev), "changed previous vertices")
    err = 0.
    for k in batches(len(g.ids)):
        a = prev.e[g.immediate[g.ids[k]]]
        b = g.local[k]
        split = np.any(a != b, axis=1)
        if split.any():
            a, b = a[split], b[split]
            err = max(err, check_p1(prev.x[a], g.x[b], xprev[a], x[b]))
    return err


def clip_sample(a, g, edits, data):
    err, count = 0., 0
    for side, _, _ in SIDES:
        r = a.ref[side]
        for field in ("bone", "fat"):
            f = data[field]
            cut = BONE_MM if field == "bone" else edits[side]["threshold_mm"].item()
            partial = np.flatnonzero(g.side[side] & (f > 1e-5) & (f < 1-1e-5))
            require(len(partial) > 0, "missing partial cells")
            ix = partial[np.linspace(0, len(partial) - 1, min(12, len(partial)), dtype=int)]
            src = a.e[g.parent[g.ids[ix]]]
            t = a.x[src]
            u = g.x[g.local[ix]]
            radial = r["r_mm"][np.searchsorted(r["vertices"], src)]
            grad = np.linalg.solve(t[:, 1:] - t[:, :1], (radial[:, 1:] - radial[:, :1])[..., None])
            vals = radial[:, :1] + ((u - t[:, :1]) @ grad)[..., 0]
            below = np.array([hull_fraction(v, cut) for v in vals])
            observed = f[ix] if field == "bone" else 1 - f[ix]
            err = max(err, float(np.max(np.abs(observed - below))))
            count += len(ix)
    require(err < 1e-9, "independent clipping")
    return err, count


def check_package(data, g):
    require(set(data) == KEYS, "NPZ fields")
    x = data["x"]
    require(x.dtype == np.float64 and x.shape == g.x.shape and np.isfinite(x).all(),
            "mesh coordinates")
    unique(data["ids"], len(g.e))
    require(np.array_equal(data["ids"], g.ids) and np.array_equal(data["zones"], g.zones),
            "index or zone mismatch")
    for key in ("bone", "fat", "bone_inherit", "fat_inherit"):
        f = data[key]
        require(f.dtype == np.float64 and f.shape == g.ids.shape and np.isfinite(f).all()
                and (f >= 0).all() and (f <= 1).all() and not f[~g.dst].any(), "mask " + key)
    require(np.array_equal(x[g.support], g.x[g.support]), "shifted surface contact")


def check_inheritance(data, prior, ix):
    for field in ("bone", "fat"):
        require(np.array_equal(data[field + "_inherit"], prior[field][ix]),
                "immediate fresh " + field + " not inherited")


def check_shape(a, prev, g, shape):
    data = previous(g, shape)
    check_package(data, g)
    x = data["x"]
    near(loadmat(g.dest / (shape + ".mat"))["nodes_mm"], x, "MAT geometry", 0)
    x0, edits = a.combine(shape)
    require(np.array_equal(x[:len(a.x)], x0), "reference vertices")
    prior = dict(x=x0, bone=np.zeros(len(a.ids)), fat=np.zeros(len(a.ids)))
    for side, _, _ in SIDES:
        start = np.searchsorted(a.ids, a.ref[side]["ids"])
        for field in ("bone", "fat"):
            prior[field][start] = edits[side][field]
    direct_fat = prior["fat"][g.ix0]
    if g.level == 2:
        prior = previous(prev, shape)
    check_inheritance(data, prior, g.ix_prev)
    direct_change = np.abs(data["fat_inherit"] - direct_fat)
    if g.level == 2:
        require((direct_change > 1e-12).any(), "L2 inheritance indistinguishable from L0")
    err = gradient_check(prev, g, prior["x"], x)
    hull_error, samples = clip_sample(a, g, edits, data)
    v = np.concatenate([volumes(x, g.local[k]) for k in batches(len(g.ids))]) / 1000
    require((v > 0).all(), "signed child volume")
    stats = read(g.dest.parent / "checks" / g.key / (shape + ".json"))
    require((stats["subject"], stats["level"], stats["shape"]) == (g.subject, g.level, shape),
            "audit identity")
    for mask in g.side.values():
        for suffix in ("", "_inherit"):
            check_masks(data["bone" + suffix][mask], data["fat" + suffix][mask], v[mask])
    for key in ("bone", "fat", "bone_inherit", "fat_inherit"):
        near(v @ data[key], stats[key + "_ml"], "material balance")
    moved = np.any(x != g.x, axis=1)
    updated = g.local[moved[g.local].any(1)]
    require(bool(len(updated)) == (shape != "reference"), "missing displacement")
    if len(updated):
        qc = quality_tool.quality(x, updated)
        require(qc["passed"], "deformed mesh quality")
        mean_ratio, condition = qc["mean_ratio_minimum"], qc["edge_condition_maximum"]
    else:
        mean_ratio, condition = "", ""
    df = data["fat"] - data["fat_inherit"]
    stats.update(changed_elements=len(updated), mean_ratio_min=mean_ratio, condition_max=condition,
                 p1_previous_mm=err, hull_samples=samples, hull_error=hull_error,
                 different_from_L0_fat=int((direct_change > 1e-12).sum()),
                 fat_redistributed_ml=float(.5 * (v @ np.abs(df))),
                 max_fat_fraction_difference=float(np.max(np.abs(df))))
    return stats, moved


def check_grid(s, level):
    require((s, level) in LEVELS, "grid")
    room()
    a = load_root(s)
    prev = a if level == 1 else Grid(a, a, 1)
    g = Grid(a, prev, level)
    summary = full_zone_check(a, prev, g)
    rows = []
    moved = np.zeros(len(g.x), bool)
    for shape in FIXED:
        report, changed = check_shape(a, prev, g, shape)
        moved |= changed
        rows.append(report)
    actual = g.dst.copy()
    actual |= moved[g.local].any(1)
    require(actual.all() and int(np.count_nonzero(moved[g.e].any(1))) ==
            int(np.count_nonzero(moved[g.local].any(1))), "not the common union")
    contacts = []
    for key, nodes in g.groups.items():
        lead, index = key.split("_")
        require(not moved[nodes].any(), "contact drift")
        contacts.append(dict(subject=s, level=level, lead=lead, role=series.ROLES[int(index)-1],
                             nodes=len(nodes), forms=len(FIXED), moved_nodes=0, shift_mm=0,
                             flag="posterior_contour" if lead in ("R100", "R200") else "",
                             disputed_U2=int(s == "U2" and lead.startswith("R")), status=STATUS))
    return dict(levels=[summary], forms=rows, contacts=contacts)
