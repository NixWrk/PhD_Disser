"""Transfer L0 P1 deformation and material boundaries onto the frozen II levels."""
import argparse
import io
from grid import (Grid, OUT, VERSION, SIDES, FIXED, LEVELS, STATUS, load_root, parent_coordinates,
                  all_volumes, batches, check_sums, require, sha, np, origin, volume)
from arm_data import MANIFEST, BONE_MM, check_masks, read, queue, cdf, unpack
from scipy.io import savemat, loadmat


def projection(a, g):
    """Build child material coordinates from the affine scalar field on L0."""
    root = a.e[g.parent[g.ids]]
    split = np.flatnonzero(np.any(g.local != root, axis=1))
    w = np.empty((len(split), 4, 4))
    for k in batches(len(split)):
        i = split[k]
        w[k], _ = parent_coordinates(a.x, root[i], g.x, g.local[i])
    radial = np.zeros(len(a.x))
    for side, _, _ in SIDES:
        r = a.ref[side]
        radial[r["vertices"]] = r["r_mm"]
    field = radial[root]
    field[split] = np.einsum("nij,nj->ni", w, field[split])
    return split, w, np.sort(field, axis=1)


def deform(a, g, x0, split, w):
    delta = x0 - a.x
    x = g.x.copy()
    x[:len(x0)] = x0
    worst = 0.
    # Shared vertices must receive the same displacement from every incident parent.
    for k in batches(len(split)):
        i = split[k]
        dst = g.local[i]
        src = a.e[g.parent[g.ids[i]]]
        x[dst] = g.x[dst] + w[k] @ delta[src]
    x[:len(x0)] = x0
    for k in batches(len(split)):
        i = split[k]
        worst = max(worst, float(np.max(np.abs(x[g.local[i]] - w[k] @ x0[a.e[g.parent[g.ids[i]]]]))))
    require(worst < 1e-9, "P1 displacement discrepancy")
    moved = np.any(x != g.x, axis=1)
    require(not moved[g.support].any(), "contact displacement")
    permitted = np.zeros(len(g.e), bool)
    permitted[g.ids] = True
    require(not (moved[g.e].any(1) & ~permitted).any(), "movement outside replacement set")
    skin = g.boundary[moved[g.boundary].any(1)]
    gap = origin.clear_of_disks(g.x, x, skin, a.disks)
    return x, worst, gap


def previous(prev, shape):
    path = prev.dest / (shape + ".npz")
    m = read(path.with_suffix(".json"))
    require(m["ok"] is True and m["subject"] == prev.subject and m["level"] == prev.level
            and m["series_ii"] == VERSION and m["root_manifest"] == MANIFEST
            and m["shape"] == shape and m["mesh_sha"] == prev.mesh_sha
            and m["sha"] == sha(path) and m["nodes_sha"] == sha(path.with_suffix(".mat")),
            "inheritance source")
    data = unpack(path)
    require(np.array_equal(data["ids"], prev.ids) and np.array_equal(data["zones"], prev.zones),
            "previous ordering")
    return data


def prepare_shape(a, prev, g, maps, shape):
    require(shape in FIXED, "unapproved shape")
    split, w, radial = maps
    x0, edits = a.combine(shape)
    x, p1, gap = deform(a, g, x0, split, w)
    v0 = volume(x0, a.e[a.ids])
    v = all_volumes(x, g.local)
    rel0 = check_sums(v0, v, g.ix0)
    old_bone, old_fat = np.zeros((2, len(a.ids)))
    bone, fat = np.zeros((2, len(g.ids)))
    for side, _, poles in SIDES:
        a.audit_side(shape, x0, edits, side, poles)
        c = edits[side]
        idx = np.searchsorted(a.ids, a.ref[side]["ids"])
        old_bone[idx], old_fat[idx] = c["bone"], c["fat"]
        sel = g.side[side]
        bone[sel] = cdf(radial[sel], BONE_MM)
        fat[sel] = 1 - cdf(radial[sel], c["threshold_mm"].item())
    if g.level == 1:
        old_v, bprev, fprev = v0, old_bone, old_fat
    else:
        prior = previous(prev, shape)
        require(np.array_equal(x[:len(prev.x)], prior["x"]), "L1 shared vertices")
        old_v = all_volumes(prior["x"], prev.local)
        bprev, fprev = prior["bone"], prior["fat"]
    rel = check_sums(old_v, v, g.ix_prev)
    bi, fi = bprev[g.ix_prev], fprev[g.ix_prev]
    for b, f in ((bone, fat), (bi, fi)):
        require(not b[~g.dst].any() and not f[~g.dst].any(), "join composition changed")
        for sel in g.side.values():
            check_masks(b[sel], f[sel], v[sel])
    worst = 0.
    for frac, before, prior_fraction in ((bone, old_bone, bprev), (fat, old_fat, fprev)):
        for parent, target in ((g.ix0, v0 * before), (g.ix_prev, old_v * prior_fraction)):
            sums = np.bincount(parent, weights=v * frac, minlength=len(target))
            worst = max(worst, float(np.max(abs(sums - target))))
    require(worst <= 1e-10, "clipped tissue volume per parent")
    require(np.array_equal(x[:len(x0)], x0), "original nodes")
    data = dict(x=np.ascontiguousarray(x), ids=g.ids, zones=g.zones, bone=bone, fat=fat,
                bone_inherit=bi, fat_inherit=fi)
    audit = dict(subject=a.subject, level=g.level, shape=shape, nodes=len(x), ids=len(g.ids),
                 distal=int(g.dst.sum()), joint=int((g.zones == 4).sum()), other=int((g.zones == 0).sum()),
                 contacts=len(g.groups), contact_shift_mm=0, gap_mm=gap if gap is not None else "",
                 p1_error_mm=p1, min_volume_ml=float(v.min()), root_relative=rel0,
                 previous_relative=rel, tissue_error_ml=worst,
                 distal_ml=float(v[g.dst].sum()), bone_ml=float(v @ bone), fat_ml=float(v @ fat),
                 bone_inherit_ml=float(v @ bi), fat_inherit_ml=float(v @ fi),
                 max_fat_error_ml=max(abs(float(v[s] @ f[s] - .1 * v[s].sum()))
                                      for s in g.side.values() for f in (fat, fi)),
                 bone_changes=int(np.sum(abs(bone - bi) > 1e-12)),
                 fat_changes=int(np.sum(abs(fat - fi) > 1e-12)), status=STATUS)
    return data, audit


def mat_bytes(x):
    buf = io.BytesIO()
    savemat(buf, dict(nodes_mm=x))
    return b"MATLAB 5.0 MAT-file, ES III coordinates in mm".ljust(116) + buf.getvalue()[116:]


def publish(g, shape, data, audit):
    g.dest.mkdir(parents=True, exist_ok=True)
    path = g.dest / (shape + ".npz")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    queue.write(path, buf.getvalue())
    mat = path.with_suffix(".mat")
    queue.write(mat, mat_bytes(data["x"]))
    with np.load(path, allow_pickle=False) as saved:
        require(set(data) == set(saved.files) and all(np.array_equal(data[k], saved[k]) for k in data),
                "NPZ readback")
    require(np.array_equal(loadmat(mat)["nodes_mm"], data["x"]), "MAT readback")
    marker = dict(sha=sha(path), nodes_sha=sha(mat), mesh_sha=g.mesh_sha, subject=g.subject,
                  level=g.level, shape=shape, ok=True, series_ii=VERSION, root_manifest=MANIFEST)
    audit_folder = OUT / "checks" / g.key
    audit_folder.mkdir(parents=True, exist_ok=True)
    queue.write(audit_folder / (shape + ".json"), queue.encode(audit))
    queue.write(path.with_suffix(".json"), queue.encode(marker))
    print("READY", g.key, shape, marker["sha"], flush=True)
    return marker


def build(subject, level, shapes):
    a = load_root(subject)
    prev = a
    if level == 2:
        prev = Grid(a, a, 1)
    g = Grid(a, prev, level)
    maps = projection(a, g)
    for shape in shapes:
        data, audit = prepare_shape(a, prev, g, maps, shape)
        publish(g, shape, data, audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("grid", choices=[f"{s}_L{l}" for s, l in LEVELS])
    cli.add_argument("shapes", choices=FIXED, nargs="+")
    args = cli.parse_args()
    subject, level = args.grid.split("_L")
    with queue.lock(OUT):
        build(subject, int(level), args.shapes)
