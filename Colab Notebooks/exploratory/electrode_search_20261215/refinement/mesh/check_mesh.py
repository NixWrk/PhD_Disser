"""Recheck refinement for each pole from the saved connectivity, without running a solver."""
import sys
import grids as g
from grids import np, require, read, sha, loadmat, folder
from summary import table
from scipy.spatial import cKDTree


def coverage(x, e, guides, info, immediate):
    # Independent candidate filter. A bounding ball about the box centre contains the box.
    low = np.empty((len(e), 3))
    high = np.empty_like(low)
    for start in range(0, len(e), 50000):
        ix = slice(start, start+50000)
        p = x[e[ix]]
        low[ix], high[ix] = p.min(axis=1), p.max(axis=1)
    mid = (high+low)*.5
    max_radius = np.linalg.norm(high-mid, axis=1).max()
    tree = cKDTree(mid)
    children = np.bincount(immediate, minlength=len(e))
    rows, selected = [], set()
    for code, centres in guides.items():
        radius = info["r_arms_mm" if code == "A" else "r_chest_mm"]
        counts = set()
        for role, xyz in zip(g.series.ROLES, centres, strict=True):
            ids = np.asarray(tree.query_ball_point(xyz, max_radius + radius + 1e-9), dtype=int)
            closest = np.clip(xyz, low[ids], high[ids])
            hit = ids[np.linalg.norm(xyz-closest, axis=1) <= radius]
            require(len(hit) > 0 and np.all(children[hit] == 8), "missing red refinement")
            counts.update(hit)
            rows.append(dict(subject=info["subject"], level=info["level"], lead=code, role=role,
                             radius_mm=radius, parents=len(hit), children=int(children[hit].sum()),
                             flag=info["flags"].get(code, "")))
        require(len(counts) == info["selected"][code], "selection " + code)
        selected.update(counts)
    require(len(selected) == info["selected_union"], "selection union")
    return rows


def contain(x0, e0, x, e, ids):
    np.testing.assert_array_equal(x0, x[:len(x0)])
    require(0 <= ids.min() and ids.max() < len(e0), "immediate IDs")
    split = np.flatnonzero(np.any(e != e0[ids], axis=1))
    for start in range(0, len(split), 50000):
        ix = split[start:start+50000]
        t = x0[e0[ids[ix]]]
        a = (x[e[ix]]-t[:, :1]) @ np.linalg.inv(t[:, 1:]-t[:, :1])
        require(a.min() > -1e-7 and a.sum(-1).max() < 1.0000001, "containment")
    return len(split)


def check_one(s, level):
    require(not g.room(g.OUT), "memory or disk")
    d = folder(s, level)
    info = read(d / "ready.json")
    g.verify(s, level, info)
    job, prep, guides, contacts = g.sources(s)
    root = loadmat(job["mesh"])
    if level == 2:
        previous = folder(s, 1) / "mesh.mat"
        require(sha(previous) == info["previous_sha"], "L1 digest")
        old = loadmat(previous)
    else:
        old = root
    x0, e0 = old["nodes_mm"], old["elems"] - 1
    mesh = loadmat(d / "mesh.mat")
    x, e, b = mesh["nodes_mm"], mesh["elems"] - 1, mesh["boundary"] - 1
    ids, faces = mesh["immediate_parent"].ravel()-1, mesh["immediate_face"].ravel()-1
    ori, face0 = mesh["parent"].ravel()-1, mesh["face_id"].ravel()-1
    require(len(x) == info["nodes"] and len(e) == info["elements"], "number of elements")
    np.testing.assert_array_equal(ori, ids if level == 1 else old["parent"].ravel()[ids]-1)
    np.testing.assert_array_equal(face0, faces if level == 1 else old["face_id"].ravel()[faces]-1)
    ch = np.flatnonzero(np.any(e != root["elems"][ori]-1, axis=1))
    np.testing.assert_array_equal(ch, mesh["changed"].ravel()-1)
    for key, q in [("frac",4096), ("low",1024)]:
        f = mesh[key]
        require(f.shape == (len(ch),5) and np.all((f*q) == np.rint(f*q)) and
                np.all(f >= 0) and np.all(f.sum(1) == 1), "saved fractions")
    v = g.volumes(x,e)
    g.check_volumes(x0, e0, v, ids)
    g.check_volumes(root["nodes_mm"], root["elems"]-1, v, ori)
    g.boundary_identity(x0, old["boundary"]-1, x, b, faces)
    g.boundary_identity(root["nodes_mm"], root["boundary"]-1, x, b, face0)
    split = contain(x0, e0, x, e, ids)
    checked = coverage(x0, e0, guides, info, ids)
    print(s, level, len(checked), "poles,", split, "children checked", flush=True)
    return checked


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--emit"]), "use --emit only for new table")
    rows = [r for s, l in g.LEVELS for r in check_one(s,l)]
    require(len(rows) == 72, "pole coverage")
    table("coverage.csv", rows, check=len(sys.argv) == 1)
