"""Frozen inputs for the two nested levels. Read only the manifests and geometry."""
from basis import (ES, GEOMETRY, II, SUBJECTS, FIXED, VARIANTS, REGIONS, data, np, series,
                   require, loadmat, read, sha, pinned, root_job, verify_files, zero,
                   volumes, totals, validate, memory)

ROOT = ES / "refinement"
PLAN = ROOT / "private/runs" / II / "plan.json"
MESH = ROOT / "mesh/private"
LEVELS = tuple((s,l) for l in (1,2) for s in SUBJECTS)
NPZ = {"x", "ids", "zones", "bone", "fat", "bone_inherit", "fat_inherit"}


def plan_inputs():
    p = pinned(PLAN, II)
    require(p["device"] == "Scorpion" and p["frequency"] == 100000 and
            p["kind"] == "refinement_L1_L2", "series II plan")
    return p["inputs"]


def geometry_stamp(s, level, shape, grid_sha):
    require((s, level) in LEVELS and shape in FIXED, "geometry request")
    path = GEOMETRY / f"{s}_L{level}" / (shape + ".json")
    stamp = read(path)
    require(stamp["ok"] is True and stamp["subject"] == s and stamp["level"] == level
            and stamp["shape"] == shape and stamp["mesh_sha"] == grid_sha
            and stamp["series_ii"] == II and stamp["root_manifest"] == data.MANIFEST,
            "geometry identity")
    require(sha(path.with_suffix(".npz")) == stamp["sha"]
            and sha(path.with_suffix(".mat")) == stamp["nodes_sha"], "geometry checksum")
    return stamp


def geometry(s, level, shape, stamp):
    path = GEOMETRY / f"{s}_L{level}" / (shape + ".npz")
    result = data.unpack(path)
    require(set(result) == NPZ and sha(path) == stamp["sha"], "geometry contents")
    np.testing.assert_array_equal(result["x"], loadmat(path.with_suffix(".mat"))["nodes_mm"])
    return result


def reviewed(s, side, name):
    manifest = pinned(data.ROOT / "manifest.json", data.MANIFEST)
    key = data.Path(s) / side / (name + ".npz")
    require(sha(data.ROOT / key) == manifest["products"][str(key)], "L0 region source")
    return data.unpack(data.ROOT / key)


def indexed(all_ids, selected):
    pos = np.searchsorted(all_ids, selected)
    require(len(pos) and pos.max() < len(all_ids) and np.array_equal(all_ids[pos], selected),
            "missing material parent")
    return pos


def union(s, z):
    region = np.isin(z, (1,2,3))
    for side, _, _ in data.SIDES:
        for form in FIXED:
            changes = reviewed(s, side, form + "_change")
            data.unique(changes["changed"], len(z))
            region[changes["changed"]] = True
    return region


def read_parts(folder, mode, src, job, g):
    file = folder / ("parts_" + mode + ".mat")
    r = pinned(file.with_suffix(".json"), src["operator"])
    require(sha(file) == r["sha"] == src["files"]["parts"] and r["mesh"] == g["sha"]
            and r["previous_sha"] == g["previous_sha"] and r["variant"] == mode
            and r["units"] == "m" and r["zone"] == job["zones_sha"]
            and r["fraction_source"] == job["frac_sha"] and r["n_nodes"] == g["nodes"]
            and r["n_elements"] == g["elements"], "series II operators")
    a = loadmat(file)
    require({k for k in a if not k.startswith("__")} == {f"k{k}" for k in range(1,10)},
            "base matrix count")
    return [a[f"k{k}"].tocsc() for k in range(1,10)] + [zero(g["nodes"])]*2, r


def verify_union(e, x, x0, ids, z, actual):
    n = len(e)
    data.unique(ids, n)
    require(np.array_equal(ids, actual) and z.shape == ids.shape and z.dtype.kind in "iu"
            and np.isin(z, REGIONS).all(), "replacement set or regions")
    require(x.shape == x0.shape and x.dtype == np.float64 and np.isfinite(x).all(), "coordinates")
    moved = (x != x0).any(1)
    if moved.any():
        outside = np.ones(n, bool)
        outside[ids] = False
        for start in range(0,n,100000):
            ix = slice(start,start+100000)
            require(not (moved[e[ix]].any(1) & outside[ix]).any(), "unaccounted deformation")
    return moved


class Grid:
    def __init__(self, s, level, inputs):
        require((s,level) in LEVELS, "grid")
        self.subject, self.level = s, level
        self.key = f"{s}_L{level}"
        self.sources = {mode:inputs[self.key + "_" + mode] for mode in VARIANTS}
        ref = self.sources["fresh"]
        for src in self.sources.values():
            require(src["grid"] == ref["grid"] and src["files"]["mesh"] == ref["files"]["mesh"],
                    "two different grids")
        job = self.job = root_job(s)
        verify_files(job, ["mesh", "zones", "frac"])
        folder = MESH / self.key
        g = self.info = pinned(folder / "ready.json", ref["grid"])
        prev = inputs[s + "_L1_fresh"]["files"]["mesh"] if level == 2 else job["mesh_sha"]
        require(g["sha"] == ref["files"]["mesh"] == sha(folder / "mesh.mat")
                and g["subject"] == s and g["level"] == level and g["parent_sha"] == job["mesh_sha"]
                and g["previous_sha"] == prev and g["quality"]["all_positive"] and g["quality"]["passed"]
                and g["placement"] == job["placement"] and g["surface"]["passed"] and g["root_surface"]["passed"]
                and g["leads"] == [k for k in series.CODES if (s,k) != ("U1","T3")]
                and g["flags"] == ({} if s == "U1" else dict(R100="posterior_contour", R200="posterior_contour")),
                "series II mesh")
        grid = loadmat(folder / "mesh.mat", variable_names=[
            "nodes_mm", "elems", "parent", "immediate_parent", "changed", "frac"])
        self.x, self.e = grid["nodes_mm"], grid["elems"] - 1
        require(self.x.shape == (g["nodes"], 3) and self.e.shape == (g["elements"],4)
                and self.e.min() == 0 and self.e.max() < len(self.x), "one-based input")
        root = grid["parent"].ravel()-1
        ip = grid["immediate_parent"].ravel()-1
        z0 = loadmat(job["zones"], variable_names=["zone"])["zone"].ravel()
        z = z0[root]
        active = union(s, z0)[root]
        self.ids = np.flatnonzero(active)
        self.z = z[self.ids]
        self.dst = np.isin(self.z, (1,2,3))
        self.local = self.e[self.ids]
        self.immediate = ip[self.ids]
        self.root_ids = root[self.ids]
        self.base, self.exterior, self.records = {}, {}, {}
        self.root_x = loadmat(job["mesh"], variable_names=["nodes_mm"])["nodes_mm"]
        np.testing.assert_array_equal(self.x[:len(self.root_x)], self.root_x)
        f0 = loadmat(job["frac"], variable_names=["fractions"])["fractions"]
        v = volumes(self.x, self.e)
        outside = v.copy()
        outside[self.ids] = 0.
        self.outer_volume = outside.sum()
        self.v = v[self.ids]
        dz = [zero(len(self.x))]*11
        for mode, src in self.sources.items():
            base, record = read_parts(folder, mode, src, job, g)
            if mode == "fresh":
                f = f0[root]
                f[grid["changed"].ravel()-1] = grid["frac"]
            elif level == 1:
                np.testing.assert_array_equal(ip, root)
                f = f0[root]
            else:
                prior = MESH / (s+"_L1") / "mesh.mat"
                require(sha(prior) == prev, "new L1 mesh")
                a = loadmat(prior, variable_names=["parent","changed","frac"])
                p = a["parent"].ravel() - 1
                np.testing.assert_array_equal(p[ip], root)
                old = f0[p]
                old[a["changed"].ravel()-1] = a["frac"]
                f = old[ip]
                del old, a
            require((f[self.ids,0] == 1.).all(), "nonsoft replacement")
            initial = totals(v, z, f)
            np.testing.assert_allclose(initial[:9], record["inventory_ml"], atol=1e-7, rtol=0)
            validate(base, dz, self.x, initial)
            self.base[mode] = base
            self.records[mode] = record
            self.exterior[mode] = totals(outside, z, f)
            del f
        print(self.key, "checked II variants, union", len(self.ids), memory(), "MiB", flush=True)

    def verify_shape(self, shape, stamp):
        s, l = self.subject, self.level
        geom = geometry(s,l,shape,stamp)
        x, ids, z = (geom[k] for k in ("x", "ids", "zones"))
        moved = verify_union(self.e, x, self.x, ids, z, self.ids)
        np.testing.assert_array_equal(z, self.z)
        require(moved.any() == (shape != "reference"), "unexpected displacement")
        v = volumes(x, self.local)
        if l == 2:
            prev = geometry_stamp(s,1,shape,self.info["previous_sha"])
            parent = geometry(s,1,shape,prev)
            where = indexed(parent["ids"], self.immediate)
            for name in ("bone", "fat"):
                np.testing.assert_array_equal(geom[name+"_inherit"], parent[name][where])
            np.testing.assert_allclose(x[:len(parent["x"])], parent["x"], rtol=0, atol=1e-9)
        x0 = self.root_x.copy()
        seen = np.zeros(len(ids), bool)
        for side, _, _ in data.SIDES:
            ref = reviewed(s,side,"reference")
            change = reviewed(s,side,shape+"_change")
            x0[change["nodes"]] = change["xyz_mm"]
            which = np.isin(self.root_ids, ref["ids"])
            require(not seen[which].any(), "side overlap")
            seen[which] = True
            rows = indexed(ref["ids"], self.root_ids[which])
            for suffix in ("", "_inherit"):
                bone, fat = (geom[k+suffix] for k in ("bone","fat"))
                require(bone.shape == fat.shape == ids.shape and
                        not bone[~self.dst].any() and not fat[~self.dst].any(), "composition at join")
                data.check_masks(bone[which], fat[which], v[which])
                for name, amount in (("bone",bone), ("fat",fat)):
                    if l == 1 and suffix:
                        np.testing.assert_array_equal(amount[which], change[name][rows])
                    sums = np.bincount(rows, weights=v[which]*amount[which], minlength=len(ref["ids"]))
                    np.testing.assert_allclose(sums, change["volume_ml"]*change[name], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(seen, self.dst)
        np.testing.assert_array_equal(x0, x[:len(x0)])
        require(sha(GEOMETRY/self.key/(shape+".npz")) == stamp["sha"], "changed geometry")
        return geom, v
