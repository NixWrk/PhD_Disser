"""ЭС2.3д / III. Frozen L0 geometry. No solver entry point."""
import csv
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
ES = HERE.parent
PRIVATE = HERE / "private"
ROOT = ES / "arms/private/finalTop"
sys.path[:0] = [str(ES / folder) for folder in ("series", "arms")]
import queue_ctl as queue
from queue_ctl import require, read, encode, digest
import experiment as series
from scenarios import variant, cdf, MATERIALS, SHAPES, BONE_MM
from sources import STATUS, SIDES

MANIFEST = "c79797b52a429d5c88e268785f59d3a5694d3dc3b0da6c9e014373ee54326dc7"
TABLES = {
    "series/design.csv": "4f56e4125baee339a6432bc8b5f78428d4136761e4c84cbd6961b80d7af0f36e",
    "paired/arm_scenarios.csv": "e2c348efa7ba597a5cf69877abd581b03b2a426a7ef987fb7303468f0fd39047",
    "sessions/pairs.csv": "351632b8f5e30e2bd7c10b60a61e9639ca0e1776ead65df8407ee9fb4d0dc044",
}
FIXED = tuple(s for s in SHAPES if s != "shift")
MODES = ("base", "heart_down")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalized(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def near(x, y, label, tol=1e-8):
    a, b = np.asarray(x), np.asarray(y)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, atol=tol, rtol=0), label)


def load_archive():
    info = series.pinned(ROOT / "manifest.json", MANIFEST)
    require(info["status"] == STATUS and info["electric_solutions"] == 0, "source scope")
    for path, sha in TABLES.items():
        require(digest(normalized(ES / path)) == sha, "registry changed: " + path)
    for path, sha in info["scripts"].items():
        require(series.sha(ES / path) == sha, "geometry code")
    require(len(info["products"]) == 51, "incomplete release")
    for path, sha in info["products"].items():
        require(series.sha(ROOT / path) == sha, "damaged finalTop: " + path)
    keys = dict(forms="", materials="material", contacts="role", junctions="",
                regions="zone", continuity="region")
    tables = {}
    for file in (ROOT / "tables").glob("*.csv"):
        src = ES / "arms/tables" / file.name
        require(normalized(src) == normalized(file), "table mismatch: " + file.name)
        if file.stem not in keys:
            continue
        index = tables[file.stem] = {}
        for r in table(src):
            key = (r["code"], r["side"], r["shape"], r.get(keys[file.stem], ""))
            require(key not in index and r["status"] == STATUS, "duplicate or unverified")
            index[key] = r
    require(set(tables) == set(keys), "missing tables")
    return info, tables


def volume(x, e):
    p = x[e]
    v = np.linalg.det(p[:, 1:] - p[:, :1]) / 6000.
    require(np.isfinite(v).all() and (v > 0).all(), "nonpositive tetrahedron")
    return v


def unique(ids, size):
    require(ids.ndim == 1 and ids.dtype.kind in "iu" and (ids >= 0).all()
            and (ids < size).all() and (ids[1:] > ids[:-1]).all(), "indices or order")


def disjoint(left, right):
    require(not np.intersect1d(left, right).size, "overlap across sides or regions")


def check_masks(core, fat, vol):
    require(core.shape == fat.shape == vol.shape and np.isfinite(core).all()
            and np.isfinite(fat).all() and (core >= 0).all() and (fat >= 0).all()
            and (core + fat <= 1).all() and not np.any((core > 0) & (fat > 0)),
            "invalid distal masks")
    near(vol @ fat, .1 * vol.sum(), "layer and mixture volumes", 1e-7)


def locked(nodes, support, points, projected):
    disjoint(nodes, support)
    require(np.array_equal(points, projected), "contact moved")


def clear_of_disks(before, after, faces, disks):
    """Conservative lower bound for all swept triangles, including their interiors."""
    if not len(faces):
        return None
    a, b = before[faces], after[faces]
    lo, hi = np.minimum(a.min(1), b.min(1)), np.maximum(a.max(1), b.max(1))
    gap = min(float(np.linalg.norm(np.clip(p, lo, hi) - p, axis=1).min()) - r
              for p, r in disks)
    require(np.isfinite(gap) and gap > 0, "moving surface near non-arm disk")
    return gap


def unpack(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def ordered(faces):
    return faces[np.lexsort(faces.T)]


class Anatomy:
    """Load one participant. Keep only the reviewed reference mesh and patches."""

    def __init__(self, subject, info, tables):
        require(subject in ("U1", "U2"), "subject")
        self.subject, self.tables = subject, tables
        files = info["inputs"][subject]["files"]
        require(files["paired"]["sha256"] == series.ZONES, "paired inventory")
        # Uses the series I code, with an independent destination for contact integrals.
        self.files, self.pads = series.prepare(subject, PRIVATE / "support")
        for a, b in (("mesh", "mesh.mat"), ("zones", "zones")):
            require(self.files[a]["sha"] == files[b]["sha256"], "wrong subject or mesh")
        src = files["fractions_q4096.mat"]
        job = series.pinned(series.WORK / (subject + "_L0/pads.json"), series.FROZEN[subject])["job"]
        require(src["sha256"] == job["frac_sha"] == series.sha(src["path"]), "original fractions")
        self.files["frac"] = dict(path=src["path"], sha=src["sha256"])
        x = loadmat(self.files["mesh"]["path"], variable_names=["nodes_mm", "elems", "boundary"])
        self.x, self.e = x["nodes_mm"], x["elems"] - 1
        self.boundary = x["boundary"] - 1
        source = series.pinned(series.DATA / "manifest_CT.json", series.ARCHIVE)
        name = subject + "_contacts.json"
        leads = series.pinned(series.DATA / name, source["products"][name])["leads"]
        self.disks = [(np.array(item["model"]), item["radius_mm"]) for code in series.CODES
                      if code != "A" and not (subject == "U1" and code == "T3")
                      for item in leads[code]]
        self.f = loadmat(src["path"], variable_names=["fractions"])["fractions"]
        require(self.f.shape == (len(self.e), 5) and (self.f >= 0).all()
                and (self.f.sum(1) == 1).all(), "reference tissue partition")
        fields = ["arm_points", "zone", "face1", "face2", "face3", "face4"]
        old = loadmat(self.files["zones"]["path"], variable_names=fields)
        self.z = old["zone"].ravel()
        pd = loadmat(self.files["pads"]["path"])
        extra = loadmat(self.files["support"]["path"])
        require(pd["zc"].item() == .01 and len(self.pads) == (16 if subject == "U1" else 20),
                "electrodes")
        self.support = np.unique(np.concatenate([
            (pd["face" + key[-1]] if key.startswith("A_") else extra["nodes" + key]).ravel() - 1
            for key, _, _ in self.pads]))
        self.ref = {}
        for side, sign, poles in SIDES:
            r = self.ref[side] = unpack(ROOT / subject / side / "reference.npz")
            ids, j = r["ids"], r["joint"]
            for ix in (ids, j):
                unique(ix, len(self.e))
            disjoint(ids, j)
            require((self.f[ids, 0] == 1).all() and np.array_equal(self.z[ids], r["zones"])
                    and (self.z[j] == 4).all(), "reference masks")
            require((sign * self.x[self.e[ids], 0] > r["bound_mm"]).all()
                    and (sign * self.x[self.e[j, 0], 0] > 0).all(), "side")
            require(np.array_equal(r["vertices"], np.unique(self.e[ids])), "material vertices")
            near(r["r_mm"], np.linalg.norm(self.x[r["vertices"], 1:] - r["centre_yz_mm"], axis=1),
                 "radial coordinate")
            for k, pole in enumerate(poles):
                name = "face" + str(pole + 1)
                faces = r[("faces_i", "faces_v")[k]]
                require(np.array_equal(faces, old[name] - 1) and
                        np.array_equal(ordered(faces), ordered(pd[name] - 1)), "arm faces")
                near(r["projected"][k], old["arm_points"][pole], "polarity")
        for key, mask in (("ids", (self.z >= 1) & (self.z <= 3)), ("joint", self.z == 4)):
            l, r = (self.ref[s][key] for s in ("L", "R"))
            disjoint(l, r)
            require(np.array_equal(np.union1d(l, r), np.flatnonzero(mask)), "incomplete paired region")

    def combine(self, shape):
        require(shape in FIXED, "shift requires separate review")
        x = self.x.copy()
        changes = {}
        moved = np.zeros(len(x), dtype=np.int8)
        for side, sign, _ in SIDES:
            r = self.ref[side]
            c = changes[side] = unpack(ROOT / self.subject / side / (shape + "_change.npz"))
            ids, nodes = c["changed"], c["nodes"]
            unique(nodes, len(x))
            unique(ids, len(self.e))
            locked(nodes, self.support, c["points_mm"], r["projected"])
            require(not moved[nodes].any() and np.all(np.any(c["xyz_mm"] != x[nodes], axis=1)),
                    "repeated or unmoved node")
            moved[nodes] = sign
            x[nodes] = c["xyz_mm"]
        disjoint(changes["R"]["changed"], changes["L"]["changed"])
        # Include every incident tetrahedron, even outside the distal masks at the junction.
        affected = moved[self.e]
        for side, sign, _ in SIDES:
            ids = changes[side]["changed"]
            require(np.array_equal(np.flatnonzero((affected == sign).any(1)), ids)
                    and (self.f[ids, 0] == 1).all(), "incident or protected elements")
            if shape != "junction":
                require(np.isin(ids, self.ref[side]["ids"]).all(), "outside extension")
            else:
                require((self.z[ids] == 4).any(), "missing transition")
        return x, changes

    def audit_side(self, shape, x, changes, side, poles):
        r, c = self.ref[side], changes[side]
        ids, joint, affected = r["ids"], r["joint"], c["changed"]

        def row(group, item=""):
            return self.tables[group][self.subject, side, shape, item]

        def check(record, columns, values):
            near(values, [float(record[k]) for k in columns.split()], columns)

        vol = volume(x, self.e[ids])
        near(vol, c["volume_ml"], "distal volume", 1e-10)
        before, after = (volume(y, self.e[affected]) for y in (self.x, x))
        min_ratio = (after / before).min(initial=1.)
        delta = (after - before).sum()
        joined = volume(x, self.e[joint])
        dj = joined.sum() - volume(self.x, self.e[joint]).sum()
        join_parts = joined @ self.f[joint]
        check(row("junctions"), "total_ml soft_ml lung_ml bone_ml heart_ml fat_ml",
              [joined.sum(), *join_parts])
        form = row("forms")
        check(form, "distal_cells distal_ml delta_all_ml delta_join_ml affected_cells "
              "moved_nodes min_ratio level_mm join_cells_moved",
              [len(ids), vol.sum(), delta, dj, len(affected), len(c["nodes"]), min_ratio,
               c["threshold_mm"].item(), np.count_nonzero(self.z[affected] == 4)])
        for k, pole in enumerate(poles):
            role = series.ROLES[pole].replace("−", "-")
            faces = r[("faces_i", "faces_v")[k]]
            a, b, d = x[faces].transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b - a, d - a), axis=1).sum() / 2
            check(row("contacts", role), "shift_mm delta_area_mm2 zc_ohm_m2 actual_mm2 faces",
                  [0, 0, .01, area, len(faces)])
        core, fat = c["bone"], c["fat"]
        check_masks(core, fat, vol)
        radial = np.sort(r["r_mm"][np.searchsorted(r["vertices"], self.e[ids])], axis=1)
        near(core, cdf(radial, BONE_MM), "bone mask", 1e-12)
        near(fat, 1 - cdf(radial, c["threshold_mm"].item()), "fat mask", 1e-12)
        proximity = {}
        for k, part in enumerate(("I", "V", "rest"), 1):
            mask = r["zones"] == k
            w = vol[mask]
            check(row("regions", part), "cells volume_ml both_bone_ml both_fat_ml mixed_fat_ml",
                  [len(w), w.sum(), w @ core[mask], w @ fat[mask], .1 * w.sum()])
            proximity[part] = (w @ fat[mask], .1 * w.sum())
        for name in ("bone", "fat"):
            require(row("continuity", name)["components"] == "1", "disconnected distal tissue")
        totals = {}
        for material in MATERIALS:
            parts = vol @ variant(material, core, fat)
            check(row("materials", material), "soft_ml bone_ml fat_ml total_ml overlap gaps",
                  [*parts, vol.sum(), 0, 0])
            totals[material] = parts
        return dict(cells=len(ids), moved=len(c["nodes"]), affected=len(affected),
                    joint_changed=int(form["join_cells_moved"]), ratio=float(min_ratio),
                    distal_ml=vol.sum(), delta_all_ml=delta, delta_join_ml=dj,
                    equal_fat_error_ml=abs(vol @ fat - .1 * vol.sum()), parts=totals,
                    proximity=proximity)

    def audit(self, shape):
        x, changes = self.combine(shape)
        moved = np.any(self.x != x, axis=1)
        skin = self.boundary[moved[self.boundary].any(1)]
        gap = clear_of_disks(self.x, x, skin, self.disks)
        sides = [self.audit_side(shape, x, changes, s, poles) for s, _, poles in SIDES]
        result = []
        for material in MATERIALS:
            total = sum(v["parts"][material] for v in sides)
            values = {k: sum(v[k] for v in sides) for k in
                      ("cells", "moved", "affected", "joint_changed", "distal_ml",
                       "delta_all_ml", "delta_join_ml")}
            near(total.sum(), values["distal_ml"], "L/R partition")
            for k in ("I", "V", "rest"):
                values["fat_" + k + "_ml"] = sum(
                    v["proximity"][k][int(material == "mixed10")] for v in sides
                ) if material in ("layer10", "both", "mixed10") else 0.
            near(sum(values["fat_" + k + "_ml"] for k in ("I", "V", "rest")),
                 total[2], "regional fat")
            result.append(dict(subject=self.subject, shape=shape, material=material, **values,
                               soft_ml=total[0], bone_ml=total[1], fat_ml=total[2],
                               min_ratio=min(v["ratio"] for v in sides),
                               max_fat_error_ml=max(v["equal_fat_error_ml"] for v in sides),
                               pads=len(self.pads), shift_mm=0, moved_faces=len(skin),
                               disk_clearance_mm=gap if gap is not None else "", status=STATUS))
        return result
