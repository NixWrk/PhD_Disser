"""Reference L0 geometry, independent checks of polygon area, centres, sides and support."""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from sheets import HERE, LABELS, OUT, PRIVATE, SAVED, STATUS, read, require, sha, write_json
from landmarks import ROOT
from arm_materials import contact_faces
from pads import AREA, disk

ROLE = ["I+", "V+", "V-", "I-"]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check_sessions():
    # The sessions data set owns the record-level decisions.
    path = HERE.parent / "sessions/pairs.csv"
    pairs = rows(path)
    expected = {}
    for j in range(2, 8):
        expected["2026-10-05", "U2", "unspecified", f"{10+j:03d}"] = ("arms", f"teps{j}")
    for who in ("U1", "U2"):
        for size in (60, 100, 140, 200):
            for pose in ("seated", "lying"):
                expected["2026-11-19", who, pose, f"back_arm_{size}"] = (f"right{size}", "arms")
                if pose == "seated" or (who, size) == ("U2", 100):
                    expected["2026-11-19", who, pose, f"bilateral_{size}"] = (f"right{size}", f"left{size}")
    require(len(pairs) == len(expected) == 31, "record count")
    for p in pairs:
        key = tuple(p[k] for k in ("date", "participant", "posture", "record"))
        require((p["bei1"], p["bei2"]) == expected.pop(key, None), "record association")
        if p["bei1"] == "right60":
            qc = (("missing_window", "missing_window") if key[1:] == ("U2", "seated", "bilateral_60")
                  else ("interference", "insufficient"))
            require((p["base"], p["pulse"]) == qc and p["whole_cycles"] == "0", "60 mm QC")
    require(not expected, "missing record")
    return sha(path)


def area_centre(polygons):
    # Direct triangle fan integration in physical space. No electrical weights.
    triangles = np.vstack([np.asarray([(q[0], a, b) for a, b in zip(q[1:], q[2:])])
                           for q in polygons])
    v = triangles[:, 1:] - triangles[:, :1]
    area = np.linalg.norm(np.cross(v[:, 0], v[:, 1]), axis=1) / 2
    return float(area.sum()), np.average(triangles.mean(axis=1), weights=area, axis=0)


def tt_geometry(r, mesh, info, saved):
    folder = SAVED / r["subject"] / "materials"
    prior = read(folder / "preparation.local.json")["completed_geometry_settings"]
    placement = (ROOT / prior["body"]["source_stl"]).parent / "contact_placement.local.json"
    require(sha(placement) == info["job"]["placement_file_sha"], "arm join source")
    joins = sorted(read(placement)["joins"], key=lambda j:j["x_mm"])
    qc = read(folder.parent / "cem/cem_contacts_qc.local.json")
    trial, = [v for v in qc["scenarios"] if v["id"] == "L60_TT1x1_ttrkg"]
    active = [next(q for q in trial["contacts"] if q["id"] == k) for k in r["audit"]["arm_ids"]]
    supports = contact_faces(folder, mesh, r["audit"])
    raw = np.array([q["raw_lps_mm"] for q in active])
    for h, sl in enumerate((slice(0, 2), slice(2, 4))):
        y, z = joins[h]["centre_yz_mm"]
        top = [y, z + joins[h]["radius_mm"]]
        np.testing.assert_allclose(raw[sl, 1:], [top, top], atol=1e-8, rtol=0)
        np.testing.assert_allclose(np.diff(raw[sl, 0]), 100., atol=1e-8, rtol=0)
    require(np.all(raw[:2, 0] < r["lo"][0]) and np.all(raw[2:, 0] > r["hi"][0]),
            "TT anatomical sides or CT extent")
    for i, q in enumerate(active):
        faces = mesh["boundary"][np.array(q["boundary_face_ids"])-1]
        np.testing.assert_array_equal(saved[f"face{i+1}"], faces)
    r["points"]["A"] = raw
    r["joins"] = joins
    return active, supports


def cut_contacts(raw, skin, model, lo, hi):
    margin = np.minimum(raw-lo, hi-raw).min(axis=1)
    # Flag a near-edge point whose projections lie on a boundary plane.
    ds = np.minimum(abs(skin-lo), abs(skin-hi))
    dm = np.minimum(abs(model-lo), abs(model-hi))
    return margin, (margin <= 5.) & ((ds < .05) & (dm < .05)).any(axis=1)


def audit(r):
    who, current = r["who"], r["audit"]
    folder = PRIVATE / "paired" / (who + "_L0")
    info = read(folder / "pads.json")
    meshfile, padsfile = Path(info["path"]), folder / "pads.mat"
    require(info["subject"] == who and info["level"] == 0 and
            info["placement"] == current["placement_sha256"] and
            sha(meshfile) == info["mesh_sha"] == current["mesh.mat"] and
            sha(padsfile) == info["pads_sha"], "wrong reference mesh")
    saved = loadmat(padsfile)
    mesh = loadmat(meshfile, variable_names=["nodes_mm", "boundary"])
    active, arms = tt_geometry(r, mesh, info, saved)
    outlines = read(folder / "outlines.local.json")
    previous = rows(HERE.parent / "paired/contacts.csv")
    require(r["summary"] == [{k:int(v) if k in ("tepc", "n_centres", "n_edge_5mm") else v
                              for k, v in row.items()} for row in rows(HERE.parent / "geometry/distances.csv")
                              if row["participant"] == who], "TEPS surface distances")
    x, b = mesh["nodes_mm"], mesh["boundary"] - 1
    bary = x[b].mean(axis=1)
    tree = cKDTree(bary)
    rmax = np.max(np.linalg.norm(x[b]-bary[:, None, :], axis=2))
    leads, supports = {}, {}
    points = r["points"]
    all_raw = np.vstack(list(points.values()))
    _, skin_all = r["native"]["body"].find_closest_cell(all_raw, return_closest_point=True)
    _, model_all = r["boundary"].find_closest_cell(all_raw, return_closest_point=True)
    np.testing.assert_allclose(model_all[:24], r["model"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(skin_all[:24], r["skin"], rtol=0, atol=1e-8)
    body = r["mask"]("body")
    for j, (code, raw) in enumerate(points.items()):
        s = slice(4*j, 4*j+4)
        skin, model = skin_all[s], model_all[s]
        if code == "A":
            np.testing.assert_allclose(model, r["arm"], rtol=0, atol=1.e-5)
        margin, cut = cut_contacts(raw, skin, model, r["lo"], r["hi"])
        blocked = who == "U1" and code == "T3"
        require(np.flatnonzero(cut).tolist() == ([0, 3] if blocked else []), "unexpected CT cut")
        details = []
        supports[code] = set()
        for k, role in enumerate(ROLE):
            a, p = raw[k], model[k]
            item = dict(role=LABELS[k], raw=a.tolist(), skin=skin[k].tolist(), model=p.tolist(),
                        ds=float(np.linalg.norm(a-skin[k])), dm=float(np.linalg.norm(a-p)),
                        margin=float(margin[k]), cut=bool(cut[k]))
            details.append(item)
            if code[0] in "LR":
                i, _, z = np.rint((a-r["origin"])/r["step"]).astype(int)
                last = np.flatnonzero(body[i, :, z])[-1]
                require(last < body.shape[1]-1, "truncated posterior surface")
                item["posterior_dy_mm"] = float(a[1]-r["origin"][1]-(last+.5)*r["step"][1])
            if blocked:
                item["status"] = "cut" if cut[k] else "scheme_excluded"
                continue
            if code == "A":
                q = active[k]
                nodes = arms[k]
                polys = x[saved[f"face{k+1}"]-1]
                area_ref, centre_ref = q["actual_area_mm2"], q["centroid_lps_mm"]
                np.testing.assert_allclose(q["fem_projected_lps_mm"], p, rtol=0, atol=1e-5)
            else:
                def geometry(radius):
                    return disk(x, b, tree, rmax, p, radius=radius)
                radius = brentq(lambda rad:geometry(rad)[1].sum()-AREA, 1.8, 3.2, xtol=1e-6)
                nodes, area_matrix, centre_ref, polys = geometry(radius)
                area_ref = area_matrix.sum()
                item["radius_mm"] = float(radius)
                if code.startswith("T"):
                    key = f"{code[1:]}_{k+1}"
                    np.testing.assert_array_equal(nodes, saved[f"nodes{key}"].ravel()-1)
                    require(len(polys) == len(outlines[key]), "reference polygon count")
                    for poly, ref in zip(polys, outlines[key]):
                        np.testing.assert_allclose(poly, ref, rtol=0, atol=1e-8)
                    row, = [v for v in previous if v["subject"] == who and v["level"] == "0"
                            and v["tepc"] == code[1:] and v["role"] == role]
                    np.testing.assert_allclose([area_ref, np.linalg.norm(a-centre_ref)],
                        [float(row[t]) for t in ("area_mm2", "raw_to_patch_mm")], rtol=0, atol=1e-8)
            area, centre = area_centre(polys)
            np.testing.assert_allclose(centre, centre_ref, rtol=0, atol=1e-8)
            np.testing.assert_allclose(area, area_ref, rtol=0, atol=1e-8)
            offset, transfer = float(np.linalg.norm(p-centre)), float(np.linalg.norm(a-centre))
            require(supports[code].isdisjoint(nodes), "within-array support overlap")
            supports[code].update(nodes)
            valid = abs(area/AREA-1) < .1 and offset < .75
            item.update(area=area, centre=centre.tolist(), offset=offset, transfer=transfer,
                        status="geometry_ok" if valid else "patch_qc_failed",
                        polygons=[q.tolist() for q in polys], nodes=len(nodes))
        leads[code] = details
    # Compare only distinct coexisting lead types. No two sizes of one array coexist.
    checks = []
    for a, bcode in combinations(supports, 2):
        if not supports[a] or not supports[bcode] or a[0] == bcode[0]:
            continue
        if {a[0], bcode[0]} == {"L", "R"} and a[1:] != bcode[1:]:
            continue
        checks.append([a, bcode, len(supports[a] & supports[bcode])])
    require(all(n == 0 for _, _, n in checks), "shared support between arrays")
    meta = dict(participant=who, status=STATUS, units="LPS mm, mm2", leads=leads,
                contacts_source=current, posterior=r["posterior_hashes"], joins=r["joins"],
                sessions_sha256=check_sessions(), pads_sha256=sha(padsfile),
                reference_outlines_sha256=sha(folder / "outlines.local.json"),
                joint_support_checks=checks, shown_sha256=sha(OUT / (who + "_shown.json")))
    write_json(OUT / f"{who}_contacts.json", meta)
    return meta


def summary(meta):
    for code, points in meta["leads"].items():
        ok = [q for q in points if q["status"] == "geometry_ok"]
        actual = [q for q in points if "area" in q]
        def stat(key, op=max, group=points):
            values = [q[key] for q in group if key in q]
            return f"{op(values):.6f}" if values else ""
        yield dict(participant=meta["participant"], lead=code, centres=len(points),
                   cut=sum(q["cut"] for q in points), patches=len(actual), passed=len(ok),
                   max_to_ct_mm=stat("ds"), max_to_L0_mm=stat("dm"), min_ct_margin_mm=stat("margin", min),
                   min_area_mm2=stat("area", min), max_area_mm2=stat("area"),
                   max_offset_mm=stat("offset"), max_transfer_mm=stat("transfer"),
                   max_posterior_abs_dy_mm=stat("posterior_dy_mm", lambda v:max(map(abs, v))),
                   status=STATUS)
