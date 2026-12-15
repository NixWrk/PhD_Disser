"""Verified read-only inputs from geometry and paired. No assembly or solver."""
import sys
from pathlib import Path
from types import SimpleNamespace as Record

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "geometry"))
from landmarks import (CFG, PRIVATE, ROOT, SAVED, REFERENCE, ROLES, check_reference,
                       nib, pv, read, require, sha)
from arm_materials import contact_faces
from prepare_view import source_arrays

STATUS = "exploratory_hypothesis_not_validated"
OUTPUT = HERE / "private"
SIDES = (("R", -1, (0, 1)), ("L", 1, (3, 2)))


def stage():
    journal = HERE.parents[2] / "ЖУРНАЛ_РЕШЕНИЙ.md"
    require(any(line.startswith("## ") and "СКТ2 и ЭС2 · Перед" in line
                for line in journal.read_text(encoding="utf-8-sig").splitlines()),
            "missing dated protocol")
    require("/private/" in (HERE / ".gitignore").read_text().splitlines(), "private output")


def load(code):
    stage()
    inventory = {}

    def track(key, path, digest=None):
        h = sha(path)
        require(digest is None or h == digest, f"source changed: {key}")
        inventory[key] = dict(path=str(path), sha256=h, bytes=path.stat().st_size)
        return path

    zones = read(track("paired", PRIVATE / "paired/zones.local.json"))
    job, = [j for j in zones["jobs"] if j["subject"] == code]
    alias, = [s for s in REFERENCE if read(PRIVATE/(s+".local.json"))["mesh.mat"] == job["mesh_sha"]]
    audit = read(track("reference", PRIVATE/(alias+".local.json")))
    points = np.array(audit["arm_lps_mm"])
    require(audit["roles"] == ROLES and
            check_reference(alias, audit["source_lps_mm"], points, ROLES) == audit["placement_sha256"],
            "pole order")
    folder = SAVED / alias / "materials"
    prior = read(track("preparation", folder/"preparation.local.json", audit["preparation"]))
    cfg, settings = prior["configuration"], prior["completed_geometry_settings"]
    require(prior["subject_alias"] == alias and cfg["coordinates"]["geometry_frame"] == "LPS"
            and cfg["coordinates"]["units"] == "mm" and cfg["materials"]["order"] ==
            ["soft_background", "lung", "bone", "heart", "fat"], "frame or tags")

    def source(name):
        p, = [Path(p) for p in prior["sources"] if Path(p).name == name]
        return track(name, p, prior["sources"][str(p)])

    def product(name):
        return track(name, folder/name, prior["products"][name])

    entry, = [e for e in read(track("configuration", CFG))["subjects"] if e["subject_alias"] == alias]
    passport = read(track("passport", ROOT/entry["source_passport"], entry["source_passport_sha256"]))
    ct_path = Path(cfg["inputs"]["ct"])
    require(passport["ct_sha256"] == audit["ct"] == prior["sources"][str(ct_path)]
            and audit["mask_passport"] == entry["source_passport_sha256"], "CT identity")
    im = nib.load(track("ct", ct_path, audit["ct"]))
    affine = np.diag([-1, -1, 1, 1]) @ im.affine
    np.testing.assert_array_equal(affine, audit["affine_lps"])
    ct, mask, spacing, origin = source_arrays(dict(ct=im, affine=affine, subject=alias))
    orient = nib.orientations.io_orientation(affine)

    def extra(name):
        img = nib.load(source(name+".nii.gz"))
        np.testing.assert_allclose(img.affine, im.affine, rtol=0, atol=1e-5)
        require(img.shape == im.shape, "mask shape")
        return nib.orientations.apply_orientation(np.asanyarray(img.dataobj), orient) > 0

    for k, item in passport["products"].items():
        path, = [Path(p) for p, h in passport["sources"].items() if h == item["mask_sha256"]]
        track("original_"+k, path, item["mask_sha256"])
        if k != "body":
            require(item["mask_sha256"] in prior["sources"].values(), "segmentation ID")
    # Keep both the unmodified anatomical masks and the computational domain.
    body, bone, fat = mask("body"), mask("bone"), mask("fat")
    domain = extra("computational_body_mask")
    subcut = extra("subcutaneous_fat")
    humeri = [extra("humerus_"+s) for s in ("right", "left")]
    inner = np.zeros_like(ct, dtype=np.uint8)
    for k in ("lung", "heart", "bone", "fat"):
        restrict = extra(k+"_within_domain")
        require(not np.any(restrict & ~domain), "tissue outside computational domain")
        raw = {"bone": bone, "fat": fat}.get(k)
        if raw is None:
            raw = mask(k)
        require(np.array_equal(raw & domain, restrict), "changed inner mask")
        inner += restrict
    qc0 = read(source("body_STL_QC.local.json"))
    surface = settings["body"]
    native = track("pre_union", ROOT/surface["source_stl"], surface["source_stl_sha256"])
    initial = extra("body")
    require(not np.any(initial & ~domain) and np.count_nonzero(domain & ~initial) ==
            qc0["added_TS_tissue_voxels"] - qc0["isolated_TS_component_voxels"], "domain union")
    require(qc0["STL_sha256"] == surface["source_stl_sha256"] and
            qc0["body_mask_sha256"] == inventory["body.nii.gz"]["sha256"],
            "domain provenance")
    original = track("original", ROOT/entry["directory"]/"body.stl", audit["body"])
    limits = [pv.read(p).bounds[:2] for p in (native, original)]
    plc = read(track("placement", native.parent/"contact_placement.local.json", job["placement_file_sha"]))
    joins = read(track("join_check", native.parent/"geometry/surface/surface_qc.local.json"))
    mesh = loadmat(product("mesh.mat"), variable_names=["nodes_mm", "elems", "boundary"])
    require(prior["products"]["mesh.mat"] == job["mesh_sha"] == audit["mesh.mat"], "mesh identity")
    elements, boundary = mesh["elems"].astype(int)-1, mesh["boundary"].astype(int)-1
    xyz = mesh["nodes_mm"]
    require(elements.min() == boundary.min() == 0 and
            max(elements.max(), boundary.max()) < len(xyz), "indexing")
    old = loadmat(track("zones", Path(job["zones"]), job["zones_sha"]),
                  variable_names=["zone", "arm_points", *[f"face{j}" for j in range(1, 5)]])
    np.testing.assert_array_equal(points, old["arm_points"])
    meta = read(product("contacts.local.json"))
    require(prior["products"]["contacts.local.json"] == audit["contacts.local.json"], "contacts ID")
    leads = [t for t in meta["scenarios"] if "TT1x1_ttrkg" in t["id"]]
    require(leads, "missing reference")
    for lead in leads:
        i, j = lead["drive_groups"]
        u, v = lead["measure_groups"]
        require([lead["groups"][k] for k in (i, u, v, j)] == [[k] for k in audit["arm_ids"]],
                "TT1x1 polarity")
    vertices = contact_faces(folder, mesh, audit)
    cq = read(track("CEM", folder.parent/"cem/cem_contacts_qc.local.json"))
    trial = next(t for t in cq["scenarios"] if t["id"] == leads[0]["id"])
    arms = []
    for side_idx, (side, sign, ids) in enumerate(SIDES):
        cyl, = [c for c in settings["synthetic_cylinders"] if c["direction"] == sign]
        join, = [j for j in plc["joins"] if sign*j["x_mm"] > 0]
        saved, = [j for j in joins["synthetic_cylinders"] if j["definition"] == cyl]
        require(all(saved[k] == v for k, v in join.items()) and
                join["cross_section_covered_fraction"] > 1-1e-9, "actual join")
        cut, yz, r = cyl["cut_x_mm"], np.array(join["centre_yz_mm"]), join["radius_mm"]
        bound = max(sign*n for n in (cut, limits[0][side_idx], limits[1][side_idx]))
        np.testing.assert_allclose([r*2*np.pi, sign*(cut-join["x_mm"]), sign*(saved["far_x_mm"]-cut)],
                                   [370, join["inset_mm"], 180], rtol=0, atol=1.e-6)
        pads = []
        for pos, dist in zip(ids, [120, 20]):
            key = audit["arm_ids"][pos]
            rule, = [item for item in plc["rules"] if item.get("id") == key]
            contact, = [p for p in meta["physical_contacts"] if p["id"] == key]
            qc, = [p for p in trial["contacts"] if p["id"] == key]
            require(rule["axial_distance_mm"] == dist and rule["angle_degrees"] == 90
                    and qc["z_contact_ohm_m2"] == .01, "placement or contact resistance")
            raw = np.array(plc["reconstructed_centres"][key]["raw_lps_mm"])
            np.testing.assert_allclose(raw, [cut+sign*dist, yz[0], yz[1]+r], rtol=0, atol=1.e-7)
            np.testing.assert_array_equal(raw, contact["raw_lps_mm"])
            np.testing.assert_array_equal(points[pos], contact["projected_lps_mm"])
            faces = boundary[np.asarray(qc["boundary_face_ids"])-1]
            np.testing.assert_array_equal(faces, old["face"+str(pos+1)]-1)
            np.testing.assert_array_equal(np.unique(faces), vertices[pos])
            pads.append(Record(pos=pos, p=points[pos], raw=raw, faces=faces, qc=qc,
                        first=np.array(plc["input_centres"][key]["raw_lps_mm"])))
        arms.append(Record(side=side, sign=sign, yz=yz, r=r, cut=cut, join=join["x_mm"],
                           bound=bound, pads=pads, humerus=humeri[side_idx]))
    frac = loadmat(product("fractions_q4096.mat"), variable_names=["fractions"])["fractions"]
    return Record(code=code, xyz=xyz, elements=elements, boundary=boundary, zone=old["zone"].ravel(),
                  frac=frac, inventory=inventory, ct=ct, mask=mask, body=body, domain=domain, bone=bone,
                  fat=fat, subcut=subcut, inner=inner, initial=initial, arms=arms, spacing=spacing, origin=origin,
                  seg=passport["segmentation_version"], breath=prior["ct_provenance"]["breath_state"])
