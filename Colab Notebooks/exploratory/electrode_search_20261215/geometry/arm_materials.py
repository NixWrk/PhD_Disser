"""Audit only existing mesh geometry and tissue fractions. No electrical solver."""
import csv
import io
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.io import loadmat

from landmarks import HERE, PRIVATE, SAVED, ROOT, CFG, check_reference, read, require, sha


def contact_faces(folder, mesh, audit):
    cem = folder.parent / "cem"
    qc_file = cem / "cem_contacts_qc.local.json"
    manifest = read(cem / "cem_contacts_manifest.local.json")
    qc = read(qc_file)
    require(manifest["mesh_sha256"] == audit["mesh.mat"] == qc["mesh_sha256"]
            and manifest["CEM_contacts_QC_passed"] and qc["CEM_contacts_QC_passed"], "CEM metadata")
    sums = {Path(it["path"]).name: it["sha256"]
            for it in [*manifest["input_products"], *manifest["products"]]}
    require(sha(qc_file) == sums[qc_file.name] and
            sha(folder / "contacts.local.json") == sums["source_contacts.local.json"], "CEM files")
    pads = {}
    for trial in qc["scenarios"]:
        if "TT1x1_ttrkg" not in trial["id"]:
            continue
        by_id = {p["id"]: p for p in trial["contacts"]}
        for name in audit["arm_ids"]:
            p = by_id[name]
            require(p["passed"] and p["edge_connected"], "invalid contact")
            idx = np.array(p["boundary_face_ids"], dtype=int) - 1
            require(0 <= idx.min() and idx.max() < len(mesh["boundary"]), "boundary indices")
            verts = np.unique(mesh["boundary"][idx] - 1)
            require(set(verts + 1) == set(p["node_ids"]), "support vertices")
            if name in pads:
                require(np.array_equal(verts, pads[name]), "different TT support between scenarios")
            pads[name] = verts
    return [pads[n] for n in audit["arm_ids"]]


def subject_rows(subject, code):
    folder = SAVED / subject / "materials"
    prior = read(folder / "preparation.local.json")
    audit = read(PRIVATE / (subject + ".local.json"))
    require(sha(folder / "preparation.local.json") == audit["preparation"], "reference metadata")
    arm = np.asarray(audit["arm_lps_mm"])
    check_reference(subject, audit["source_lps_mm"], arm, audit["roles"])
    config = prior["configuration"]
    require(config["coordinates"]["geometry_frame"] == "LPS" and
            config["coordinates"]["units"] == "mm", "coordinates")
    require(config["materials"]["order"] == ["soft_background", "lung", "bone", "heart", "fat"]
            and config["materials"]["outside_ct"] == "soft_background", "material order")
    completed = prior["completed_geometry_settings"]
    source = completed["body"]
    native = ROOT / source["source_stl"]
    require(sha(native) == source["source_stl_sha256"], "body used in mesh preparation")
    entry, = [e for e in read(CFG)["subjects"] if e["subject_alias"] == subject]
    surface = ROOT / entry["directory"] / "body.stl"
    require(sha(surface) == audit["body"], "display body")
    # Different extractions of the same CT can have different triangulations.
    native_limits = [pv.read(p).bounds[:2] for p in (native, surface)]

    def load_product(name):
        require(sha(folder / name) == prior["products"][name], name)
        return loadmat(folder / name)

    mesh = load_product("mesh.mat")
    nodes, elems = mesh["nodes_mm"], mesh["elems"] - 1
    require(elems.min() == 0 and elems.max() < len(nodes), "node numbers")
    volumes = np.empty(len(elems))
    for start in range(0, len(elems), 50000):
        points = nodes[elems[start:start+50000]]
        volumes[start:start+len(points)] = np.linalg.det(points[:, 1:] - points[:, :1]) / 6000.
    require(volumes.min() > 0, "oriented volume")
    pads = contact_faces(folder, mesh, audit)
    groups = []
    for side, sign, idx, contacts in [("R",-1,0,[0,1]), ("L",1,1,[3,2])]:
        cylinder, = [p for p in completed["synthetic_cylinders"] if p["direction"] == sign]
        require(cylinder["axis"] == "x", "extension axis")
        bound = max(sign * x for x in [cylinder["cut_x_mm"], *(b[idx] for b in native_limits)])
        distal = (nodes[:, 0] * sign > bound)[elems].all(axis=1)
        require(distal.any(), "empty distal selection")
        distances = sign * arm[contacts, 0] - bound
        require(distances.min() > 0, "reference centre not beyond the shoulder limit")
        patch_min = [np.min(sign * nodes[pads[j], 0] - bound) for j in contacts]
        flags = np.zeros(len(nodes), dtype=bool)
        flags[np.concatenate([pads[j] for j in contacts])] = True
        touches = flags[elems].any(axis=1)
        require(touches.any() and distal[touches].all(), "pad with non-distal adjacent elements")
        groups.append((side, distal, distances, patch_min, int(touches.sum())))
    require(not (groups[0][1] & groups[1][1]).any(), "overlap")
    for q in (1024, 4096):
        part = load_product(f"fractions_q{q}.mat")
        frac = part["fractions"]
        outside = part["outside_ct_fraction"].ravel()
        require(frac.shape == (len(elems),5) and outside.shape == (len(elems),), "fractions")
        for side, idx, offsets, pad_min, n_touch in groups:
            vol, f, exterior = volumes[idx], frac[idx], outside[idx]
            require(np.all(f >= 0) and np.all(f.sum(axis=1) == 1) and
                    np.all((exterior >= 0) & (exterior <= f[:,0])), "invalid tissue fractions")
            totals = np.einsum("i,ij->j",vol,f)
            require(abs(totals.sum() - vol.sum()) < 1e-6, "volume balance")
            fmt = lambda x: f"{x:.4f}"
            yield dict(participant=code, side=side, q=q, whole_elements=len(vol),
                       selected_ml=fmt(vol.sum()), outside_ct_ml=fmt(vol @ exterior),
                       soft_ml=fmt(totals[0]), other_ml=fmt(totals[1:].sum()),
                       n_with_other=int((f[:,0] != 1).sum()),
                       I_axial_offset_mm=fmt(offsets[0]), V_axial_offset_mm=fmt(offsets[1]),
                       I_min_vertex_mm=fmt(pad_min[0]), V_min_vertex_mm=fmt(pad_min[1]),
                       n_incident=n_touch)


def main():
    rows = [r for s,c in [("nik","U1"), ("georg","U2")] for r in subject_rows(s,c)]
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    table = HERE / "arm_materials.csv"
    if sys.argv[1:] == ["--create-summary"] and not table.exists():
        with table.open("x", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
    require(table.read_text(encoding="utf-8") == buf.getvalue(), "changed reference table")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
