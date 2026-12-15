"""Read the unmodified CT and existing surfaces. No assembly or electrical solution."""
import hashlib
import json
from pathlib import Path
import zipfile

import nibabel as nib
import numpy as np
import pyvista as pv
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
NB = HERE.parents[2]
ROOT = NB.parent
PRIVATE = NB / ".notebook-runs" / HERE.parent.name
HIST = ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory"
SAVED = ROOT / "Experiments/scorpion_20261022/derived/exploratory/fem_smart_20261026"
CFG = ROOT / "configs/scorpion_canonical_stl.json"
NIK_ARCHIVE = '3435ecc7f8d42ac3b3e90a2fd69822b80d0a10349958e65646d0f84fb6edc26b'
ROLES = ["I_plus", "V_plus", "V_minus", "I_minus"]
LABELS = ["I+", "V+", "V−", "I−"]


# Reference order: TEPC 2..7, then TT 1x1. Each row is an LPS centre in mm.
REFERENCE = {
    "nik": "54fa0115a96344e7f44145b25877695e8f368e84418085092f9e27c41e020eb2",
    "georg": "86c2d49bd68be760dc0b9434b84fd94a1ab018e9b38ac10868a678577e2cb523",
}


def check_reference(subject, raw, arm, roles):
    centres = np.vstack([raw, arm]).astype("<f8")
    require(centres.shape == (28, 3), "expected 24 TEPC and four TT centres")
    payload = ("|".join(roles) + "\n").encode("ascii") + centres.tobytes()
    digest = hashlib.sha256(payload).hexdigest()
    require(digest == REFERENCE[subject], "changed reference placement or polarity, review CT first")
    return digest

def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def xyz(subject, archive):
    points, sources = [], {}
    if subject == "nik":
        require(sha(archive) == NIK_ARCHIVE, "wrong surface export")
        import re
        report = HIST / "tepc_preparation_20260911/report/reader_text.md"
        text = report.read_text(encoding="utf-8-sig")
        control = {}
        for line in text.splitlines():
            if re.match(r"^\| TEPC-[2-7] \| [IV][+−] \|", line):
                tag, role, *args = [s.strip() for s in line.strip("|").split("|")]
                control[int(tag[-1]),role] = [float(v.replace(",", ".")) for v in args]
        require(len(control) == 24, "archive reference table")
        sources.update(archive=sha(archive), reference=sha(report))
        with zipfile.ZipFile(archive) as z:
            require(set(z.namelist()) == {f"tepc_{j}.json" for j in range(2, 8)}, "unexpected members")
            for j in range(2, 8):
                rec = json.loads(z.read(f"tepc_{j}.json").decode("utf-8-sig"))
                require(rec["source_basename"] == "nik_body_arm_parameter_surface_1mm_candidate.stl"
                        and rec["units"] == "mm", "U1 geometry provenance")
                for role, name in zip(ROLES, LABELS):
                    v = rec["preliminary_electrode_centers_xyz_mm"][role]
                    np.testing.assert_allclose(v, control[j, name], rtol=0, atol=.000501)
                    points.append(v)
    else:
        folder = HIST / "georg_tepc_manual_20261011"
        for j in range(2, 8):
            f = folder / "normalised" / f"georg_tepc_{j}.json"
            rec = read(f)
            ctx = rec["measurement_context"]
            require(ctx["recording"]["id"] == f"{j+10:03d}" and
                    ctx["physical_coordinate_frame"] == "LPS" and ctx["units"] == "mm", "U2 mapping")
            require(rec["import_provenance"]["original_sha256"] == sha(folder/"originals"/f.name),
                    "U2 original file")
            sources[str(j)] = sha(f)
            sources["ct" + str(j)] = ctx["ct_sha256"]
            for role in ROLES:
                points.append(rec["preliminary_electrode_centers_xyz_mm"][role])
    arr = np.asarray(points, dtype=float)
    require(arr.shape == (24, 3) and np.isfinite(arr).all(), "coordinates")
    for group in arr.reshape(6,4,3):
        require(len(np.unique(group, axis=0)) == 4, "overlap")
    return arr, sources


def load(subject, archive):
    entry, = [v for v in read(CFG)["subjects"] if v["subject_alias"] == subject]
    folder = ROOT / entry["directory"]
    passport_file = ROOT / entry["source_passport"]
    require(sha(passport_file) == entry["source_passport_sha256"], "segmentation passport")
    s = read(passport_file)
    raw, audit = xyz(subject, archive)
    if subject == "georg":
        require(all(audit["ct"+str(j)] == s["ct_sha256"] for j in range(2,8)), "U2 CT identity")
    mat = SAVED / subject / "materials"
    prior = read(mat / "preparation.local.json")
    ct = Path(prior["configuration"]["inputs"]["ct"])
    require(ct.is_file() and sha(ct) == s["ct_sha256"] == prior["sources"][str(ct)],
            "segmentation and reference surface must use the same CT")
    audit.update(ct=sha(ct), preparation=sha(mat/"preparation.local.json"),
                 mask_passport=sha(passport_file))
    for f in ["contacts.local.json", "mesh.mat"]:
        audit[f] = sha(mat / f)
        require(audit[f] == prior["products"][f], f)
    mesh = loadmat(mat / "mesh.mat", variable_names=["nodes_mm", "boundary"])
    faces = mesh["boundary"].astype(np.int64) - 1
    require(faces.min() == 0 and faces.max() < len(mesh["nodes_mm"]), "boundary indexing")
    boundary = pv.PolyData(mesh["nodes_mm"], np.c_[np.full(len(faces),3), faces].reshape(-1))
    boundary = boundary.extract_surface().clean()
    meta = read(mat / "contacts.local.json")
    leads = [x for x in meta["scenarios"] if "TT1x1_ttrkg" in x["id"]]
    require(len(leads) > 0, "missing reference for arms")
    i0, i1 = leads[0]["drive_groups"]
    v0, v1 = leads[0]["measure_groups"]
    keys = [i0, v0, v1, i1]
    def members(scenario):
        require(scenario["drive_groups"] == [i0, i1] and scenario["measure_groups"] == [v0, v1],
                "inconsistent TT polarity")
        pads = []
        for k in keys:
            name, = scenario["groups"][k]
            pads.append(name)
        return pads
    require(len(keys) == 4 and all(members(q)==members(leads[0]) for q in leads), "TT grouping")
    known = {x["id"]: x for x in meta["physical_contacts"]}
    ids = members(leads[0])
    arm = np.array([known[i]["projected_lps_mm"] for i in ids])
    require(all(("I" if "I" in k else "U") == t for k,t in zip(keys,"IUUI")), "TT order")
    audit["arm_ids"] = ids
    audit["placement_sha256"] = check_reference(subject, raw, arm, ROLES)
    native = {}
    for name in ("body", "heart", "lung", "bone"):
        path = folder / (name + ".stl")
        audit[name] = sha(path)
        require(audit[name] == entry["files"][path.name]["sha256"], name)
        native[name] = pv.read(path)
    # Query the original surfaces before any display simplification.
    _, skin = native["body"].find_closest_cell(raw, return_closest_point=True)
    _, model = boundary.find_closest_cell(raw, return_closest_point=True)
    _, arm_on_ref = boundary.find_closest_cell(arm, return_closest_point=True)
    arm_projection = np.linalg.norm(arm_on_ref-arm,axis=1)
    audit["arm_to_reference_mm"] = arm_projection.tolist()
    ct_img = nib.load(ct)
    aff = np.diag([-1., -1., 1., 1.]) @ ct_img.affine
    ind = nib.affines.apply_affine(np.linalg.inv(aff), raw)
    require(np.max(np.abs(nib.affines.apply_affine(aff, ind)-raw)) < 1e-8, "LPS round trip")
    spacing = nib.affines.voxel_sizes(aff)
    edges = np.minimum(ind+.5, np.asarray(ct_img.shape)-.5-ind) * spacing
    margin = edges.min(axis=1)
    ds, dm = [np.linalg.norm(raw - x, axis=1) for x in (skin, model)]
    summary = []
    for j in range(6):
        sl = slice(4*j, 4*j+4)
        summary.append(dict(participant="U1" if subject=="nik" else "U2", tepc=j+2,
                            record="geometry_only" if subject=="nik" else f"{12+j:03d}",
                            n_centres=4, max_to_native_mm=f"{ds[sl].max():.3f}",
                            max_to_reference_mm=f"{dm[sl].max():.3f}",
                            min_ct_edge_mm=f"{margin[sl].min():.3f}",
                            n_edge_5mm=int((margin[sl] <= 5).sum())))
    audit.update(source_lps_mm=raw.tolist(), native_closest_mm=skin.tolist(),
                 reference_closest_mm=model.tolist(), arm_lps_mm=arm.tolist(),
                 roles=ROLES, affine_lps=aff.tolist(), metadata_only=True)
    return dict(raw=raw, arm=arm, skin=skin, model=model, ds=ds, dm=dm, margin=margin,
                native=native, boundary=boundary, ct=ct_img, affine=aff, vox=ind,
                subject=subject, audit=audit, summary=summary)
