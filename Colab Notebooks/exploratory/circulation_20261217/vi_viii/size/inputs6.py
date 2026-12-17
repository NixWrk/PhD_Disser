"""Чтение одной маски и собственной статической модели. Только для geometry6.py."""
# ruff: noqa: E402
# Ограничение потоков и разрешение версий IV/V предшествуют импорту их зависимостей.
import os
import sys
from pathlib import Path
from protocol6 import ANCHORS, CT, EXP, II, ROOT, check, sha, pinned, read

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import nibabel as nib
from scipy.io import loadmat

V = CT / "inverse_series/electric"
IV = CT / "motion_series/electric"
REFINE = EXP / "electrode_search_20261215/refinement"
RR = EXP.parent / "cardiac_4d_segmentation/heart_rr_analysis"
VOL = EXP / "study_20261216/volunteers"
sys.path[:0] = [str(VOL), str(V)]
import common as cohort
import anchor5 as v
from anchor5 import d, m

check(Path(cohort.__file__).resolve() == VOL / "common.py" and
      Path(v.__file__).resolve() == V / "anchor5.py", "module_origin")

# Версии входов 17.12.2026. Сами снимки, их расположение и идентификаторы не публикуются.
AUDIT = "43e2bdb063a6b6c7e7bf80949babb20a272060944e5c52f6fc8fb21bf2f355eb"
GATES = "8eb9ea32d81d227abf8a3078ae3e797779a9e2581fd5119369f0c21a6826b913"
TIMES = "9e310417257a93c2af6d7c2fd8767f1dfc2fd570be7c01aaa5ca5a2262b3ebd8"
PREP = {"U1": "363ddca46177821b13d5181ce52d6522c6e0313b7864d0090236e27a7ba7ea7a",
        "U2": "6e5aa1125f873d21cf6ad84392eefd259dfecb454acec4ea7c7f3cd5bf05523e",
        "U3": "7ffe5d308a1b1491c207bf8f7bde71efd9c04a215302d42e73927e5f086a16f5"}
BODY = {"U1": "bd2cf00857e00e24a090516cbe6e962cb2afe712f6823380db3bf31931678ed1",
        "U2": "a14c6f524db437cd572736c9efd49d11f1acf552de8c5cc2a939d2f507aabe6d",
        "U3": "5434a5af4f08e84740cc2a79b7ed086e1741feaf3d3ab5dbdf76892b0b397eab"}
MASK = {"U1_R1": "f07990cd5ff46ea5858b47d72be8d138e5d32851f1fcc4f0349ce9414bb0bdcc",
        "U1_R2": "cac54dc510d168ab45d45ec806a42d5b9cfc934f46d3f72af8f5129c6efc7524",
        "U2_R1": "0372ac0ccedc729d1061e02492fce60d818cacbeba6f5a93cf3a4a160f5ad76b",
        "U2_R2": "0ccd3889ba0f6d14ed9e1101b83a3e1cd8b7280b3b6e2f4efa553a23c9619ebb"}
CONV = {"U1": "22a944f9faf2592b0227fb8354cfb71bf3462de7d2e0dea76ac774ec2ecbf0d6",
        "U2": "33273b691d69b50f0f3c1b28530ca15e975f0bdb9a71c03df3c5d9d4780fcaaa"}
QC = {"U1": "0a7026e23233aadd753536d9cc5599162c991a369836851ba3779081735a3bce",
      "U2": "d4ed4f51c3c84966ceb8938d4c07e794a7600c6f901bb195e2943e4e966299cd"}
BASES = ("9a27a6aafb28aeafb49ed044bf2de509586857012e30f530fc05ccd9e5acf03e",
         "6d747a0e2b49eed8c819e5b168a715a013395418c34d41848b5c8a69bbc94d4e")
READY = ("80861c1bf12a84c53b34b101fc3f686d1e4602ad9fd4dc9cc4566a50158cae2a",
         "eaaf6d79a855feee0ae9757d3b64d59807aa43c4c7f4fdf37eecb36774e6c51c")


def sources():
    # Сопоставление кода с V до загрузки библиотеки подсчёта точек.
    for key, stamp in zip(BASES, READY):
        manifest = pinned(v.ROOT / key / "ready.json", stamp)
        check(manifest["settings"]["codes"] == v.stamps(), "IV_V_version")
    return {**v.stamps(), "common.py": sha(VOL / "common.py")}


def static(subject):
    source = pinned(EXP / "scorpion_20261214/ct_fem/result.json", AUDIT)
    entry, version = cohort.registry()[subject]
    case = source["cases"]["У" + subject[-1]]
    home = ROOT / entry["FEM_preparation_directory"]
    folder = cohort.OCT / "derived/exploratory/fem_smart_20261026" / entry["subject_alias"] / "materials"
    prep = pinned(folder / "preparation.local.json", PREP[subject])
    stl = pinned(ROOT / entry["source_passport"], entry["source_passport_sha256"])
    check(version == case["pipeline"] and prep["subject_alias"] == entry["subject_alias"]
          == stl["subject_alias"] and stl["segmentation_version"] == "2.18.0", "static_identity")
    products = prep["products"]
    inv = pinned(folder / "material_inventory.local.json", products["material_inventory.local.json"])
    sources = inv["identity"]["inputs"]
    paths = {k: home / (k + "_within_domain.nii.gz") for k in ("lung", "heart", "bone", "fat")}
    paths["body"] = home / "computational_body_mask.nii.gz"
    hashes = {k: sha(p) for k, p in paths.items()}
    for k, p in paths.items():
        check(hashes[k] == (BODY[subject] if k == "body" else sources[str(p)]), "static_" + k)
    ct, = [Path(p) for p, h in sources.items() if h == stl["ct_sha256"]]
    check(sha(ct) == stl["ct_sha256"] and np.array_equal(nib.load(ct).affine,
          nib.load(paths["heart"]).affine), "static_ct")
    for name in ("mesh.mat", "fractions_q4096.mat", "mesh_quality.local.json"):
        check(sha(folder / name) == products[name], "static_product")
    qc = read(folder / "mesh_quality.local.json")
    check(qc["passed"] and qc["units"] == "mm" and qc["coordinate_frame"] == "LPS" and
          qc["mesh_sha256"] == case["mesh_sha256"] == products["mesh.mat"], "static_mesh")
    check(prep["configuration"]["materials"] == dict(
        order=["soft_background", "lung", "bone", "heart", "fat"],
        priority=["lung", "bone", "heart", "fat", "background"],
        outside_ct="soft_background", points=[1024, 4096], seed=20261008), "material_order")
    proof = dict(audit=AUDIT, prep=PREP[subject], masks=hashes, ct=stl["ct_sha256"],
                 registry=source["registry_sha256"], version=version, mesh=products["mesh.mat"],
                 fractions=products["fractions_q4096.mat"])
    return paths, folder, entry, proof, case


def phase(anchor, entry):
    subject, cycle = anchor.split("_")
    index, pct, interval = ANCHORS[anchor]
    rr = int(cycle[1])
    paths = read(EXP.parent / ".notebook-runs" / CT.name / "paths.json")
    root = Path(paths["H0"]["path"]).parents[2]
    base = root if subject == "U1" else root.parent / entry["subject_alias"]
    check(base.resolve().drive.lower() == ROOT.drive.lower(), "nonlocal_input")
    conv = pinned(base / "phases/conversion_manifest.json", CONV[subject])
    qc = pinned(base / "products_v2/qc_manifest.json", QC[subject])["phases"][index]
    timing = RR / "chamber_volumes_by_rr.csv"
    gates = RR / "cardiac_gating_source_data.csv"
    check(sha(timing) == TIMES and sha(gates) == GATES, "timing_source")
    gate, = [r for r in cohort.read(gates, {base.name}) if int(r["cycle_index"]) == rr]
    rows = [r for r in cohort.read(timing, {base.name}) if int(r["cycle_index"]) == rr - 1]
    row = min(rows, key=lambda x: float(x["time_after_cycle_r_ms"]))
    ident = f"phase_{index:02}"
    frame = conv["phases"][index]
    check(frame["phase_id"] == row["phase_id"] == qc["phase_id"] == ident and
          qc["qc_status"] == "pending_manual_review" and
          frame["dicom_phase_keyword"] == "NominalPercentageOfCardiacPhase" and
          float(frame["dicom_phase_value"]) == pct + 100*(rr-1) and
          float(row["rr_percent"]) == pct + 100*(rr-1) and
          float(row["phase_percent_within_cycle"]) == pct and
          gate["source_series_folder_name"] == conv["source_series_folder_name"] and
          len(set(frame["source_sop_uid_sha256"])) == frame["slice_count"] == 256, "phase_identity")
    duration = (float(gate["rpeak_end_s"]) - float(gate["rpeak_start_s"]))*1000
    m.close([duration, float(gate["rr_interval_ms"]), float(row["rr_interval_ms"])], interval, .0001)
    m.close(float(row["time_after_cycle_r_ms"]), duration*pct/100, 1.e-5)
    for k in ("rpeak_start_s", "rpeak_end_s"):
        m.close(float(row[k]), float(gate[k]), 1.e-6)
    path = base / "products_v2" / ident / "whole_heart.nii.gz"
    check(sha(path) == MASK[anchor], "phase_digest")
    image = nib.load(path)
    check(image.shape == tuple(frame["shape"]) == (512, 512, 256) and
          image.header.get_xyzt_units()[0] in ("unknown", "mm") and
          frame["affine_coordinate_system"] == "NIfTI RAS+", "phase_grid")
    for mat in (image.get_sform(), image.get_qform()):
        m.close(mat, image.affine, 1.e-5)
    m.close(nib.affines.voxel_sizes(image.affine), frame["voxel_spacing_mm"], 1.e-7)
    mask = np.asanyarray(image.dataobj)
    check(mask.dtype == np.uint8 and mask.max() == 1, "binary_phase")
    metrics = qc["products"]["whole_heart"]["metrics"]
    check(int(mask.sum()) == metrics["voxel_count"], "phase_count")
    volume = mask.sum()*abs(np.linalg.det(image.affine[:3, :3]))/1000
    m.close(volume, metrics["volume_ml"], 1.e-5)
    proof = dict(mask=MASK[anchor], conversion=CONV[subject], qc=QC[subject],
                 times=TIMES, gates=GATES, index=index, pct=pct, interval=interval,
                 spacing_mm=frame["voxel_spacing_mm"], header_units=image.header.get_xyzt_units()[0],
                 status=qc["qc_status"])
    return mask, m.LPS @ image.affine, proof


def grids(subject, folder, proof):
    old = loadmat(folder / "fractions_q4096.mat", variable_names=["fractions"])["fractions"]
    if subject == "U3":
        return {0: dict(mesh=str(folder / "mesh.mat"), mesh_sha=proof["mesh"])}, old, None
    plan = pinned(d.two.RUNS / II / "plan.json", II)
    check(plan["frequency"] == 100000 and plan["device"] == "Scorpion" and
          plan["rho"]["base"] == d.RHO, "series_II")
    zones = pinned(d.two.base.WORK / "zones.local.json", d.two.base.ZONES)
    job, = [x for x in zones["jobs"] if x["subject"] == subject]
    check(job["mesh_sha"] == proof["mesh"] and job["frac_sha"] == proof["fractions"]
          and sha(job["zones"]) == job["zones_sha"], "zone_origin")
    zone = loadmat(job["zones"], variable_names=["zone"])["zone"].ravel()
    levels = {}
    prev = proof["mesh"]
    for level in (1, 2):
        tag = f"{subject}_L{level}"
        p = REFINE / "mesh/private" / tag
        meta = plan["inputs"][tag + "_fresh"]
        grid = pinned(p / "ready.json", meta["grid"])
        parts = pinned(p / "parts_fresh.json", meta["operator"])
        mesh_sha = meta["files"]["mesh"]
        part_sha = meta["files"]["parts"]
        check(grid["subject"] == subject and grid["level"] == level and
              grid["parent_sha"] == proof["mesh"] and grid["previous_sha"] == prev and
              grid["quality"]["passed"] and grid["quality"]["all_positive"] and
              grid["surface"]["passed"] and grid["root_surface"]["passed"] and
              grid["integration"]["points"] == [1024, 4096] and
              grid["sha"] == parts["mesh"] == mesh_sha == sha(p / "mesh.mat"), "level_identity")
        check(parts["units"] == "m" and parts["variant"] == "fresh" and
              parts["zone"] == job["zones_sha"] and parts["fraction_source"] == proof["fractions"]
              and parts["n_nodes"] == grid["nodes"] and parts["n_elements"] == grid["elements"]
              and parts["sha"] == part_sha == sha(p / "parts_fresh.mat"), "level_parts")
        levels[level] = dict(mesh=str(p / "mesh.mat"), mesh_sha=mesh_sha,
                             parts=str(p / "parts_fresh.mat"), parts_sha=part_sha,
                             nodes=grid["nodes"], version=II, zone_sha=job["zones_sha"])
        prev = mesh_sha
    return levels, old, zone
