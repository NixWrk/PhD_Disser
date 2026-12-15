"""Immutable input selection. No signal or field derived from other devices."""

import os
from pathlib import Path
import csv
import json
import hashlib
import sys
import platform

RUN = Path(__file__).resolve().parent
EXP, NB, ROOT = RUN.parents[1:4]
WORK = NB / ".notebook-runs" / RUN.parent.name
WORK.mkdir(parents=True, exist_ok=True)
for k in ["MPLCONFIGDIR", "TEMP", "TMP", "MATLAB_PREFDIR"]:
    d = WORK / k
    d.mkdir(exist_ok=True)
    os.environ[k] = str(d)
for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np
import nibabel as nib
import scipy

SC = EXP / "scorpion_20261214"
sys.path.insert(0, str(SC))
import limits

MAT = ROOT / "MATLAB_TRKG4_real_subjects"
SESSION = ROOT / "Experiments/scorpion_20261022"
SMART = SESSION / "derived/exploratory/fem_smart_20261026"
V2 = NB / "scorpion_v2"

PCT = [14, 23, 33, 43, 53, 62, 72, 82, 92, 1, 11, 21]
PAIRS = [i for i in range(11) if i != 8]
PIN = NB / ".notebook-runs/heart_eit_20261214/H3/ct.inputs.json"
RHO = np.array(limits.anchor)
RHO[3] = 2 / (1 / 1.35 + 1 / limits.anchor[3])


def check(rho):
    status, edges = limits.classify(rho, mode="primary", frequency_hz=100000, device="Scorpion")
    assert rho[1] >= limits.anchor[1]
    return status, edges


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def js(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, data):
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        w.writeheader()
        for row in data:
            assert row.keys() == data[0].keys()
            w.writerow(
                {k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()}
            )


def record(p, key="records"):
    (one,) = [r for r in js(p)[key] if r["record_id"] == ID]
    return one


TXT_HASH = "29084f30c8adef869c8bdad6f1fa0361771202080d769acc5f6c545a58920fc4"
(ID,) = [
    r["record_id"]
    for r in js(SESSION / "record_identity.json")["records"]
    if r["sha256"] == TXT_HASH
]
assert ID.endswith("-004")
M = SMART / record(SESSION / "record_identity.json")["subject_id"]
assert M.resolve().parent == SMART.resolve()


def inventory():
    files = {}

    def add(key, p, expected=None):
        value = sha(p)
        assert not expected or value == expected, key
        assert key not in files
        files[key] = dict(path=str(p), sha256=value)
        return p

    add("index", PIN, "baa6a515076b9ad6c53590708f919590e4abdde9d0077888f68ea85491881909")
    pins = {Path(k): v for k, v in js(PIN).items()}
    # Read only U1 CT masks from this index.
    dyn = next(p for p in pins if "products_v2" in p.parts).parents[2]
    for i in range(12):
        phase = f"phase_{i:02d}"
        lv = "heart_ventricle_left.nii.gz"
        for label, p in [
            ("H", dyn / "products_v2" / phase / "whole_heart.nii.gz"),
            ("LV", dyn / "automatic_masks_v2" / phase / "heartchambers_highres" / lv),
            ("old", dyn / "automatic_masks" / phase / lv),
        ]:
            add(label + str(i), p, pins[p])
    timing = NB / "cardiac_4d_segmentation/heart_rr_analysis/chamber_volumes_by_rr.csv"
    add("timing", timing, pins[timing])
    add("conversion", dyn / "phases/conversion_manifest.json")
    add("segmentation", dyn / "automatic_masks_v2/segmentation_manifest_gpu0_p0_12.json")
    add("definitions", dyn / "products_v2/qc_manifest.json")
    aud = js(add("audit", SC / "ct_fem/result.json"))["cases"]["У1"]
    f = js(add("forward", M / "electrical/forward.local.json"))
    ident = f["identity"]
    assert f["frequency_hz"] == 100000 and not f["individual_fitted"] and not f["fitted_gain"]
    assert (
        ident["registry_sha256"] == limits.SHA
        and tuple(ident["material_order"]) == limits.MATERIALS
    )
    assert (
        f["FEM_was_run"]
        and f["own_drive_is_working_assumption"]
        and ident["mesh_sha256"] == aud["mesh_sha256"]
    )
    assert f["subject_alias"] == M.name and not f["tissue_parameters_fitted"]
    add("registry", limits.REGISTRY)
    add("bounds", SC / "limits.py")
    add("kernel", MAT / "src/trkg4_lateral_cem_response.m", ident["response_kernel_sha256"])
    add("parts", M / "electrical/prepared_materials.mat")
    add("contacts", M / "cem/cem_contacts.mat", ident["cem_sha256"])
    add("mesh", M / "materials/mesh.mat", ident["mesh_sha256"])
    prep = js(
        add(
            "preparation",
            M / "materials/preparation.local.json",
            ident["materials_manifest_sha256"],
        )
    )
    assert prep["products"]["mesh.mat"] == aud["mesh_sha256"]
    add("fractions", M / "materials/fractions_q4096.mat", prep["products"]["fractions_q4096.mat"])
    inv = js(
        add(
            "inventory",
            M / "materials/material_inventory.local.json",
            prep["products"]["material_inventory.local.json"],
        )
    )
    assert tuple(inv["order"]) == limits.MATERIALS and inv["seed"] == 20261008
    for p, h in inv["identity"]["inputs"].items():
        if p.endswith("_within_domain.nii.gz"):
            add(Path(p).name.split("_")[0], Path(p), h)
    add("protocol", SESSION / "PROTOCOL.md")
    add("recordings", SESSION / "RECORDINGS.md")
    rid = record(add("identity", SESSION / "record_identity.json"))
    assert rid["subject_id"] == M.name
    link = record(
        add("matches", SESSION / "derived/scorpion_bin_review/txt_binary_matches.local.json"),
        "matches",
    )
    add("annotation", SESSION / "annotations/session_1140/candidate_annotations.local.json")
    sd = SESSION / "derived/exploratory/session_3340"
    summary = record(add("qc", sd / "summary.local.json"))
    add("pack", sd / (ID + ".local.npz"), summary["arrays_sha256"])
    add("txt", SESSION / rid["raw_relative_path"], rid["sha256"])
    (binary,) = (SESSION / "raw").rglob(link["bin_name"])
    add("bin", binary, link["bin_sha256"])
    for name in ("audit_scorpion_session", "scorpion_qc", "session_20261022", "lateral_pilot"):
        add(name, V2 / (name + ".py"))
    add("H6_repeat", EXP / "heart_eit_20261214/H6/repeat.csv")
    add("task", RUN.parent / "TASK.md")
    passport = {k: v["sha256"] for k, v in files.items()}
    manifest = RUN / "inputs.json"
    if manifest.exists():
        pinned = js(manifest)
        # Publication changed one cross-reference. Neither text is a numerical input.
        if passport["task"] != pinned["task"]:
            previous = (
                (RUN.parent / "TASK.md")
                .read_text(encoding="utf-8")
                .replace(
                    "локальном протоколе фаз `posterior_lv_20261209/phase_protocol.md`",
                    "[протоколе фаз](../posterior_lv_20261209/phase_protocol.md)",
                )
            )
            passport["task"] = hashlib.sha256(previous.encode()).hexdigest()
        assert passport == pinned, "Input drift"
    else:
        raise FileNotFoundError("The original SKT1 passport is required")
    (WORK / "paths.json").write_text(
        json.dumps(files, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        len(passport),
        "inputs checked",
        platform.python_version(),
        np.__version__,
        scipy.__version__,
        nib.__version__,
    )


def paths():
    return {k: Path(v["path"]) for k, v in js(WORK / "paths.json").items()}


if __name__ == "__main__":
    inventory()
