"""Geometry sources for ES2.3. All writes stay in this package."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
ES = HERE.parents[1]
OUT = HERE / "private"
MESH = HERE.parent / "mesh" / "private"
sys.dont_write_bytecode = True
os.environ["MPLCONFIGDIR"] = str(OUT / "mpl")
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(ES / "series"))

import numpy as np
from scipy.io import loadmat
import experiment as ex
from queue_ctl import read, require, encode, digest, write
from landmarks import check_reference
from sheets import read_plans, back_points
from arm_transfer import compare
from contacts import check_sessions
from pads import ZC, AREA, disk
from experiment import sha, pinned

STATUS = "exploratory_hypothesis_not_validated"
SAVED = {"U1": "e1f533d3aea2443250fbc76417027ea80d45fd8f50882ecc614b6e4410f545e9",
         "U2": "ba7b68539b53b4c8d536dcb977a6a8d5e8d1d087f397a63775d8e3ada0bf9915"}
PINS = {
    ES / "series/experiment.py": "4bc5a79c0972d13c1c070e830d2c1e9fc64c833f1f1b858c3e20333c6d87de38",
    ES / "series/queue_ctl.py": "fe222937fac1ae1bba38e0dd6a4db5a1e1c5b24786f919f2c76e564d77523a6d",
    ES / "series/contact_set.m": "e3cabd6e9bf38be0f8891448ff925f2b2fcca55edfb27d04b69c47b38cf8c375",
    ES / "paired/arm_faces.m": "7eca7c3a0bcb7552fdd70ebf978bb6461043a33801be35493e3d8de34f96fc52",
    ex.KERNEL.parent / "trkg4_cem_contact_matrix.m": "ea140968f9ca932136838f4d8162b137044d505f4b4dba70bffc92bf612536db",
}


def codes(s):
    require(s in SAVED, "subject")
    return [k for k in ex.CODES if (s, k) != ("U1", "T3")]


def caution(s, code):
    return "posterior_contour" if s == "U2" and code.startswith("R") else ""


def reference(s):
    """Match the shown CT, nominal centres, polarity, active arm faces and saved L0 support."""
    for path, ref in PINS.items():
        require(sha(path) == ref, path.name + " pin")
    require(ZC == .01 and ex.ROLES == ["I+", "V+", "V−", "I−"], "contact convention")
    manifest = pinned(ex.DATA / "manifest_CT.json", ex.ARCHIVE)
    for name in ("paired/pads.py", "geometry/landmarks.py", "placements/arm_transfer.py",
                 "placements/sheets.py", "placements/contacts.py", "placements/surface_check.py",
                 "geometry/prepare_view.py", "paired/run.py"):
        require(sha(ES / name) == manifest["source"][name], name + " pin")

    def get(label):
        name = f"{s}_{label}.json"
        return pinned(ex.DATA / name, manifest["products"][name])

    ref, shown, arm = get("contacts"), get("shown"), get("arm_transfer")
    src = ref["contacts_source"]
    require(ref["participant"] == shown["participant"] == arm["participant"] == s
            and ref["status"] == STATUS and shown["roles"] == ex.ROLES
            and shown["ct"] == src["ct"] and check_sessions() == ref["sessions_sha256"], "CT/session")
    name, plans, hashes = read_plans(s)
    require(hashes == ref["posterior"] == shown["posterior"], "posterior provenance")
    placement = check_reference(name, src["source_lps_mm"], src["arm_lps_mm"], src["roles"])
    info = pinned(ex.WORK / f"{s}_L0/pads.json", ex.FROZEN[s])
    job = info["job"]
    require(info["subject"] == s and info["level"] == 0 and
            placement == job["placement"] == shown["placement"] == src["placement_sha256"]
            and ref["pads_sha256"] == info["pads_sha"], "L0 identity")
    require(compare(s, ref) == arm, "input and reconstructed arm contacts")
    require(sha(ex.WORK / f"{s}_L0/outlines.local.json") == ref["reference_outlines_sha256"],
            "L0 outlines")
    meta = pinned(Path(job["mesh"]).parent / "contacts.local.json", src["contacts.local.json"])
    trial, = [v for v in meta["scenarios"] if v["id"] == "L60_TT1x1_ttrkg"]
    i, j = trial["drive_groups"]
    v, w = trial["measure_groups"]
    require([i, v, w, j] == job["groups"][:4] and
            [trial["groups"][key] for key in [i, v, w, j]] == [[k] for k in src["arm_ids"]],
            "arm polarity")
    for code in ex.CODES:
        entries = ref["leads"][code]
        require([q["role"] for q in entries] == ex.ROLES, "polarity " + code)
        raw = np.array([q["raw"] for q in entries])
        if code.startswith("T"):
            np.testing.assert_array_equal(raw, np.array(src["source_lps_mm"]).reshape(6,4,3)[int(code[1])-2])
        elif code.startswith("R"):
            plan = plans["small" if code == "R100" else "extended"]
            np.testing.assert_array_equal(raw, back_points(plan, "right", int(code[1:])))
        else:
            np.testing.assert_array_equal(raw, [q["reconstructed"] for q in arm["items"]])
            require(np.all(raw[:2,0] < 0) and np.all(raw[2:,0] > 0), "arm sides")
            for side in (raw[:2], raw[2:]):
                np.testing.assert_allclose(side[1]-side[0], [100.,0,0], atol=1e-8, rtol=0)
        if code in shown["source_lps_mm"]:
            np.testing.assert_array_equal(raw, shown["source_lps_mm"][code])
        if code not in codes(s):
            require([q["cut"] for q in entries] == [True,False,False,True], "U1 cut status")
        else:
            require(all(q["status"] == "geometry_ok" and not q["cut"] for q in entries),
                    "unreviewed contact")
    # experiment.prepare writes only to the caller's cache. Never use series/private for writes.
    files, checks = ex.prepare(s, OUT / "baseline")
    saved = ex.HERE / "private/input" / f"{s}_{SAVED[s]}.mat"
    require(sha(saved) == files["support"]["sha"] == SAVED[s] and len(checks) == 4*len(codes(s)),
            "series I saved support")
    pads = loadmat(info["pads"], variable_names=["zc", "face1", "face2", "face3", "face4"])
    require(pads["zc"].item() == ZC, "L0 zc")
    zones = loadmat(job["zones"], variable_names=[f"face{k}" for k in range(1,5)])
    for key in ("face1", "face2", "face3", "face4"):
        np.testing.assert_array_equal(pads[key], zones[key])
    return dict(subject=s, info=info, ref=ref, arm=arm, pads=pads, support=loadmat(saved),
                mesh=loadmat(job["mesh"], variable_names=["nodes_mm", "boundary"]))


def verify_mesh_header(header, s, level, ref):
    require(level in (1,2) and header["level"] == level and header["subject"] == s,
            "mesh subject/level")
    require(header["parent_sha"] == ref["mesh_sha"] and header["placement"] == ref["placement"],
            "mesh parent or placement")
    require(header["contacts_sha"] == sha(ex.DATA / f"{s}_contacts.json")
            and header["leads"] == codes(s) and
            header["flags"] == {c:caution(s,c) for c in codes(s) if caution(s,c)}, "mesh leads")
    require(header["quality"]["passed"] and header["quality"]["all_positive"]
            and header["surface"]["passed"] and header["root_surface"]["passed"]
            and set(header["selected"]) == set(codes(s)) and min(header["selected"].values()) > 0,
            "mesh QC")


def mesh_for(base, level):
    s, info, m0 = base["subject"], base["info"], base["mesh"]
    if level == 0:
        return m0, info["mesh_sha"], None
    d = MESH / f"{s}_L{level}"
    header = read(d / "ready.json")
    verify_mesh_header(header, s, level, info)
    if level == 2:
        prev = MESH / f"{s}_L1"
        require(header["previous_sha"] == read(prev / "ready.json")["sha"] == sha(prev / "mesh.mat"),
                "L1 parent")
    else:
        require(header["previous_sha"] == info["mesh_sha"], "L0 parent")
    path = d / "mesh.mat"
    require(sha(path) == header["sha"], "mesh SHA")
    m = loadmat(path, variable_names=["nodes_mm", "boundary", "face_id"])
    n0 = len(m0["nodes_mm"])
    require(header["nodes"] == len(m["nodes_mm"]) > n0, "mesh nodes")
    np.testing.assert_array_equal(m["nodes_mm"][:n0], m0["nodes_mm"])
    require(sha(path) == header["sha"] and read(d / "ready.json") == header, "mesh changed")
    return m, header["sha"], sha(d / "ready.json")
