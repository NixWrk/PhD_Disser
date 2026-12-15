"""Read the pinned geometric subset only. No imports from run/inputs.py (side effects)."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
H = HERE.parent
NB = H.parents[1]
C = H / "cardiac"
RUN = H / "run"
S = H.parent / "electrode_search_20261215" / "series"
X = H / "exchange"
PRIVATE = HERE / "private"
REDUCED = NB / "cardiac_4d_segmentation" / "heart_reduced_geometry.py"
PINS = {
    C / "SHA256SUMS.txt": "affc9cc5b8853df97d139f5f48070a074e52d455fabe8c5f110e0f9743d9ab52",
    RUN / "SHA256SUMS.txt": "5b2f4d82b73c51c022cc5c6154ee017cd20213b9d4040552862da561ae4a5fbb",
    S / "queue_ctl.py": "fe222937fac1ae1bba38e0dd6a4db5a1e1c5b24786f919f2c76e564d77523a6d",
    S / "design.csv": "4f56e4125baee339a6432bc8b5f78428d4136761e4c84cbd6961b80d7af0f36e",
    REDUCED: "a9a4417d653011104bce44a35ca89ec5efc0a84b17004d639b6d4d0eb41cfd16",
    X / "composition.csv": "3ad43d18d8c97c8625a5e068f54bd78b06ba8174740a9dc23627ee65e52c8899",
    X / "paths.csv": "63cd0e84d9fcdacbccc78362841a4df97b8eca5ca1198fcd66eb0a26c9a753f1",
}
SOURCE_MAP = "ea181fc745449600e07c575edc93caa150825d9f3895dd51ed6ea7be792aa457"
BODY = "bd2cf00857e00e24a090516cbe6e962cb2afe712f6823380db3bf31931678ed1"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned():
    for path, digest in PINS.items():
        check(sha(path) == digest, "Changed source: " + path.name)
    files = dict(PINS)
    for folder, names in [
        (C, "phases.py agreement.py motion.py occupancy.py motion.csv phases.csv exact.csv shape_changes.csv"),
        (RUN, "inputs.json transitions.csv geometry.py coverage.csv"),
    ]:
        manifest = {n: d for d, n in (s.split() for s in
                    (folder / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines())}
        for name in names.split():
            check(sha(folder / name) == manifest[name], "Changed dependency: " + name)
            files[folder / name] = manifest[name]
    return {str(p.relative_to(NB).as_posix()): d for p, d in files.items()}


DEPENDENCIES = pinned()
sys.path[:0] = [str(C), str(S)]
import queue_ctl as queue
import phases as ph
import motion
import numpy as np
import scipy
import nibabel as nib

check(Path(queue.__file__).resolve() == S / "queue_ctl.py" and
      Path(ph.__file__).resolve() == C / "phases.py" and
      Path(motion.__file__).resolve() == C / "motion.py", "Ambiguous imports")
RR = {1: (14, 23, 33, 43, 53, 62, 72, 82, 92), 2: (1, 11, 21)}
STATUS = ph.STATUS


def inputs():
    """Private locators never become data identities. No signal or session is opened."""
    index = ph.js(C / "private" / "sources.json")
    pins = ph.js(RUN / "inputs.json")
    digests = {k: row["sha256"] for k, row in index.items()}
    check(queue.digest(queue.encode(digests)) == SOURCE_MAP, "Cardiac manifest changed")
    loc = ph.js(NB / ".notebook-runs" / H.name / "paths.json")
    paths = {k: Path(v["path"]) for k, v in index.items()}
    for key in ["lung", "bone", "heart", "fat", "inventory"]:
        paths[key] = Path(loc[key]["path"])
        digests[key] = pins[key]
    paths["body"] = paths["heart"].with_name("computational_body_mask.nii.gz")
    digests["body"] = BODY
    for key, path in paths.items():
        check(path.is_absolute() and path.drive == HERE.drive, "Local source required: " + key)
        check(sha(path) == digests[key], "Invalid source: " + key)
    inv = ph.js(paths["inventory"])
    check(inv["order"] == ["soft_background", "lung", "bone", "heart", "fat"] and
          inv["priority"] == ["lung", "bone", "heart", "fat", "background"], "Material order")
    for i in range(12):
        for key, ref in [("H", "H"), ("v1_LV", "old"), ("v2_LV", "LV")]:
            check(digests[key + str(i)] == pins[ref + str(i)], "SKT1 cross-check")
    times = ph.timeline(paths)
    for rr in RR:
        check(tuple(t["pct"] for t, _, _ in times if t["rr"] == rr) == RR[rr], "Phase order")
    ph.compare_prior([{**r, "rr": int(r["rr"]), "pct": int(r["pct"]),
                       "LV_ml": float(r["LV_ml"]), "H_ml": float(r["H_ml"])}
                      for r in ph.read(C / "phases.csv")])
    return paths, digests, times


def placements():
    rows = [r for r in ph.read(S / "design.csv") if r["subject"] == "U1" and r["mode"] == "base"]
    result = {}
    for row in rows:
        leads = row["leads"].split("+")
        if "T3" in leads:
            check(row["exclusion"] == "CT_cut", "U1 T3")
            continue
        check(not row["exclusion"] and set(leads) <= {"A", "T4", "R100", "R200"}
              and row["id"] == "U1_" + "_".join(leads), "Unapproved lead")
        result[row["id"]] = dict(leads=leads, shift_mm=0,
            caution="posterior_contour" if any(k.startswith("R") for k in leads) else "",
            simultaneous_record_assumed=False)
    check(len(result) == 11 and len(rows) == 20, "Design mismatch")
    return result


def metadata(digests):
    return dict(status=STATUS, subject="U1", study="IV", role="geometry_only",
        electrical=False, signal_inputs=[], future_device="Scorpion", frequency_hz=100000,
        sources=digests, dependencies=DEPENDENCIES, placements=placements(),
        code={s: sha(HERE / s) for s in ("inputs_iv.py", "models.py", "prepare.py", "sample_iv.py")},
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, nibabel=nib.__version__, psutil=queue.psutil.__version__))
