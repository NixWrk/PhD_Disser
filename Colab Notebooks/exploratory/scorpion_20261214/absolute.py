"""Reproducible bounded comparison for the 19 November Scorpion series."""
import csv
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import numpy as np
from scipy.optimize import linprog
from limits import HERE, MATLAB, PROJECT, SHA, PROFILE, MATERIALS, anchor, bounds, classify, digest, read, require

BACK = HERE.parent / "back_measurement_20261123"
SRC = MATLAB / "output/exploratory/back_measurement_20261123/small_arrays"
OUT = MATLAB / "output/exploratory/scorpion_20261214"
KERNEL = MATLAB / "src/trkg4_lateral_cem_response.m"
DRIVER = MATLAB / "src/trkg4_scorpion_absolute_probe.m"
DATA = {
    "pulse_levels_20261119.csv": "5c0a9f18f442190dd537ac1c3f0c24b43fa3baebf1b13d56fa5024d907adf16d",
    "bin_intervals_20261119.csv": "840ecb11321f4fb7eb792bd72ea0531337683d0f167941094f37eae39515e0be",
    "small_arrays/tissue_fields.csv": "a5c993b8475d2c8d78e855444348bc2f541426471b082589e97f627b47942429",
    "ttrkg_transfer/arm_fields.csv": "dea6f8d2863a84070387864ec64e91b106bc7cf0b5567d92926a18d3f6c38d2a",
}
PEOPLE = ("U1", "U2")
POSES = ("seated", "lying")
RIGHT = ("R60", "R100", "R140", "R200")
FITS = ("arm",) + RIGHT
KEY = ("participant", "posture", "pair", "size_mm")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(name):
    path = BACK / name
    require(digest(path) == DATA[name], f"Unverified measurement or field table {name}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def inputs():
    # Used only with the approved 19 November exports. There is no fallback to another session.
    bins = source("bin_intervals_20261119.csv")
    keys = {tuple(r[k] for k in KEY) for r in bins}
    require(len(keys) == len(bins) == 25 and all(r["nominal_fs_hz"] == "1000" for r in bins), "BIN index")
    obs = {}
    for r in source("pulse_levels_20261119.csv"):
        key = tuple(r[k] for k in KEY)
        if r["window"] != "inspiration_candidate":
            continue
        require(key in keys and key not in obs and float(r["stop_s"])-float(r["start_s"]) == 8., "window")
        obs[key] = (float(r["ch1_median_Z_ohm"]), float(r["ch2_median_Z_ohm"]))
    require(len(obs) == 23 and np.all(np.array(list(obs.values())) > 0), "unexpected observations")
    fields = {}
    for name in list(DATA)[2:]:
        for r in source(name):
            if r["scenario"] != "gabriel100_proxy" or r["role"] != "primary":
                continue
            require(r["frequency_hz"] == "100000" and r["registry_sha256"] == SHA, "profile")
            lead = "arm" if "size_mm" not in r else {"back_right":"R","back_left":"L"}[r["placement"]]+r["size_mm"]
            entry = fields.setdefault((r["participant"], lead), {})
            require(r["tissue"] not in entry, "duplicate tissue")
            entry[r["tissue"]] = r
    require(len(fields) == 18, "expected 9 leads per person")
    for key, rows in list(fields.items()):
        rr = [rows[k] for k in MATERIALS]
        np.testing.assert_allclose([float(r["rho_ohm_m"]) for r in rr], anchor, rtol=1e-10)
        require(len({r["Z_ohm"] for r in rr}) == 1, "inconsistent Z")
        fields[key] = (float(rr[0]["Z_ohm"]), [float(r["J_logrho_ohm"]) for r in rr])
    return obs, fields


def fit(measured, z0, jac, mode):
    """Minimise worst relative residual in a first-order log-resistivity expansion."""
    measured, z0, jac = (np.asarray(v, dtype=float) for v in (measured,z0,jac))
    require(measured.ndim==1 and measured.size>0 and z0.shape==measured.shape and
            jac.shape==(measured.size,len(anchor)) and np.all(measured>0) and
            all(np.isfinite(v).all() for v in (measured,z0,jac)), "Invalid level or Jacobian")
    lo, hi = np.array(bounds(mode)).T
    limits = list(zip(np.log(lo/anchor), np.log(hi/anchor))) + [(0,None)]
    u = jac / measured[:,None]
    v = 1 - z0/measured
    A = np.column_stack((np.vstack((u,-u)), -np.ones(2*len(v))))
    result = linprog([0]*5+[1], A_ub=A, b_ub=np.r_[v,-v], bounds=limits, method="highs")
    require(result.success, result.message)
    rho = np.asarray(anchor)*np.exp(result.x[:5])
    require(np.all((rho >= lo-1e-10) & (rho <= hi+1e-10)), "infeasible minimax result")
    rho = np.clip(rho,lo,hi)  # roundoff only
    status, active = classify(rho, mode=mode, frequency_hz=100000, device="Scorpion")
    predicted = z0 + jac @ np.log(rho/anchor)
    np.testing.assert_allclose(max(abs(predicted/measured-1)), result.fun, atol=1e-8)
    return dict(rho=rho.tolist(), status=status, active=active, relative=result.fun)


def candidates(obs, fields):
    ans = {}
    for person in PEOPLE:
        for pose in POSES:
            pairs = np.array([obs[person, pose, "back_arm", k[1:]] for k in RIGHT])
            # All four measured arm levels constrain ONE predicted arm level per posture.
            zs, js = zip(*(fields[person,k] for k in RIGHT+("arm",)*4))
            for mode in ("primary","trend"):
                ans[person,pose,mode] = fit(pairs.T.ravel(),np.array(zs),np.array(js),mode)
    return ans

def make_plan():
    obs, fields = inputs()
    solutions = candidates(obs, fields)
    manifest = read(SRC / "fields/manifest.local.json")
    jobs = []
    for job in manifest["jobs"]:
        participant = job["participant"]
        family = job["family"]
        source_plan = read(job["source_plan"])
        plan = read(job["plan"])
        require(sha(job["source_plan"]) == job["source_plan_sha256"], "geometry plan")
        frac, = [f for f in source_plan["fraction_files"] if f["points"] == 4096]
        contacts = []
        plans = [job["plan"]]
        if family == "small":
            plans.insert(0,str(SRC / "arm_fields" / participant / "plan.local.json"))
        for path in plans:
            q = read(path)
            require(q["mesh_sha256"] == plan["mesh_sha256"] == source_plan["mesh_sha256"] and
                    q["shared_sha256"] == plan["shared_sha256"], "mesh/material identity")
            require(tuple(q["material_order"]) == MATERIALS and q["registry_sha256"] == SHA and
                    q["canonical_kernel_sha256"] == sha(KERNEL), "operator identity")
            passed = read(Path(q["work"])/"contact_qc.local.json")
            require(passed["passed"] and passed["plan_sha256"] == sha(path), "contact QC")
            contact_file = Path(q["work"])/"contacts.mat"
            contact_sha = sha(contact_file)
            for i,c in enumerate(q["contacts"]):
                require(c["roles"] == ["I+", "U+", "U-", "I-"], "port order")
                if family == "extended" and c["size_mm"] != 200:
                    continue
                lead = "arm" if c["id"] == "arm_arm_top_1x1_step100" else c["id"][0].upper()+str(c["size_mm"])
                z, js = fields[participant,lead]
                contacts.append(dict(lead=lead,path=str(contact_file),sha=contact_sha,
                    index=i+1,expected_z=z,expected_j=js,plan_sha=sha(path),centres=c["centres_lps_mm"]))
        require(len(contacts) == (7 if family=="small" else 2), "missing configuration")
        jobs.append(dict(participant=participant,contacts=contacts,mesh=plan["mesh_path"],
                         mesh_sha=plan["mesh_sha256"],shared=plan["shared_file"],
                         shared_sha=plan["shared_sha256"],frac=frac["path"],frac_sha=frac["sha256"],
                         seated=solutions[participant,"seated","primary"]["rho"],
                         lying=solutions[participant,"lying","primary"]["rho"]))
    return dict(work=str(OUT),kernel_sha=sha(KERNEL),code_sha=sha(DRIVER),reference=list(anchor),jobs=jobs,
                profile=PROFILE,registry_sha=SHA,method="scorpion_absolute_v1",inputs=DATA,
                upstream_sha=[sha(SRC/"fields/manifest.local.json"),sha(SRC/"arm_fields/manifest.local.json")])


def run():
    manifest = make_plan()
    OUT.mkdir(parents=True,exist_ok=True)
    file = OUT/"plan.local.json"
    if file.exists():
        require(read(file) == manifest, "New plan requires separate output")
    else:
        file.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    (OUT/"prefs").mkdir(exist_ok=True)
    (OUT/"tmp").mkdir(exist_ok=True)
    def quote(path):
        return "'"+str(path).replace("'", "''")+"'"
    cmd = f"addpath({quote(DRIVER.parent)});trkg4_scorpion_absolute_probe({quote(file)});"
    env = dict(os.environ,MATLAB_PREFDIR=str(OUT/"prefs"),TEMP=str(OUT/"tmp"),TMP=str(OUT/"tmp"))
    seq = len(list(OUT.glob("session_*.log")))+1
    subprocess.run([shutil.which("matlab"),"-wait","-logfile",str(OUT/f"session_{seq}.log"),
                    "-batch",cmd],cwd=PROJECT,check=True,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    else:
        print("Usage: python -B absolute.py run")
