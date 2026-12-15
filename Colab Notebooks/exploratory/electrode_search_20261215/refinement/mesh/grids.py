"""Series II. Read pinned L0 inputs. Prepare nested geometry without solving fields."""
import os
import sys
from pathlib import Path
import shutil

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
ES = HERE.parents[1]
OUT = HERE / "private"
sys.path.insert(0, str(ES / "series"))
import queue_ctl as queue
from queue_ctl import read, require, encode, write
import experiment as series
from experiment import pinned, sha
import nested as base
from nested import core, volumes, boundary_identity, refine_screened, select_parents
import numpy as np
from scipy.io import savemat, loadmat
import psutil

LEVELS = (("U1", 1), ("U2", 1), ("U1", 2), ("U2", 2))
RADII = {1: (9., 6.), 2: (5., 4.)}


def room(root):
    if psutil.virtual_memory().available <= 25 * 2**30:
        return "memory"
    if shutil.disk_usage(root).free < 10 * 2**30:
        return "disk"
    return ""


def folder(s, level):
    require((s, level) in LEVELS, "unexpected level")
    return OUT / f"{s}_L{level}"


def sources(s):
    manifest = pinned(series.DATA / "manifest_CT.json", series.ARCHIVE)
    filename = s + "_contacts.json"
    contacts_sha = manifest["products"][filename]
    record = pinned(series.DATA / filename, contacts_sha)
    ref = record["contacts_source"]
    require(record["participant"] == s and record["units"] == "LPS mm, mm2", "reference")
    jobs = pinned(base.WORK / "zones.local.json", series.ZONES)["jobs"]
    job, = [j for j in jobs if j["subject"] == s]
    passport = Path(job["mesh"]).with_name("preparation.local.json")
    prep = pinned(passport, ref["preparation"])
    name = prep["subject_alias"]
    require(passport.parent == base.SAVED / name / "materials", "subject directory")
    placement = base.check_reference(name, ref["source_lps_mm"], ref["arm_lps_mm"], ref["roles"])
    info = pinned(base.WORK / (s + "_L0") / "pads.json", series.FROZEN[s])
    require(info["job"] == job and job["placement"] == placement == ref["placement_sha256"], "L0")
    require(info["mesh_sha"] == ref["mesh.mat"] == job["mesh_sha"], "L0 geometry")
    cfg = prep["configuration"]
    require(cfg["subject_alias"] == name and prep["sources"][cfg["inputs"]["ct"]] == ref["ct"], "CT")
    rules = cfg["materials"]
    require(rules["points"] == list(core.POINTS) and rules["seed"] == core.SEED and
            list(core.MATERIALS) == rules["order"] and list(core.PRIORITY) == rules["priority"], "CT rule")
    for key in ("mesh", "frac", "frac_low", "zones"):
        require(sha(job[key]) == job[key + "_sha"], key)
        if key != "zones":
            require(prep["products"][Path(job[key]).name] == job[key + "_sha"], "material origin")
    leads = {}
    for code in series.CODES:
        rows = record["leads"][code]
        require([r["role"] for r in rows] == series.ROLES, "polarity")
        if s == "U1" and code == "T3":
            require([r["cut"] for r in rows] == [True, False, False, True], "cut")
            continue
        require(all(r["status"] == "geometry_ok" and not r["cut"] for r in rows), "review")
        xyz = np.asarray(ref["arm_lps_mm"] if code == "A" else [r["model"] for r in rows])
        require(xyz.shape == (4, 3) and np.isfinite(xyz).all(), "centres")
        if code.startswith("T"):
            i = 4 * (int(code[1:]) - 2)
            np.testing.assert_array_equal(xyz, ref["reference_closest_mm"][i:i+4])
        leads[code] = xyz
    return job, prep, leads, contacts_sha


def matfile(path, arrays):
    with path.open("wb") as stream:
        savemat(stream, arrays)
        stream.seek(0)
        stream.write(b"MATLAB 5.0 MAT-file, ES series II nested mesh".ljust(116))
        stream.flush()
        os.fsync(stream.fileno())


def publish(src, dest):
    if dest.exists():
        require(sha(src) == sha(dest), "conflicting file " + dest.name)
        return
    src.rename(dest)


def verify(s, level, info):
    job, prep, guides, contacts_sha = sources(s)
    root = folder(s, level)
    prior = job["mesh_sha"] if level == 1 else read(folder(s, 1) / "ready.json")["sha"]
    require(info["level"] == level and info["subject"] == s and info["contacts_sha"] == contacts_sha
            and info["previous_sha"] == prior and info["parent_sha"] == job["mesh_sha"]
            and info["placement"] == job["placement"] and info["leads"] == list(guides)
            and info["quality"]["passed"] and info["quality"]["all_positive"]
            and info["surface"]["passed"] and info["root_surface"]["passed"]
            and info["sha"] == sha(root / "mesh.mat"), "mesh checkpoint")
    require(read(root / "ready.json") == info, "ready mismatch")


def check_volumes(x, e, child_vol, ids):
    v = volumes(x, e)
    require(min(v.min(), child_vol.min()) > 0, "nonpositive volume")
    require(ids.min() == 0 and ids.max() == len(e)-1 and np.all(ids[1:] >= ids[:-1]), "lineage")
    sums = np.bincount(ids, weights=child_vol, minlength=len(e))
    np.testing.assert_allclose(sums, v, rtol=1e-10, atol=1e-10)
    require(np.all(sums > 0), "missing parent")
    return float(np.max(np.abs(sums/v - 1)))


def build(task, work, tick):
    s, level = task["subject"], task["level"]
    target = folder(s, level)
    target.mkdir(exist_ok=True)
    ready = target / "ready.json"
    if ready.is_file():
        prior = read(ready)
        verify(s, level, prior)
        return prior
    job, prep, leads, contacts_sha = sources(s)
    cfg = prep["configuration"]
    for path in [cfg["inputs"]["ct"], *cfg["inputs"]["masks"].values()]:
        require(sha(path) == prep["sources"][path], "CT or mask")
    root = loadmat(job["mesh"])
    x0, e0, b0 = root["nodes_mm"], root["elems"] - 1, root["boundary"] - 1
    prev_sha = job["mesh_sha"]
    if level == 1:
        x, e, b = x0, e0, b0
    else:
        prev = folder(s, 1)
        marker = read(prev / "ready.json")
        verify(s, 1, marker)
        prev_sha = marker["sha"]
        old = loadmat(prev / "mesh.mat")
        x, e, b = old["nodes_mm"], old["elems"] - 1, old["boundary"] - 1
    rt, ra = RADII[level]
    selected = np.zeros(len(e), bool)
    counts = {}
    for key, centres in leads.items():
        hit = select_parents(x, e, centres, ra if key == "A" else rt)
        counts[key] = int(hit.sum())
        selected |= hit
    print(target.name, "selected", int(selected.sum()), counts, flush=True)
    result, qc, _, hist = refine_screened(x, e, b, selected, work, 1200000,
                                          promotion_rounds=12, max_promoted=10000)
    xx, ee, bb, ep, bp = result[:5]
    require(np.array_equal(xx[:len(x)], x) and np.array_equal(xx[:len(x0)], x0), "vertices")
    shape = boundary_identity(x, b, xx, bb, bp)
    v = volumes(xx, ee)
    rel = check_volumes(x, e, v, ep)
    if level == 1:
        parent, face_id, coarse, root_err = ep, bp, shape, rel
    else:
        parent = old["parent"].ravel()[ep] - 1
        face_id = old["face_id"].ravel()[bp] - 1
        coarse = boundary_identity(x0, b0, xx, bb, face_id)
        root_err = check_volumes(x0, e0, v, parent)
    changed = np.flatnonzero(np.any(ee != e0[parent], axis=1))
    print(target.name, "nodes", len(xx), "CT remap", len(changed), flush=True)
    ct, hu, masks, labels, _ = core.load_inputs(cfg)
    del hu, masks
    frac, _, meta = core.integrate_materials(xx, ee[changed], labels, ct.affine)
    zone = loadmat(job["zones"], variable_names=["zone"])["zone"].ravel()
    on_arm = np.isin(zone[parent[changed]], [1, 2, 3])
    for q, f in frac.items():
        require(np.all(f[on_arm, 0] == 1) and np.all(f*q == np.rint(f*q)), "CT partition")
    arrays = dict(nodes_mm=xx, elems=ee+1, boundary=bb+1, parent=parent+1, face_id=face_id+1,
                  changed=changed+1, frac=frac[4096], low=frac[1024],
                  immediate_parent=ep+1, immediate_face=bp+1)
    path = work / "mesh.mat"
    matfile(path, arrays)
    back = loadmat(path)
    for k, a in arrays.items():
        require(np.array_equal(back[k], np.atleast_2d(a)), "readback " + k)
    info = dict(sha=sha(path), nodes=len(xx), elements=len(ee), changed=len(changed),
                r_chest_mm=rt, r_arms_mm=ra, quality=qc, surface=shape, attempts=len(hist),
                parent_sha=job["mesh_sha"], placement=job["placement"],
                soft_rois="inherit labels, remap CT fractions", level=level,
                subject=s, contacts_sha=contacts_sha, leads=list(leads), selected=counts,
                selected_union=int(selected.sum()), previous_sha=prev_sha, root_surface=coarse,
                parent_volume_rel=rel, root_volume_rel=root_err, integration=meta,
                flags={k: "posterior_contour" for k in ("R100", "R200")} if s == "U2" else {},
                prep_sha=job["frac_sha"], code_sha=sha(__file__))
    publish(path, target / "mesh.mat")
    require(sha(target / "mesh.mat") == info["sha"], "mesh digest")
    write(ready, encode(info))
    print(target.name, "READY", len(xx), len(ee), qc["minimum_volume_mm3"], flush=True)
    return info


def accept(task, payload):
    verify(task["subject"], task["level"], payload)


def main():
    tasks = [dict(id=folder(s, l).name, subject=s, level=l,
                  after=[] if l == 1 else [folder(s, 1).name]) for s, l in LEVELS]
    plan = dict(tasks=tasks, code=sha(__file__), contacts=series.ARCHIVE, zones=series.ZONES)
    out, state = queue.execute(OUT / "queue_mesh", plan, build, accept, resource=room)
    print(state, flush=True)
    for k, v in state.items():
        if v == "rejected":
            print(k, read(out / k / "rejected.json"), flush=True)
    require(all(v == "ok" for v in state.values()), "incomplete meshes")


if __name__ == "__main__":
    main()
