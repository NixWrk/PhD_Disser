"""U1 geometry preparation, serial MATLAB launch, and export. See volume_method.md."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VTK_SMP_MAX_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
import numpy as np
from scipy.io import loadmat, savemat
from scipy.stats import qmc
import nibabel as nib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIPE = ROOT / "MATLAB_TRKG4_real_subjects"
WORK = PIPE / "output/exploratory/posterior_lv_20261209/volume"
OLD = PIPE / "output/exploratory/back_measurement_20261123"
STUDY = HERE.parent / "back_measurement_20261123"
PAIRS = STUDY / "inspiration_rho/model_families/array_pairs/fem_pairs.csv"
GEOM = ROOT / "Colab Notebooks/Отчёт_ГПХ_РНЦХ/pulmovista_check_20261028/local/stl_materials_v1.local.json"
sys.path.insert(0, str(PIPE / "tools"))
import heart_stl_approximation as stl
from heart_stl_tetrahedra import _signed_distance
FACTORS = [.95, .975, 1., 1.025, 1.05]
NAMES = ["soft", "lung", "bone", "heart", "fat"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source():
    return next(j for j in read(OLD / "ttrkg_transfer/spatial_control/manifest.local.json")["jobs"]
                if j["participant"] == "U1")


def sets():
    with PAIRS.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["participant"] == "U1" and
                r["model"] == "pure_fem_separate_q" and
                [r["train_a_mm"],r["train_b_mm"],r["heldout_mm"]] == ["140","200","100"]]
    assert len(rows) == 2 and {r["posture"] for r in rows} == {"seated","lying"}
    output = []
    for r in sorted(rows, key=lambda x:x["posture"], reverse=True):
        rho = [float(r["rho_"+k+"_ohm_m"]) for k in NAMES]
        for tag, lung in [("ref",rho[1]),("r0",float(r["stage1_lung_reference_ohm_m"])),("alt",12.)]:
            rr = rho.copy()
            rr[1] = lung
            output.append(dict(set_id=r["posture"]+"_"+tag, posture=r["posture"],rho=rr,
                               parent_sha256=r["solve_100_sha256"], source=str(PAIRS)))
    return output


def load_classifier(triangles, centre):
    # MSVC toolchain from its vendor environment. Outputs and compiler scratch stay private.
    src = HERE / "volume_stl.cpp"
    dll = WORK / ("parity_"+sha(src)[:12]+".dll")
    if not dll.is_file():
        vs = sorted(Path("C:/Program Files/Microsoft Visual Studio").glob("*/Community/VC/Auxiliary/Build/vcvars64.bat"))[-1]
        env = dict(os.environ, TMP=str(WORK), TEMP=str(WORK))
        command = f'call "{vs}" > nul && cl /nologo /O2 /EHsc /LD "{src}" /link /OUT:"{dll}"'
        subprocess.run(command, shell=True, cwd=WORK, env=env, check=True)
    lib = ctypes.CDLL(str(dll))
    fp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    bp = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    lib.build.argtypes = [fp, ctypes.c_int]
    lib.build.restype = lib.classify.restype = None
    lib.classify.argtypes = [fp,ctypes.c_int,fp,ctypes.c_double,bp]
    lib.build(np.ascontiguousarray(triangles),len(triangles))
    def inside(points, factor):
        points = np.ascontiguousarray(points).reshape(-1,3)
        result = np.empty(len(points), np.uint8)
        lib.classify(points,len(points),centre,factor**(-1/3),result)
        return result.view(bool)
    return inside


def prepare():
    WORK.mkdir(exist_ok=True, parents=True)
    j = source()
    paths = {k:Path(j["paths"][k]) for k in ("mesh","shared","fractions","arm_plan","arm_contacts",
                                              "arm_baseline","posterior_contacts","posterior_plan","posterior_baseline")}
    hashes = {k:sha(p) for k,p in paths.items()}
    assert all(v == j["hashes"][k] for k,v in hashes.items())
    ap = read(paths["arm_plan"])
    assert ap["material_order"] == ["soft_background",*NAMES[1:]]
    gp = read(GEOM)
    cand = read(gp["candidates_file"])["STL"]
    assert cand["source_sha256"] == gp["stl_sha256"] == stl.EXPECTED_SHA
    surface = stl._surface_cache(*stl._source_key(cand))
    centre = np.asarray(cand["center_mm"])
    np.testing.assert_allclose(centre,surface.center_mass,atol=1e-8,rtol=0)
    np.testing.assert_allclose(surface.volume,cand["volume_mm3"],rtol=1e-12)
    masks = read(ap["configuration_path"])["inputs"]["masks"]
    assert all(Path(masks[k]) == Path(gp["mask_paths"][k]) for k in masks)
    inputs = {str(p):sha(p) for p in [GEOM,gp["candidates_file"],cand["source_stl"],*masks.values(),
              ap["configuration_path"],PAIRS,HERE/"volume_stl.cpp",PIPE/"src/trkg4_lateral_cem_response.m"]}
    kernel_hash = inputs[str(PIPE/"src/trkg4_lateral_cem_response.m")]
    assert kernel_hash == read(paths["arm_baseline"])["canonical_kernel_sha256"]
    p = read(paths["mesh"].parent/"plan.local.json")
    fractions = {}
    for ref in p["fraction_files"]:
        assert ref["sha256"] == sha(ref["path"])
        fractions[ref["points"]] = loadmat(ref["path"],variable_names=["fractions"])["fractions"]
        inputs[ref["path"]] = ref["sha256"]
    mesh = loadmat(paths["mesh"],variable_names=["nodes_mm","elems"])
    nodes, tets = mesh["nodes_mm"], mesh["elems"]-1
    inside = load_classifier(surface.triangles, centre)
    max_move = max(abs(f**(1/3)-1) for f in FACTORS)*np.linalg.norm(surface.vertices-centre,axis=1).max()
    # The conservative bound encloses every intermediate scaled triangle.
    # Original heart voxels are included even if they extend beyond the STL.
    needed, states = [], []
    total_ml = np.zeros((2,5))
    for start in range(0,len(tets),32768):
        end = min(start+32768,len(tets))
        verts = nodes[tets[start:end]]
        vol = np.linalg.det(verts[:,1:] - verts[:,:1])/6000
        assert vol.min()>0
        for ai,q in enumerate([1024,4096]):
            total_ml[ai] += vol @ fractions[q][start:end]
        box = (verts.max(1)>=surface.bounds[0]-max_move).all(1)&(verts.min(1)<=surface.bounds[1]+max_move).all(1)
        ids = np.flatnonzero(box | (fractions[4096][start:end,3]>0))
        if not len(ids): continue
        vv = verts[ids]
        mid = vv.mean(1)
        radius = np.linalg.norm(vv-mid[:,None],axis=2).max(1)
        distance = _signed_distance(cand,mid)
        assert np.isfinite(distance).all()
        state = np.where(distance>radius+max_move+1e-6,-1,np.where(distance < -radius-max_move-1e-6,1,0))
        old = fractions[4096][start+ids,3]
        use = ~(((state==1)&(old==1))|((state==-1)&(old==0)))
        needed.extend(start+ids[use]);states.extend(state[use])
    ids, states = np.array(needed), np.array(states)
    vv = nodes[tets[ids]]
    vol = np.linalg.det(vv[:,1:]-vv[:,:1])/6000
    print("Selected",len(ids),"of",len(tets),"prior heart ml",total_ml[:,3],flush=True)
    rng = np.random.default_rng(20261209)
    probes = np.vstack([rng.uniform(surface.bounds[0],surface.bounds[1],(12000,3)),
                        surface.triangles_center[::11]+rng.normal(0,.1,(len(surface.triangles_center[::11]),3))])
    for f in FACTORS:
        ref = stl.contains_points(dict(cand,scale=f**(1/3)),probes)
        mismatches = int(np.count_nonzero(ref!=inside(probes,f)))
        assert mismatches==0, (f,mismatches)
    foreground = {}
    affine = None
    for name in ("fat","heart","bone","lung"):
        im = nib.load(masks[name])
        if affine is None: affine=im.affine
        assert np.array_equal(affine,im.affine) and im.header.get_xyzt_units()[0]=="mm"
        foreground[name] = np.asarray(im.dataobj)>0
    background = np.zeros_like(foreground["heart"],dtype=np.uint8)
    for name,label in [("fat",4),("bone",2),("lung",1)]:
        background[foreground[name]]=label
    old_heart = foreground["heart"]; del foreground
    transform = np.linalg.inv(affine) @ np.diag([-1.,-1.,1.,1.])
    cuts = np.sort(qmc.Sobol(3,scramble=True,seed=20261008).random_base2(12),axis=1)
    bary = np.diff(np.c_[np.zeros(4096),cuts,np.ones(4096)],axis=1)
    delta={q:np.zeros((len(ids),5,len(FACTORS))) for q in (1024,4096)}
    old_error=0.
    started=time.perf_counter()
    for start in range(0,len(ids),64):
        sl=slice(start,min(start+64,len(ids)))
        points=bary @ vv[sl]
        vox=nib.affines.apply_affine(transform,points)
        ijk=np.floor(vox+.5).astype(np.int32)
        assert ((ijk>=0)&(ijk<np.array(background.shape))).all()
        ind=tuple(np.moveaxis(ijk,-1,0))
        bg=background[ind]
        old_labels=np.where(old_heart[ind] & ~np.isin(bg,[1,2]),3,bg)
        for q in delta:
            old_sample=np.stack([(old_labels[:,:q]==k).mean(1) for k in range(5)],axis=1)
            old_error=max(old_error,float(np.max(abs(old_sample-fractions[q][ids[sl]]))))
        for fi,f in enumerate(FACTORS):
            hit=np.broadcast_to(states[sl,None]==1,bg.shape).copy()
            uncertain=states[sl]==0
            hit[uncertain]=inside(points[uncertain],f).reshape(int(uncertain.sum()),4096)
            lab=np.where(hit,3,bg)
            for q in delta:
                frac=np.stack([(lab[:,:q]==k).mean(1) for k in range(5)],axis=1)
                delta[q][sl,:,fi]=frac-fractions[q][ids[sl]]
        if start%4096==0:
            print("Quadrature",start,len(ids),round(time.perf_counter()-started,1),flush=True)
    # P1 element matrices in metres, same SI conductance convention as EIDORS.
    edge=(vv[:,1:]-vv[:,:1])*1e-3
    grad=np.linalg.inv(edge).transpose(0,2,1)
    grad=np.concatenate([-grad.sum(1,keepdims=True),grad],axis=1)
    local=(vol*1e-6)[:,None,None]*(grad @ grad.transpose(0,2,1))
    geom_file=WORK/"geometry.local.mat"
    savemat(geom_file,dict(elem=tets[ids]+1,local=local,d1024=delta[1024],d4096=delta[4096]),do_compression=True)
    v={str(q):(total_ml[ai,:,None]+np.einsum("e,ekf->kf",vol,delta[q])).T.tolist()
       for ai,q in enumerate([1024,4096])}
    assert all(np.max(abs(np.asarray(v[str(q)])[:,3]/(surface.volume/1000*np.array(FACTORS))-1))<.005 for q in delta)
    assert old_error < 1e-12, ("old voxel replay discrepancy",old_error)
    m=dict(root=str(ROOT),work=str(WORK),paths={k:str(v) for k,v in paths.items()},hashes=hashes,
           input_hashes=inputs,material_order=ap["material_order"],sets=sets(),factors=FACTORS,
           v0_ml=surface.volume/1000,centre_lps_mm=centre.tolist(),represented_ml=v,prior_volumes_ml=total_ml.tolist(),
           selected=len(ids),baseline_voxel_max_fraction_error=old_error,parity_probes_per_scale=len(probes),
           geometry_file=str(geom_file),geometry_sha256=sha(geom_file),kernel_sha256=kernel_hash,
           seed=20261008,geometry_python_sha256=sha(__file__),original_plan_sha256=j["original_plan_sha256"])
    write(WORK/"plan.local.json",m)
    print("Geometry ready",v["4096"],flush=True)


def launch(plan):
    m=read(plan)
    assert sha(m["geometry_file"])==m["geometry_sha256"]
    for k,path in m["paths"].items():
        assert sha(path)==m["hashes"][k]
    for path,digest in m["input_hashes"].items():
        assert sha(path)==digest
    import psutil
    print("Available GiB",round(psutil.virtual_memory().available/2**30,2),flush=True)
    if psutil.virtual_memory().available < 12*2**30:
        raise RuntimeError("Less than 12 GiB free before launch")
    for folder in ("prefs","temp"): (WORK/folder).mkdir(exist_ok=True)
    env=dict(os.environ,MATLAB_PREFDIR=str(WORK/"prefs"),TMP=str(WORK/"temp"),TEMP=str(WORK/"temp"))
    q=lambda p:"'"+str(p).replace("'","''")+"'"
    cmd=f"addpath({q(HERE)});volume_fem({q(plan)});"
    stamp=time.strftime("%Y%m%d_%H%M%S")
    with (WORK/f"launch_{stamp}.log").open("w") as log:
        proc=subprocess.Popen([shutil.which("matlab"),"-wait","-logfile",str(WORK/f"matlab_{stamp}.log"),
                               "-batch",cmd],cwd=WORK,env=env,stdout=log,stderr=subprocess.STDOUT)
        print("MATLAB launcher",proc.pid,flush=True)
        status=proc.wait()
    if status: raise SystemExit(status)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["prepare","run"])
    ap.add_argument("--plan",type=Path,default=WORK/"plan.local.json")
    args=ap.parse_args()
    if args.action=="prepare": prepare()
    else: launch(args.plan)
