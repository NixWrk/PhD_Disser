"""Post-hoc ±10% arm-only check. From this directory use python -B range10.py
with check, prepare, run, then score. Run only after the volume worker exits.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
import volume_driver as vol
import numpy as np
import psutil
from scipy.io import loadmat
import phase_transfer as phase
from bounded_volume import intersections
from lead_weights import check_volume_point

HERE, OLD = vol.HERE, vol.WORK
WORK = OLD.parent / "range10"
PLAN = WORK / "range10.local.json"
IDS = ("seated_ref", "seated_h1p5", "lying_ref", "lying_h1p5")
FACTORS = [.90, 1., 1.10]
FEM_SHA = "c2cf52f08be841bab84f8ca53ab193b06f68f8cc07d21c983e33c311aff54910"
PHASE_SHA = "a386180251b6884d49730f8d96b1708f62e4acccaabbc374974cf1c866df3051"
BOUNDED_SHA = "36068ae6ae53f14ff992228b687f597d1d40d838750b2bc74085c8e889465027"


def baseline():
    base = vol.read(OLD / "plan.local.json")
    assert base["factors"] == [.95,.975,1.,1.025,1.05]
    assert vol.sha(HERE/"volume_driver.py") == base["geometry_python_sha256"]
    assert vol.sha(HERE/"volume_fem.m") == FEM_SHA
    assert vol.sha(HERE/"phase_transfer.py") == PHASE_SHA
    assert vol.sha(HERE/"bounded_volume.py") == BOUNDED_SHA
    parents = {vol.sha(p): vol.read(p) for p in OLD.glob("plan*.local.json")}
    rear = {r["state_id"]: r for r in phase.table(HERE/"rear_sets.csv")}
    states, records = [], {}
    for name in IDS:
        paths = [OLD/f"{name}_arm_q4096_f{i}.local.json" for i in range(1,6)]
        rows = [vol.read(p) for p in paths]
        parent = parents[rows[2]["plan_sha256"]]
        st, = [s for s in parent["sets"] if s["set_id"] == name]
        assert st["rho"] == [float(rear[name][f"rho_{t}_ohm_m"]) for t in vol.NAMES]
        assert parent["geometry_sha256"] == base["geometry_sha256"]
        for i,r in enumerate(rows,1):
            check_volume_point(name,st["rho"],"arm",i,4096,base)
            assert r["code_sha256"] == FEM_SHA and r["plan_sha256"] == rows[2]["plan_sha256"]
            assert r["contact_id"] == "arm_arm_top_1x1_step100"
        states.append({k:st[k] for k in ("set_id","posture","rho")})
        records[name] = paths
    return base, states, records


def private_operator():
    """Keep the original assembly, factorization, ports and QC. Narrow the loops."""
    src = (HERE/"volume_fem.m").read_text(encoding="utf-8")
    def omit(begin,end):
        nonlocal src
        assert src.count(begin)==src.count(end)==1
        a = src.index(begin)
        src = src[:a]+src[src.index(end,a):]
    omit("% A cold replay", "first=find(")
    omit("  if qi==2\n   for li=", "  if qi==2, factors=")
    omit("    if strcmp(label,'seated_ref')", "    rec.seconds=")
    for old,new,count in (
        ("for li=1:2","for li=1",2), ("for qi=1:2","for qi=2",1),
        ("for qi=[2 1]","for qi=2",1), ("geometry=cell(2,5,5)","geometry=cell(2,3,5)",1),
        ("for fi=1:5","for fi=1:3",1), ("if fi==3","if fi==2",2),
        ("if qi==2, factors=[3 2 4 1 5]; else, factors=[2 4]; end","factors=[2 1 3];",1)):
        assert src.count(old)==count, old
        src = src.replace(old,new)
    return src


def geometry_check(old, new):
    assert old["hashes"]==new["hashes"] and old["material_order"]==new["material_order"]
    for key in ("centre_lps_mm","v0_ml","seed","kernel_sha256","prior_volumes_ml","original_plan_sha256"):
        assert old[key]==new[key], key
    assert all(new["input_hashes"][p]==digest for p,digest in old["input_hashes"].items())
    assert vol.sha(old["geometry_file"])==old["geometry_sha256"]
    old_mat,new_mat = (loadmat(m["geometry_file"],variable_names=["elem","d4096"]) for m in (old,new))
    # Compare every nonzero fraction correction at the stationary probe, including
    # all elements admitted by the wider surface-motion bound.
    def changes(mat,index):
        d = mat["d4096"][:,:,index]
        return {tuple(e):tuple(v) for e,v in zip(mat["elem"],d) if v.any()}
    assert changes(old_mat,2)==changes(new_mat,1)
    old_ids, new_ids = ({tuple(e) for e in mat["elem"]} for mat in (old_mat,new_mat))
    assert old_ids < new_ids
    np.testing.assert_allclose(old["represented_ml"]["4096"][2],new["represented_ml"]["4096"][1],rtol=0,atol=1e-8)


def prepare():
    old,states,records=baseline()
    WORK.mkdir(exist_ok=True,parents=True)
    # The project's output rules whitelist .m files. The generated operator
    # and its prefs, fields and geometry all belong to this private run.
    ignore=WORK/".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n",encoding="ascii")
    if PLAN.exists():
        m=vol.read(PLAN)
        assert vol.sha(m["geometry_file"])==m["geometry_sha256"] and m["sets"]==states
        geometry_check(old,m)
        return
    dll_name="parity_"+vol.sha(HERE/"volume_stl.cpp")[:12]+".dll"
    shutil.copyfile(OLD/dll_name,WORK/dll_name)
    assert vol.sha(OLD/dll_name)==vol.sha(WORK/dll_name)
    # prepare() computes max_move from all requested factors before selecting
    # elements. The original source and the ±5% files are opened read-only.
    vol.WORK,vol.FACTORS,vol.sets=WORK,FACTORS,lambda: states
    vol.prepare()
    m=vol.read(WORK/"plan.local.json")
    geometry_check(old,m)
    operator=WORK/"volume_fem.m"
    operator.write_text(private_operator(),encoding="utf-8")
    m["input_hashes"].update({str(p):vol.sha(p) for paths in records.values() for p in paths})
    for p in (operator, HERE/"volume_fem.m", HERE/"volume_driver.py", HERE/"phase_transfer.py",
              HERE/"bounded_volume.py", OLD/"plan.local.json", WORK/dll_name):
        m["input_hashes"][str(p)] = vol.sha(p)
    m["design"]="post_hoc_range_after_primary_results"
    vol.write(PLAN,m)


def run():
    if any(p.info["name"] and p.info["name"].lower()=="matlab.exe" for p in psutil.process_iter(["name"])):
        raise RuntimeError("MATLAB slot is occupied. Await the existing worker.")
    m=vol.read(PLAN)
    assert (WORK/"volume_fem.m").read_text(encoding="utf-8")==private_operator()
    assert m["factors"]==FACTORS and [s["set_id"] for s in m["sets"]]==list(IDS)
    # Launch the scoped operator from its own working/pref/temp directory.
    vol.WORK=vol.HERE=WORK
    os.environ["VOLUME_FEM_THREADS"]="4"
    vol.launch(PLAN)


def csv_out(name, rows):
    temp=WORK/(name+".writing")
    with temp.open("w",encoding="utf-8",newline="") as f:
        out=csv.DictWriter(f, fieldnames=rows[0].keys()); out.writeheader(); out.writerows(rows)
    os.replace(temp,HERE/(name+".csv"))


def score():
    base,states,records=baseline()
    m=vol.read(PLAN); operator_sha=vol.sha(WORK/"volume_fem.m")
    assert m["input_hashes"][str(WORK/"volume_fem.m")]==operator_sha
    training,test=phase.load_ct(); mapping=phase.fit_map(training)
    assert phase.TEST==(1,11,21) and phase.TRAIN[0]==14
    signals={s.posture:s for s in phase.november_signals() if s.size==100}
    probes,frames,summary=[],[],[]
    v5=np.array(base["represented_ml"]["4096"])[:,3]
    vn=np.array(m["represented_ml"]["4096"])[:,3]
    assert np.all(np.diff(np.r_[vn[0],v5,vn[2]])>0)
    for st in states:
        name,pose=st["set_id"],st["posture"]
        old=records[name]; new=[WORK/f"{name}_arm_q4096_f{i}.local.json" for i in (1,2,3)]
        for p in old: assert vol.sha(p)==m["input_hashes"][str(p)]
        for i,p in enumerate(new):
            r=vol.read(p)
            assert (r["rho_ohm_m"],r["volume_factor"],r["q"],r["set_id"],r["contact_id"])==(
                st["rho"],FACTORS[i],4096,name,"arm_arm_top_1x1_step100")
            assert r["code_sha256"]==operator_sha and r["geometry_sha256"]==m["geometry_sha256"]
            assert r["plan_sha256"]==vol.sha(PLAN) and r["qc"]["system_relative_residual"]<1e-7
            reciprocity = r["qc"]["reciprocity_ohm"]
            if not abs(reciprocity) < 1e-7:
                raise ValueError(f"Reciprocity check failed for {p.name}: {reciprocity} ohm")
        original,replay=(vol.read(p) for p in (old[2],new[1]))
        for key in ("Z_ohm","J_logrho_ohm"):
            np.testing.assert_allclose(replay[key],original[key],rtol=0,atol=1e-8)
        combined=[(new[0],vn[0]),*zip(old,v5),(new[2],vn[2])]
        for p,v in [*combined,(new[1],vn[1])]:
            r=vol.read(p)
            probes.append(dict(set_id=name,factor=r["volume_factor"],represented_ml=v,Z_ohm=r["Z_ohm"],
                               role="center_replay" if p==new[1] else "curve",q=4096,
                               source=str(p.relative_to(vol.ROOT)),sha256=vol.sha(p),**r["qc"]))
        x=np.array([v for p,v in combined])-v5[2]
        y=1000*(np.array([vol.read(p)["Z_ohm"] for p,v in combined])-original["Z_ohm"])
        kv=(y[4]-y[2])/(x[4]-x[2])
        signal=signals[pose]; errs=[]; linear=[]; primary_count=0
        for row in test:
            p=row["phase_percent"]; dz=signal.arm[round(2*p)]-signal.arm[round(2*phase.TRAIN[0])]
            target=row["LV_volume_mL"]-mapping.lv0
            primary_status,_=intersections(x[1:-1],y[1:-1],dz)
            primary_count+=primary_status=="unique"
            status,roots=intersections(x,y,dz)
            pred=mapping.slope*roots[0] if status=="unique" else None
            err=pred-target if pred is not None else None
            if err is not None: errs.append(err)
            linear.append(mapping.slope*dz/kv-target)
            frames.append(dict(set_id=name,posture=pose,phase_percent=p,method="arm_only",target_mohm=dz,
                               n_roots=len(roots),status=status,delta_whole_roots_ml="|".join(map(str,roots)),
                               predicted_delta_lv_ml=pred,ct_delta_lv_ml=target,error_ml=err,
                               old_5pct_status=primary_status,linear_error_ml=linear[-1],
                               signal_sha256=signal.sha,ct_sha256=phase.digest(phase.CT/"ct_dataset/dataset.json")))
        rms=lambda e: math.sqrt(math.fsum(v*v for v in e)/3)
        summary.append(dict(set_id=name,posture=pose,method="arm_only",selection=m["design"],
                            n_requested=3,n_unique=len(errs),rmse_ml=rms(errs) if len(errs)==3 else None,
                            n_unique_primary_5pct=primary_count,linear_rmse_ml=rms(linear),
                            replay_delta_Z_ohm=replay["Z_ohm"]-original["Z_ohm"],
                            replay_delta_volume_ml=vn[1]-v5[2],plan_sha256=vol.sha(PLAN)))
    for name,rows in [("range10_probes",probes),("range10_frames",frames),("range10_summary",summary)]:
        csv_out(name,rows)
    for r in summary: print(r["set_id"],r["n_unique"],r["rmse_ml"],"linear",r["linear_rmse_ml"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","prepare","run","score"))
    cli.add_argument("--cpus",nargs="+",type=int,help="Host logical CPUs reserved for this process and its children")
    opts=cli.parse_args()
    if opts.cpus: psutil.Process().cpu_affinity(opts.cpus)
    if opts.action=="check":
        baseline();private_operator();phase.load_ct();phase.november_signals()
        print("Verified 20 original arm fields, the operator, four tissue sets, CT phases and November waveforms.")
    else:
        {"prepare":prepare,"run":run,"score":score}[opts.action]()
