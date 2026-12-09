"""Publish completed same-STL pairs; prepare a separate plan for Bacon's matched rows."""
import argparse
import csv
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
sys.dont_write_bytecode = True
from volume_driver import HERE, ROOT, WORK, NAMES, FACTORS, read, write, sha, np


def sources():
    plans=sorted(WORK.glob("plan*.local.json"))
    states={}
    for path in plans:
        plan=read(path)
        for s in plan["sets"]:
            key=s["set_id"]
            if key in states:
                assert states[key][1]["rho"]==s["rho"]
            else:
                states[key]=(plan,s)
    return states


def extra():
    path=HERE/"rear_sets.csv"
    states=sources()
    new=[]
    with path.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        key=row["state_id"]
        if key in states or row["heldout100_complete"]!="True":
            continue
        if key.split("_",1)[0] not in ("seated","lying") or not key.replace("_","").isalnum():
            raise ValueError(key)
        rho=[float(row["rho_"+t+"_ohm_m"]) for t in NAMES]
        assert all(np.isfinite(rho)) and min(rho)>0
        receipt=WORK.parent/"rear"/("set_"+key+".local.json")
        raw=read(receipt)
        assert raw["id"]==key and raw["pose"]==row["posture"] and raw["rho"]==rho
        assert set(raw["sizes"])=={60,100,140,200}
        new.append(dict(set_id=key,posture=row["posture"],rho=rho,source_row=row,source=str(path),
                        fit_receipt=str(receipt),fit_receipt_sha256=sha(receipt)))
    if not new:
        print("No additional completed sets")
        return
    order={"h1p5":0,"q6":1,"h3":2}
    new.sort(key=lambda s:(order.get(s["set_id"].split("_",1)[1],3),s["posture"]!="seated"))
    m=read(WORK/"plan.local.json")
    m["sets"]=new
    for s in new:
        m["input_hashes"][s["fit_receipt"]]=s["fit_receipt_sha256"]
    m["rear_sets_snapshot_sha256"]=sha(path)
    name="plan_extra_"+"_".join(s["set_id"] for s in new)+".local.json"
    write(WORK/name,m)
    print(WORK/name)


def csv_write(path,rows):
    if not rows:return
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    new=buf.getvalue().encode("utf-8")
    if path.exists() and path.read_bytes()==new:return
    temp=path.with_suffix(".writing")
    temp.write_bytes(new)
    temp.replace(path)


def load_set(plan,s):
    key=s["set_id"]
    fem=[vector[3] for vector in plan["represented_ml"]["4096"]]
    row=dict(set_id=key,posture=s["posture"],v0_ml=fem[2],v_min_ml=fem[0],v_max_ml=fem[-1],
             v0_stl_ml=plan["v0_ml"],voxel_v0_ml=plan["prior_volumes_ml"][1][3],
             **{"rho_"+t+"_ohm_m":val for t,val in zip(NAMES,s["rho"])})
    probes=[]; paths=[]; expected_code=sha(HERE/"volume_fem.m")
    for lead,prefix in [("arm",""),("posterior","rear_")]:
        basename=key+"_"+lead+"_"
        vf=WORK/(basename+"voxel.local.json")
        if not vf.exists():return None
        voxel=read(vf); paths.append(vf)
        assert voxel["rho_ohm_m"]==s["rho"] and voxel["code_sha256"]==expected_code
        recorded={}
        for q,fi_list in [(4096,range(1,6)),(1024,(2,4))]:
            for fi in fi_list:
                path=WORK/(basename+f"q{q}_f{fi}.local.json")
                if not path.exists():return None
                r=read(path); paths.append(path)
                assert r["rho_ohm_m"]==s["rho"] and r["code_sha256"]==expected_code
                assert r["geometry_sha256"]==plan["geometry_sha256"] and r["volume_factor"]==FACTORS[fi-1]
                assert r["lead"]==lead and r["set_id"]==key
                qc=r["qc"]
                assert qc["system_relative_residual"]<1e-10 and qc["reciprocity_ohm"]<1e-8
                recorded[q,fi]=r
                probes.append(dict(set_id=key,posture=s["posture"],lead=lead,q=q,factor=FACTORS[fi-1],
                        target_ml=plan["v0_ml"]*FACTORS[fi-1],represented_ml=plan["represented_ml"][str(q)][fi-1][3],
                        Z_ohm=r["Z_ohm"],residual=qc["system_relative_residual"],reciprocity_ohm=qc["reciprocity_ohm"],
                        seconds=r["seconds"],solve_sha256=sha(path)))
        base=recorded[4096,3];z=base["Z_ohm"]
        row["Z_rear_ohm" if prefix else "Z0_ohm"]=z
        row["voxel_Z_rear_ohm" if prefix else "voxel_Z0_ohm"]=voxel["Z_ohm"]
        row[prefix+"stl_minus_voxel_Z_ohm"]=z-voxel["Z_ohm"]
        for i,t in enumerate(NAMES):
            label="J_"+prefix+t+"_ohm"
            row[label]=base["J_logrho_ohm"][i]
            row["voxel_"+label]=voxel["J_logrho_ohm"][i]
        kv="kv_"+prefix
        central=[]
        for q,lo,hi,label in [(4096,2,4,""),(4096,1,5,"step5_"),(1024,2,4,"q1024_")]:
            dz=recorded[q,hi]["Z_ohm"]-recorded[q,lo]["Z_ohm"]
            dv=(FACTORS[hi-1]-FACTORS[lo-1])*plan["v0_ml"]
            real=plan["represented_ml"][str(q)]
            vspan=real[hi-1][3]-real[lo-1][3]
            value=1000*dz/vspan
            central.append(value)
            row[kv+label+"mohm_per_ml"]=value
            row[kv+label+"nominal_mohm_per_ml"]=1000*dz/dv
        small,large,low_q=central
        row[kv+"step5_minus_step2p5_mohm_per_ml"]=large-small
        row[kv+"q1024_minus_q4096_mohm_per_ml"]=low_q-small
        row[kv+"minus_half_mohm_per_ml"]=1000*(z-recorded[4096,2]["Z_ohm"])/(fem[2]-fem[1])
        row[kv+"plus_half_mohm_per_ml"]=1000*(recorded[4096,4]["Z_ohm"]-z)/(fem[3]-fem[2])
        halves=[row[kv+"minus_half_mohm_per_ml"],row[kv+"plus_half_mohm_per_ml"]]
        row[kv+"central_sign_agrees"]=bool(min(central)>0 or max(central)<0)
        row[kv+"halves_sign_agrees"]=bool(min([small,*halves])>0 or max([small,*halves])<0)
        row[prefix+"contact_balance_ohm"]=z-sum(base["J_logrho_ohm"])
        row[prefix+"contact_ln_zc_fd_ohm"]=base.get("contact_ln_zc_fd_ohm","")
        row[prefix+"voxel_contact_balance_ohm"]=voxel["Z_ohm"]-sum(voxel["J_logrho_ohm"])
    return row,probes,paths


def export():
    rows=[]; probes=[]; files={}
    for key,(plan,s) in sources().items():
        result=load_set(plan,s)
        if result is None:continue
        row,p,paths=result;rows.append(row);probes.extend(p)
        files.update({p.name:sha(p) for p in paths})
    if not rows:
        print("Awaiting completed sets")
        return
    csv_write(HERE/"volume_probes.csv",probes)
    csv_write(HERE/"volume_results.csv",rows)
    write(WORK/"export_receipt.local.json",dict(states=[r["set_id"] for r in rows],solves=files,
          volume_results_sha256=sha(HERE/"volume_results.csv"),volume_probes_sha256=sha(HERE/"volume_probes.csv"),
          export_sha256=sha(__file__)))
    for r in rows:print(r["set_id"],r["kv_mohm_per_ml"],r["kv_rear_mohm_per_ml"])

def run_extra():
    import psutil
    plan,=WORK.glob("plan_extra_*.local.json")
    m=read(plan)
    initial={s["set_id"] for s in read(WORK/"plan.local.json")["sets"]}
    additional={s["set_id"] for s in m["sets"]}
    assert len(additional)==len(m["sets"]) and initial.isdisjoint(additional)
    assert sha(m["geometry_file"])==m["geometry_sha256"]
    for k,path in m["paths"].items():
        assert sha(path)==m["hashes"][k]
    for path,digest in m["input_hashes"].items():
        assert sha(path)==digest
    available=psutil.virtual_memory().available/2**30
    print("Available GiB",round(available,2),flush=True)
    if available<12:raise RuntimeError("Less than 12 GiB free before launch")
    psutil.Process().cpu_affinity([0,4,8])
    runtime=WORK/"extra_runtime"
    prefs=runtime/"prefs";temp=runtime/"temp"
    for p in (prefs,temp):p.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,MATLAB_PREFDIR=str(prefs),TMP=str(temp),TEMP=str(temp),VOLUME_FEM_THREADS="3")
    quote=lambda p:"'"+str(p).replace("'","''")+"'"
    command=f"addpath({quote(HERE)});volume_fem({quote(plan)});"
    stamp=time.strftime("%Y%m%d_%H%M%S")
    with (runtime/f"launch_{stamp}.log").open("w") as log:
        proc=subprocess.Popen([shutil.which("matlab"),"-wait","-logfile",str(runtime/f"matlab_{stamp}.log"),
                               "-batch",command],cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT)
        print("Extra MATLAB launcher",proc.pid,flush=True)
        status=proc.wait()
    if status:raise SystemExit(status)

def serial_export():
    # Separate MATLABs may finish different states together. Publish one
    # consistent CSV/receipt snapshot at a time, including on Windows.
    import msvcrt
    with (WORK/"export.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
        try:export()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

def verify():
    """Reconstruct central secants from public probe rows and replay rear source receipts."""
    def table(name):
        with (HERE/name).open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    out=table("volume_results.csv")
    probes=table("volume_probes.csv")
    expected=sources()
    assert len(out)==len(expected) and {r["set_id"] for r in out}==set(expected)
    assert len(probes)==14*len(out)
    idx={(r["set_id"],r["lead"],int(r["q"]),float(r["factor"])):r for r in probes}
    assert len(idx)==len(probes)
    refs={}
    for r in table("profile_fields.csv"):
        if r["size_mm"]=="100":refs[r["set_id"]]=(r["source_json"],r["source_sha256"])
    for r in table("rear_fields.csv"):
        if r["size_mm"]=="100":refs[r["state_id"]]=(r["source"],r["sha256"])
    dz=[];dj=[]
    for r in out:
        key=r["set_id"];rho=expected[key][1]["rho"]
        path,digest=refs[key]
        assert sha(ROOT/path)==digest
        ref=read(ROOT/path)
        assert ref["id"]=="right_L100" and ref["family"]=="small"
        np.testing.assert_allclose(ref["rho_ohm_m"],rho,rtol=1e-14,atol=0)
        dz.append(abs(float(r["voxel_Z_rear_ohm"])-ref["Z_ohm"]))
        dj.extend(abs(float(r["voxel_J_rear_"+t+"_ohm"])-j) for t,j in zip(NAMES,ref["J_logrho_ohm"]))
        for lead,prefix in [("arm","kv_"),("posterior","kv_rear_")]:
            for q,h,col in [(4096,.025,""),(4096,.05,"step5_"),(1024,.025,"q1024_")]:
                a,b=(idx[key,lead,q,1+h*sign] for sign in (-1,1))
                v=1000*(float(b["Z_ohm"])-float(a["Z_ohm"]))/(float(b["represented_ml"])-float(a["represented_ml"]))
                assert abs(float(r[prefix+col+"mohm_per_ml"])-v)<1e-12
    rc=read(WORK/"export_receipt.local.json")
    assert sha(HERE/"volume_results.csv")==rc["volume_results_sha256"]
    assert sha(HERE/"volume_probes.csv")==rc["volume_probes_sha256"]
    assert all(sha(WORK/name)==digest for name,digest in rc["solves"].items())
    assert max(dz)<1e-8 and max(dj)<1e-8
    qc=dict(sets=len(out),probes=len(probes),private_receipts=len(rc["solves"]),
            max_abs_voxel_vs_saved_rear100_Z_ohm=max(dz),max_abs_voxel_vs_saved_rear100_J_ohm=max(dj),
            max_residual=max(float(r["residual"]) for r in probes),
            max_reciprocity_ohm=max(float(r["reciprocity_ohm"]) for r in probes),
            volume_results_sha256=rc["volume_results_sha256"],volume_probes_sha256=rc["volume_probes_sha256"])
    write(WORK/"verification.local.json",qc)
    print(qc)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["extra","export","run-extra","verify"])
    args=ap.parse_args()
    {"extra":extra,"export":serial_export,"run-extra":run_extra,"verify":verify}[args.action]()
