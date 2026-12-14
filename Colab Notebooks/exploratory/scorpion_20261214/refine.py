"""One relinearization at the initial full solutions; no claim of global optimality."""
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from absolute import (inputs, make_plan, fit, sha, OUT, PEOPLE, POSES, RIGHT, FITS,
                      read, require, anchor, MATERIALS, MATLAB, PROJECT, bounds, classify)
from evaluate import validate, export

DRIVER = MATLAB / "src/trkg4_scorpion_update.m"
DIR = OUT/"second"
FILE = DIR/"plan.local.json"


def updated(data):
    obs, _ = inputs()
    solutions = {}
    for u in PEOPLE:
        for p in POSES:
            rows = [data[u,k,p] for k in RIGHT+("arm",)*4]
            y = np.array([obs[u,p,"back_arm",k[1:]] for k in RIGHT]).T.ravel()
            j = np.array([r["J"] for r in rows])
            z = np.array([r["Z"] for r in rows])
            offset = z + j @ np.log(anchor/np.array(rows[0]["rho"]))
            sol = fit(y, offset, j, "primary")
            ext = fit(y, offset, j, "trend")
            np.testing.assert_allclose(sol["rho"], ext["rho"], atol=1e-8, rtol=0)
            solutions[u,p] = sol
    return solutions


def plan(solutions):
    manifest = make_plan()
    manifest.update(work=str(DIR),update_sha=sha(DRIVER),base_plan_sha=sha(OUT/"plan.local.json"),
                    method="scorpion_absolute_v1_second_candidate")
    for job in manifest["jobs"]:
        u = job["participant"]
        unique = {}
        for pose in POSES:
            rho = solutions[u,pose]["rho"]
            unique.setdefault(tuple(rho),pose)
        unique.setdefault(tuple(l for l,h in bounds()),"lower_corner")
        job["states"] = [dict(key=k,rho=list(r)) for r,k in unique.items()]
    return manifest


def run(manifest):
    DIR.mkdir(exist_ok=True)
    if FILE.exists():
        require(read(FILE)==manifest,"Changed plan")
    else:
        FILE.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    def q(path):
        return "'"+str(path).replace("'", "''")+"'"
    cmd = f"addpath({q(DRIVER.parent)});trkg4_scorpion_update({q(FILE)});"
    env = dict(os.environ,MATLAB_PREFDIR=str(OUT/"prefs"),TEMP=str(OUT/"tmp"),TMP=str(OUT/"tmp"))
    seq = len(list(DIR.glob("session_*.log")))+1
    subprocess.run([shutil.which("matlab"),"-wait","-logfile",str(DIR/f"session_{seq}.log"),
                    "-batch",cmd],cwd=PROJECT,check=True,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


def collect(manifest):
    require(read(FILE)==manifest,"Plan mismatch")
    identity=sha(FILE)
    results={}
    for job in manifest["jobs"]:
        u=job["participant"]
        for c in job["contacts"]:
            lead=c["lead"]
            if lead not in FITS:
                continue
            for state in job["states"]:
                row=read(DIR/f"{u}_{lead}_{state['key']}.local.json")
                require([row[k] for k in ("plan_sha","participant","lead","state")]==
                        [identity,u,lead,state["key"]],"identity")
                np.testing.assert_allclose(row["rho"],state["rho"],rtol=0,atol=1.e-10)
                qc=row["qc"]
                require(qc["factorizations"]==1 and qc["right_hand_sides"]==2 and
                        qc["system_relative_residual"]<1e-7 and qc["reciprocity_ohm"]<1e-7 and
                        np.isfinite([row["Z"],*row["J"]]).all(),"Numerical failure")
                key=u,lead,tuple(state["rho"])
                require(key not in results,"Duplicate result")
                results[key]=row
    return results


def main():
    data=validate()
    solutions=updated(data)
    manifest=plan(solutions)
    if sys.argv[1:]==["run"]:
        run(manifest)
    results=collect(manifest)
    obs,_=inputs()
    print("New solves",len(results))
    detail,summary=[],[]
    for (u,p),sol in solutions.items():
        for name,rho in (("second",sol["rho"]),("lower_corner",[lo for lo,hi in bounds()])):
            status,edges=classify(rho,mode="primary",frequency_hz=100000,device="Scorpion")
            rows=[]
            for right in RIGHT:
                for lead,y in zip((right,"arm"),obs[u,p,"back_arm",right[1:]]):
                    row=results[u,lead,tuple(rho)]
                    z=row["Z"]
                    rows.append(dict(person=u,pose=p,scenario=name,record=right,lead=lead,observed_ohm=y,
                            FEM_ohm=z,residual_ohm=z-y,relative_pct=100*(z/y-1),
                            **{f"J_{t}_ohm":x for t,x in zip(MATERIALS,row["J"])}))
            detail.extend(rows)
            worst=max(rows,key=lambda r:abs(r["relative_pct"]))
            summary.append(dict(person=u,pose=p,scenario=name,status=status,active="|".join(edges),
                    linear_minimax_pct=100*sol["relative"] if name=="second" else "",
                    FEM_max_pct=abs(worst["relative_pct"]),worst_lead=worst["lead"],arm_ohm=rows[1]["FEM_ohm"],
                    FEM_rmse_ohm=np.sqrt(np.mean([r["residual_ohm"]**2 for r in rows])),
                    **{f"rho_{t}_ohm_m":x for t,x in zip(MATERIALS,rho)}))
    for f,rows in [("second.csv",summary),("second_levels.csv",detail)]:
        export(f,rows,sys.argv[1:]==["--check"])


if __name__=="__main__":
    main()
