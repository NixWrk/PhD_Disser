"""Опись неизменных исходных пакетов и повторное решение на тех же площадках."""
from pathlib import Path
import os,sys,time,collections
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import pilot6 as p,group7,group6,auto6,accept6,prepare6
from pilot6 import check,sha,read,once,atomic,now,digest,validate,N,PR,kernel
import mesh as grid
import threads6
from inherited6 import replay,u3
import numpy as np
from functools import lru_cache
ROOT=HERE/"private"
VI="a8ec09c886ccc654e2a72d25fedb1b2982f14ea24a305e5b32b473eff970d550"
VII="abef5640b759d242da2ba93b1d751d895cd8b6a9dc2f87589b07b8b9f1411656"
ORIG,GRANT=p.locate()
SRC=PR/"verified6"/ORIG.name
A=SRC/"full"/VI
B=PR/"series7"/VII[:16]
PROOF=read(SRC/"verified.json")
HELD=set(read(A/"summary.json")["held"])
check(sha(A/"plan.json")==VI and sha(B/"plan.json")==VII and
      read(A/"plan.json")["inventory"]==sha(SRC/"verified.json") and sha(SRC/"scope.json")==digest(GRANT) and
      len(HELD)==400 and HELD==set(read(B/"summary.json")["blocked"]),"inventory")
GROUPS=collections.defaultdict(list)
for k in sorted(HELD):
    desc=GRANT["permits"][k]
    check(all(desc[f] for f in ("approved","shown","release")) and desc["scope"]=="VI","permit")
    key=k.split("_R1_L")[0].split("_R2_L")[0].split("_static_L")[0]
    matches=[name for name,(person,leads) in grid.FAM.items() if k.startswith(person+"_") and set(desc["leads"])<=set(leads)]
    check(len(matches)==1,"unique family "+k)
    GROUPS[matches[0],key].append(k)
check(len(GROUPS)==31 and all(len(v)==(8 if k[1].startswith("U3") else 16) for k,v in GROUPS.items()),"sets")
D6=group6.build(ORIG)

def original(k):
    check(k in HELD,"outside repeat")
    r=auto6.verify_input(SRC,PROOF,k)
    v=GRANT["permits"][k]
    check(r["confirmed"] and r["device"]=="Scorpion" and r["frequency"]==100000 and
          r["leads"]==v["leads"] and r["record_id"]==v["record"] and
          r["rho"]==kernel.RHO and r["id"]==digest({x:y for x,y in r.items() if x!="id"}),"original")
    return r

def put(folder,req,steps):
    folder.mkdir(exist_ok=True,parents=True)
    once(folder/"request.json",req);once(folder/"steps.json",steps)

def launch(ds,driver=D6,seven=False):
    todo=[d for d in ds if not (d/"response.json").is_file()]
    if not todo:return
    while p.memory()<11:
        check(not (ROOT/"STOP").exists(),"paused")
        time.sleep(8)
    check(not (ROOT/"STOP").exists(),"paused")
    work=ROOT/"w"/str(time.time_ns())
    work.mkdir(parents=True)
    files=[]
    for i,d in enumerate(todo):
        v=work/str(i);v.mkdir()
        once(v/"request.json",read(d/"request.json"))
        files.append(v/"request.json")
    threads6.threads()
    print(now(),"start",work.name,len(files),flush=True)
    try:(group7 if seven else group6).launch(work,driver,files)
    finally:os.environ.update(OMP_THREAD_LIMIT="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for d,f in zip(todo,files):
        q=read(f);out=read(f.parent/"response.json")
        check(sha(d/"request.json")==sha(f) and out["group_sha"]==sha(driver) and out["shared"]
              and all(t["qc"]["identity"]<1.e-7 for t in out["rows"]),"shared")
        (group7.decode7 if seven else kernel.decode)(q,out)
    for d,f in zip(todo,files):
        auto6.store_raw(f.parent/"response.json",d/"response.json")
        once(d/"run.json",dict(work=work.name,**read(work/"elapsed.json")))
    print(now(),"finish",work.name,flush=True)

def result(d):
    r=read(d/"request.json")
    v=validate(d,r)
    o=read(d/"response.json")
    check(o["group_sha"]==sha(D6) and o["shared"] and all(t["qc"]["identity"]<1.e-7 for t in o["rows"]),"driver")
    return v["rows"]

@lru_cache(None)
def parts(who):
    if who=="U1":
        v=replay.receipt(2)
        return v["mesh_sha"],v["original_sha"],kernel.file_info(replay.target(2)/"parts.mat",v["parts_sha"])
    v=u3.receipt()
    return v["mesh_sha"],v["old_sha"],kernel.file_info(u3.ROOT/"parts.mat",v["sha"])

def inherit(k):
    req=original(k)
    ms,old,f=parts(k[:2])
    check(req["files"]["mesh"]["sha"]==ms and req["files"]["parts"]["sha"]==old,"lineage")
    base=validate(SRC/k,req)
    new=dict(req,files=dict(req["files"],parts=f))
    del new["id"];new["id"]=digest(new)
    d=ROOT/"inherit"/k
    put(d,new,read(SRC/k/"steps.json"))
    launch([d])
    mid=result(d)
    prior=k.replace("_L2_","_L1_")
    low=validate(SRC/prior,original(prior))["rows"]
    check([x["lead"] for x in mid]==[x["lead"] for x in low],"same")
    once(d/"difference.json",[dict(lead=x["lead"],step=x["step_ml"],z1=x["z_ohm"],z2=y["z_ohm"],z3=z["z_ohm"],
         mesh=y["z_ohm"]-x["z_ohm"],material=z["z_ohm"]-y["z_ohm"],total=z["z_ohm"]-x["z_ohm"],
         delta_mesh=y["dz_mohm"]-x["dz_mohm"],delta_material=z["dz_mohm"]-y["dz_mohm"])
         for x,y,z in zip(low,mid,base["rows"],strict=True)])

if __name__=="__main__":
    for (name,key),ks in sorted(GROUPS.items(),key=lambda x:(not x[0][0].startswith("p"),x[0][0])):
        if key.startswith(sys.argv[1]+"_S_"):
            k=next(k for k in ks if k.endswith("L2_nearest_Q4096") and "_R2_" not in k)
            print(k,flush=True)
            inherit(k)
