"""VI. Приёмка каждого допуска. Первая серия проверок в отдельном каталоге."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import sys, time, subprocess, shutil, datetime, json, hashlib, csv
import psutil
HERE = Path(__file__).resolve().parent
N = HERE.parent
sys.path.insert(0,str(N))
import queue6 as q
from size import kernel
from size.protocol6 import sha, read, encode, check, digest, CORE, CORE_SHA, ROOT
PR = HERE/"private"
EXE = Path(shutil.which("matlab"))
PLAN = N/"private/checked.json"
SHEETS = ("contacts12/private/U1.html","contacts12/private/U2.html","contacts3/private/index.html")
PILOTS = (
 "U1_M_T4_R100_R1_L2_nearest_Q4096",
 "U1_M_A_T4_R200_R2_L2_soft_Q4096",
 "U2_S_A_R1_L2_nearest_Q4096",
 "U2_S_A_R1_L2_nearest_Q4096_overlap",
 "U3_P_2026-10-22_unmarked_007_static_L2_nearest_Q4096",
 "U3_P_2026-10-22_unmarked_007_static_L2_nearest_Q4096_passive",
 "U1_M_T4_R100_R1_L1_nearest_Q4096",
 "U1_M_T4_R100_R1_L2_nearest_Q1024",
 "U1_M_A_T4_R200_R2_L1_soft_Q4096",
 "U2_P_2026-10-05_unspecified_014_R1_L2_nearest_Q4096",
 "U3_P_2026-10-22_unmarked_007_static_L1_nearest_Q4096",
)
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")
def atomic(path,x):
    file=path.with_name(path.name+f".{os.getpid()}.tmp")
    file.write_bytes(encode(x))
    for i in range(10):
        try:
            file.replace(path)
            return
        except PermissionError:
            time.sleep(.25)
    file.replace(path)
def once(path,x):
    if not path.exists():
        with path.open('xb') as f:f.write(encode(x))
    check(path.read_bytes()==encode(x),"changed file "+path.name)
def versions():
    return {k:sha(N/k) for k in (*SHEETS,"contacts12/status.csv","contacts3/status.csv","private/checked.json",
        "queue6.py","size/kernel.py","size/size6.m","size/protocol6.py","design.py","pack6.py","remap6.py",
        "readiness.csv","channels_V.csv","materials6.py","passive6.py","electric/pilot6.py")}
def authorize():
    plan=read(PLAN)
    check(sha(CORE)==CORE_SHA and plan["design"]==q.version() and plan["driver"]==sha(kernel.DRIVER)
        and plan["adapter"]==sha(q.__file__) and plan["kernel"]==sha(kernel.__file__),"version")
    coverage={v["set_id"]:v for v in q.rows(N/"readiness.csv")}
    accepted={x["set_id"]:x for x in q.rows(N/"sets.csv") if coverage[x["set_id"]]["geometry"]=="checked"}
    sources={(r["person"],r["lead"]):r["status"] for d in ("contacts12","contacts3") for r in q.rows(N/d/"status.csv")}
    work,_,batches=q.matrix()
    expected={b["batch_id"]:b for b in q.variants(work,batches) if b["set_id"] in accepted}
    check(len(expected)==1728 and set(expected)==set(plan["tickets"]) and set(PILOTS)<=set(expected),"inventory")
    permits={}
    for k,t in plan["tickets"].items():
        b=t["batch"]
        c=accepted[b["set_id"]]
        who=c["person"]
        ls=c["leads"].split("+")
        evidence=[sources[who,a] for a in ls]
        check(b==expected[k] and b["anchor"][:2]==who and t["program"]==plan["design"] and
              b["level"] in (1,2) and b["points"] in (1024,4096) and
              set(evidence)<={"prior","proposal"} and c["role"]!="pair_pending" and
              t["group"]==q.group(who,b["level"],ls,b["role"]=="overlap") and
              t["placement"]==c["set_id"]+("_passive" if b["role"]=="passive" else ""),"scope "+k)
        permits[k]=dict(batch_id=k,scope="VI",ticket_sha=digest(t),shown=True,approved=True,release=True,
           models=evidence,leads=ls,record=c["record_id"] or None,group=t["group"],sheet=SHEETS[int(who[1])-1])
    return dict(order="2026-12-17_VI_controls_then_checked_series",inputs=versions(),matlab=sha(EXE),permits=permits)
def locate():
    grant=authorize()
    target=PR/"runs"/digest(grant)
    target.mkdir(exist_ok=True,parents=True)
    once(target/"scope.json",grant)
    return target,grant
def packet(place,grant,k):
    perm=grant["permits"][k]
    check(sha(PLAN)==grant["inputs"]["private/checked.json"],"tickets")
    obj=q.prepare_one(k,perm)
    check(obj["status"]=="ready" and not obj["reasons"],str(obj["reasons"]))
    r=obj["request"]
    check(r["leads"]==perm["leads"] and r["record_id"]==perm["record"] and
          r["driver"]==grant["inputs"]["size/size6.m"],"channels")
    place.mkdir(exist_ok=True,parents=True)
    once(place/"request.json",r)
    once(place/"steps.json",obj["steps"])
    return r
def validate(folder,r):
    a=folder/"response.json"
    h=sha(a)
    check(sha(folder/"request.json")==digest(r),"input")
    ans=read(a)
    rows=kernel.decode(r,ans)
    check(len(rows)==9*len(r["leads"]) and sha(a)==h,"incomplete")
    check(all(x["dz_mohm"]==0 for x in rows if x["step_ml"]==0),"zero")
    meta=dict(input=digest(r),response=h,steps=sha(folder/"steps.json"),rows=rows,
          residual=max(s["qc"]["system_relative_residual"] for s in ans["rows"]),
          reciprocity=max(s["qc"]["reciprocity_ohm"] for s in ans["rows"]))
    once(folder/"accepted.json",meta)
    return meta
def quote(p):return "'"+str(p).replace("'","''")+"'"
def memory():
    return round(psutil.virtual_memory().available/2**30,2)
def other():
    return any((i.info["name"] or "").lower()=="matlab.exe" for i in psutil.process_iter(["name"]))
def environment(d):
    env=dict(os.environ)
    for k,name in [("MATLAB_PREFDIR","prefs"),("TEMP","temp"),("TMP","temp")]:
        p=d/name
        p.mkdir(exist_ok=True)
        env[k]=str(p)
    return env
def pilot():
    home,grant=locate()
    print(home.name,len(grant["permits"]),flush=True)
    status=home/"pilot_status.json"
    info=dict(pid=os.getpid(),start=now(),total=len(PILOTS),done=0)
    def mark(stage,**kw):
        info.update(stage=stage,updated=now(),memory_gib=memory(),**kw)
        atomic(status,info)
    import msvcrt
    with (home/"lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            for j,k in enumerate(PILOTS):
                d=home/k
                mark("prepare",batch=k)
                print(now(),k,flush=True)
                if (PR/"STOP").exists():mark("paused");return
                r=packet(d,grant,k)
                if not (d/"response.json").exists():
                    start=time.monotonic()
                    while memory()<10 or other() or shutil.disk_usage(HERE).free<20*2**30:
                        mark("waiting",matlab=other())
                        if (PR/"STOP").exists():mark("paused");return
                        check(time.monotonic()-start<86400,"resources")
                        time.sleep(20)
                    check(not (d/"response.json.pending").exists(),"pending")
                    tic=time.monotonic()
                    env=environment(d)
                    line=f"addpath({quote(kernel.DRIVER.parent)});size6({quote(d/'request.json')});"
                    with (d/"console.log").open("ab") as log:
                        p=subprocess.Popen([str(EXE),"-wait","-logfile",str(d/"matlab.log"),"-batch",line],
                            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                        low=memory()
                        while p.poll() is None:
                            low=min(low,memory())
                            mark("solving",child=p.pid,elapsed=round(time.monotonic()-tic,1),min_memory=low)
                            check(time.monotonic()-tic<7200,"time")
                            time.sleep(3)
                    check(p.returncode==0,"MATLAB exit "+str(p.returncode))
                    atomic(d/"time.json",dict(seconds=time.monotonic()-tic,min_memory=low,finish=now()))
                result=validate(d,r)
                mark("accepted",done=j+1)
                print(now(),j+1,result["residual"],result["reciprocity"],flush=True)
            check(versions()==grant["inputs"],"inputs changed")
            mark("ready_for_review")
        except Exception as exc:
            mark("failed",reason=str(exc))
            raise
if __name__=="__main__":
    pilot()
