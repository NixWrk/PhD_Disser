"""Дополнительные контроли VI. Исходная проверка не заменяется."""
import os,sys,time,traceback
import numpy as np
import pilot6 as p,group6,auto6,prepare6,accept6
from pilot6 import (check,sha,digest,now,once,atomic,read,PR,validate,PILOTS,EXE,ROOT,
                    kernel,quote,subprocess,environment)
from inherited6 import replay as inherited
from legacy6 import replay as legacy
from focus6 import bind6

PLAN={"inherited":[0],"legacy":[6,0],"back100":[6,0,7],"side60":[10,4,5]}
BASE=PR/"supp"


def replacement(home,proof,k,mode):
    old=auto6.verify_input(home,proof,k)
    steps=read(home/k/"steps.json")
    if mode=="legacy":req=legacy.request6(old)
    elif mode=="inherited":req=inherited.request6(old)
    else:req,steps=bind6.corrected(old,mode)
    for name in ("anchor","subject","level","leads","record_id","ports","points","policy","steps",
                 "geometry","device","frequency","study","rho","confirmed","status","root","adapter","kernel","driver"):
        check(req[name]==old[name],"change "+name)
    check(req["id"]==digest({f:v for f,v in req.items() if f!="id"}),"hash")
    return req,steps


def full(d):
    file=d/"request.json"
    line=f"addpath({quote(kernel.DRIVER.parent)});size6({quote(file)});"
    t=time.monotonic()
    with (d/"console.log").open("ab") as log:
        proc=subprocess.Popen([str(EXE),"-wait","-logfile",str(d/"matlab.log"),"-batch",line],
                cwd=ROOT,env=environment(d),stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        while proc.poll() is None:
            check(time.monotonic()-t<7200,"time")
            time.sleep(2)
    check(proc.returncode==0,"MATLAB direct "+d.name)
    once(d/"elapsed.json",dict(seconds=time.monotonic()-t,finish=now()))


def one(home,proof,driver,i,mode,direct=False):
    k=PILOTS[i]
    req,steps=replacement(home,proof,k,mode)
    d=BASE/mode/(str(i)+("d" if direct else ""))
    d.mkdir(exist_ok=True,parents=True)
    once(d/"request.json",req)
    once(d/"steps.json",steps)
    if not (d/"response.json").exists():
        if direct:full(d)
        else:group6.launch(d,driver,[d/"request.json"])
    a=read(d/"response.json")
    ans=validate(d,req)
    if not direct:
        check(a["group_sha"]==sha(driver) and a["shared"] and
              all(row["qc"]["identity"]<1.e-7 for row in a["rows"]),"shared")
    else:
        folder=d.with_name(str(i))
        check(sha(folder/"request.json")==sha(d/"request.json"),"same input")
        b=read(folder/"response.json")
        error=max(float(np.max(np.abs(np.asarray(x["T"])-y["T"]))) for x,y in zip(a["rows"],b["rows"],strict=True))
        check(error<1.e-7,"direct match")
        once(d/"agreement.json",dict(max_t=error,direct=sha(d/"response.json"),group=sha(folder/"response.json")))
    print(now(),mode,d.name,[(r["lead"],r["z_ohm"]) for r in ans["rows"] if not r["step_ml"]],flush=True)
    return ans["rows"]


def run(modes):
    home,grant=p.locate()
    driver=group6.build(home)
    proof=prepare6.verify(home,grant)
    BASE.mkdir(exist_ok=True)
    todo=[(m,i,m.endswith(":direct")) for m in modes for i in PLAN[m.split(":")[0]]]
    start=time.monotonic()
    failed={}
    with auto6.lock(BASE/"lock"):
        for name,i,direct in todo:
            mode=name.split(":")[0]
            key=name+"_"+str(i)
            def mark(stage,**kw):
                atomic(BASE/"state.json",dict(stage=stage,current=key,at=now(),pid=os.getpid(),errors=failed,**kw))
            while True:
                if (PR/"STOP").exists():mark("paused");return
                check(time.monotonic()-start<5*3600,"time limit")
                if read(home/"pilot_status.json")["stage"]=="ready_for_review" and p.memory()>14:break
                mark("waiting",free=p.memory())
                time.sleep(6)
            mark("running")
            try:
                ans=one(home,proof,driver,i,mode,direct)
                if i in (0,4) and mode!="inherited":
                    prev=6 if i==0 else 10
                    ref=read(BASE/mode/str(prev)/"accepted.json")
                    print("levels",mode,accept6.compare(ref["rows"],ans),flush=True)
            except Exception as x:
                failed[key]=str(x)
                traceback.print_exc()
        mark("failed" if failed else "diagnosed")


if __name__=="__main__":run(sys.argv[1:])
