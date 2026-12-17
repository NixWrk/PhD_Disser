"""ЭС3.7. Повторные проверки совместимости решателей с четырьмя потоками MATLAB."""
import os,sys,time
import threads6
import supp6 as s
import pilot6 as p,group6,auto6,prepare6
from pilot6 import check,once,read,sha,now,PR,PILOTS,atomic
from inherited6 import u3
import numpy as np


def repeat(home,driver,proof,i,d):
    k=PILOTS[i]
    req=auto6.verify_input(home,proof,k)
    d.mkdir(exist_ok=True,parents=True)
    once(d/"request.json",req)
    once(d/"steps.json",read(home/k/"steps.json"))
    if not (d/"response.json").exists():group6.launch(d,driver,[d/"request.json"])
    ans=p.validate(d,req)
    first=p.validate(home/k,req)
    a=read(d/"response.json")
    check(a["group_sha"]==sha(driver) and a["shared"] and
          all(t["qc"]["identity"]<1.e-7 for t in a["rows"]),"shared")
    b=read(home/k/"response.json")
    error=max(float(np.max(np.abs(np.asarray(x["T"])-y["T"]))) for x,y in zip(a["rows"],b["rows"],strict=True))
    check(error<1.e-7,"direct match")
    once(d/"agreement.json",dict(max_t=error,direct=first["response"],group=ans["response"]))
    print(k,error,flush=True)


def run():
    threads6.threads()
    folder=PR/"recheck"
    folder.mkdir(exist_ok=True)
    home,grant=p.locate()
    driver=group6.build(home)
    proof=prepare6.verify(home,grant)
    tick=time.monotonic()
    def mark(stage,**kw):
        atomic(folder/"state.json",dict(at=now(),pid=os.getpid(),stage=stage,**kw))
    def ready():
        while True:
            if (PR/"STOP").exists():raise InterruptedError("paused")
            check(time.monotonic()-tick<10800,"time limit")
            if p.memory()>14 and read(PR/"confirm/state.json")["stage"]=="diagnosed":break
            time.sleep(5)
    with auto6.lock(folder/"lock"):
        try:
            mark("waiting")
            ready()
            s.BASE=p.PR/"side"
            s.inherited=u3
            mark("inherited")
            s.one(home,proof,driver,4,"inherited")
            s.BASE=p.PR/"confirm"
            for i in [6,0,7]:
                ready()
                mark("back100",i=i)
                s.one(home,proof,driver,i,"back100",True)
            mark("passed")
        except Exception as x:
            mark("failed",reason=str(x))
            raise

if __name__=="__main__":run()
