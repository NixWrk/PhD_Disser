"""VII. Диагностика контрольных сеток, без разрешения на основную очередь."""
from pathlib import Path
import os,sys,time,traceback
import pilot6 as p,group6,group7,prepare6,auto6
from pilot6 import (check,sha,digest,now,once,atomic,read,PR,validate,PILOTS)
from runner7.contrast7 import spread7


def extra(home,grant,k):
    check(k==PILOTS[6].replace("4096","1024") and k in grant["permits"],"only missing corner")
    folder=home/k
    proof=prepare6.verify(home,grant)
    r=auto6.verify_input(home,proof,k)
    if not (folder/"response.json").exists():
        tmp=PR/"ctrl"/str(time.time_ns())
        tmp.mkdir(parents=True)
        once(tmp/"request.json",r)
        group6.launch(tmp,group6.build(home),[tmp/"request.json"])
        p.kernel.decode(r,read(tmp/"response.json"))
        auto6.store_raw(tmp/"response.json",folder/"response.json")
    return auto6.finish_one(home,grant,proof,k,group6.build(home))


def run():
    home,grant=p.locate()
    driver,orig=group7.code7(home,grant)
    folder=PR/"diff7"/driver.parent.name
    folder.mkdir(exist_ok=True,parents=True)
    tag=folder/"state.json"
    missing=PILOTS[6].replace("4096","1024")
    todo=[PILOTS[6],PILOTS[7],missing]+[PILOTS[i] for i in [2,3,9,4,10,5,1,8]]
    received={PILOTS[0]:group7.receive(home,PILOTS[0],driver.parent/"z6",driver)}
    start=time.monotonic()
    def mark(status,**kwargs):
        atomic(tag,dict(stage=status,done=len(received),total=1+len(todo),pid=os.getpid(),at=now(),**kwargs))
    def ready():
        while True:
            if (PR/"STOP").exists():
                mark("paused")
                sys.exit(0)
            check(time.monotonic()-start<5*3600,"time limit")
            if read(home/"pilot_status.json")["stage"]=="ready_for_review" and p.memory()>14:
                return
            mark("waiting",free=p.memory())
            time.sleep(8)
    failed={}
    with auto6.lock(folder/"lock"):
        for i,k in enumerate(todo):
            ready()
            mark("diagnostic",current=k)
            try:
                if k==missing:extra(home,grant,k)
                work=folder/str(i)
                f=group7.prepare(home/k,grant,"z6",work/"z6")
                if not (f.parent/"response.json").exists():
                    ready()
                    group7.launch(work,driver,[f])
                value=received[k]=group7.receive(home,k,f.parent,driver)
                print(now(),k,value["max_common"],flush=True)
                if i==2 and len(received)==4:
                    once(folder/"spread.json",spread7([x for ans in received.values() for x in ans["channels"]]))
            except Exception as x:
                failed[k]=str(x)
                traceback.print_exc()
        mark("failed" if failed else "diagnosed",reasons=failed)


if __name__=="__main__":run()
