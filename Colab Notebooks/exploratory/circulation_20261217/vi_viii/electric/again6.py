import pilot6, group7
"""Вторая независимая очередь повторов. Сначала все не затронутые сменой сетки контроли."""
import threads6
import recheck6 as rc
import supp6 as s
import pilot6 as p,group6,auto6,prepare6,group7
from pilot6 import check,once,read,sha,now,PR,PILOTS,atomic
from focus6 import bind6
import time,os


def run():
    folder=PR/"check4"
    folder.mkdir(exist_ok=True)
    home,grant=p.locate()
    driver=group6.build(home)
    prev=group7.code7(home,grant)[0]
    state=PR/"diff7"/prev.parent.name/"state.json"
    proof=prepare6.verify(home,grant)
    threads6.threads()
    s.BASE=PR/"confirm"
    tick=time.monotonic()
    def mark(stage,**kw):
        atomic(folder/"state.json",dict(at=now(),pid=os.getpid(),stage=stage,**kw))
    def ready(geo=False):
        while True:
            if (PR/"STOP").exists():raise InterruptedError("paused")
            check(time.monotonic()-tick<10800,"time limit")
            done=read(state)["stage"] in ("diagnosed","failed")
            if done and p.memory()>14 and (not geo or
                    (bind6.geom.WORK/"side60/L2/pads/passive.json").exists()):return
            time.sleep(6)
    with auto6.lock(folder/"lock"):
        try:
            mark("waiting")
            for i in [1,2,3,8,9]:
                ready()
                mark("repeat",i=i)
                rc.repeat(home,driver,proof,i,folder/str(i))
            mark("geometry")
            for full in [False,True]:
                for i in [10,4,5]:
                    ready(True)
                    mark("side60",i=i,direct=full)
                    s.one(home,proof,driver,i,"side60",full)
                    if i==4:
                        results=[read(s.BASE/"side60"/(str(j)+("d" if full else ""))/"accepted.json")["rows"] for j in (10,4)]
                        diff=s.accept6.compare(*results)
                        print("levels",diff,flush=True)
                        check(diff["ratio"]<=1,"side60 mesh")
            mark("passed")
        except Exception as x:
            mark("failed",reason=str(x))
            raise

if __name__=="__main__":run()
