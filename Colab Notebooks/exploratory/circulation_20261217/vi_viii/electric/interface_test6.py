"""ЭС3.8. Проверки двух новых уровней и независимой сетки до основной серии."""
import pilot6 as p,group7,supp6 as s,threads6
from focus6 import interface6
import group6,prepare6,auto6,accept6
from pilot6 import PR,check,sha,read,once,atomic,now,memory,PILOTS
import os,time


def run():
    old,grant=p.locate()
    proof=prepare6.verify(old,grant)
    driver=group6.build(old)
    s.BASE=PR/"interface"
    s.bind6=interface6
    s.BASE.mkdir(exist_ok=True)
    threads6.threads()
    def mark(stage,**kw):
        atomic(s.BASE/"state.json",dict(stage=stage,at=now(),pid=os.getpid(),**kw))
    tic=time.monotonic()
    def ready(lev):
        flag=interface6.WORK/"side60"/f"L{lev}"/"pads/passive.json"
        while not flag.exists() or memory()<14:
            check(time.monotonic()-tic<3600,"time")
            if (PR/"STOP").exists():raise InterruptedError("paused")
            time.sleep(10)
    with auto6.lock(s.BASE/"lock"):
        try:
            rows=[]
            for i,lev in [(10,1),(4,2)]:
                mark("waiting",i=i)
                ready(lev)
                mark("diagnostic",i=i)
                rows.append(s.one(old,proof,driver,i,"side60"))
            other=read(PR/"confirm/side60/4/accepted.json")["rows"]
            checks=dict(levels=accept6.compare(*rows),alternate=accept6.compare(other,rows[1]))
            once(s.BASE/"comparison.json",checks)
            print(checks,flush=True)
            if not all(x["ratio"]<=1 and not x["sign_disagreements"] for x in checks.values()):
                mark("hold",checks=checks)
                return
            mark("passive")
            s.one(old,proof,driver,5,"side60")
            for i in [10,4,5]:
                if (PR/"STOP").exists():raise InterruptedError("paused")
                mark("direct",i=i)
                s.one(old,proof,driver,i,"side60",True)
            mark("passed",checks=checks)
        except Exception as x:
            mark("failed",reason=str(x))
            raise

if __name__=="__main__":run()
