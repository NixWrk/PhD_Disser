"""Проверка новых площадок, итогов и архива пересчёта."""
import queue18 as q
from queue18 import ROOT, JOBS, check, sha, read, atomic, now
import surface, export6
import time, sys


def collect():
    six,seven,held=set(),set(),set()
    files=[]
    for (_,key),ks in q.GROUPS.items():
        first=JOBS/(key+".json")
        if not first.is_file():
            continue
        data=read(first)
        check(data["stage"]==0 and set(data["answers"])==set(ks) and set(data["held"])<=set(ks),"scope")
        check(not six.intersection(ks),"duplicate")
        six.update(ks)
        held.update(data["held"])
        files.append(first)
        for k,h in data["answers"].items():
            d=q.HOME/k
            check(sha(d/"accepted.json")==h,"VI")
            files.extend(d/f for f in ("request.json","response.json","accepted.json","transfer.json","steps.json"))
        for level in [1,2]:
            path=JOBS/(key+"_v7_"+str(level)+".json")
            if not path.is_file():
                continue
            r=read(path)
            check(r["stage"]==level and set(r["answers"])=={k for k in ks if f"_L{level}_" in k and k not in held},"scope VII")
            files.append(path)
            for k,blocks in r["answers"].items():
                check(set(blocks)==set(q.BLOCKS) and k not in seven,"blocks")
                seven.add(k)
                for block,h in blocks.items():
                    d=q.SEVEN/k/block
                    check(sha(d/"accepted.json")==h and sha(d/"response.json")==read(d/"accepted.json")["response"],"VII")
                    files.extend(d/f for f in ("request.json","response.json","accepted.json"))
    check(seven<=six-held and six<=q.HELD,"identity")
    return dict(VI=len(six),held=len(held),VII=len(seven),pending6=len(q.HELD-six),pending7=len(six-held-seven)),files


def finish():
    q.checksource()
    status,files=collect()
    check(status["pending6"]==status["pending7"]==0 and len(list(JOBS.glob("*.json")))==3*len(q.GROUPS),"pending")
    files.append(ROOT/"plan.json")
    for group in q.grid.FAM:
        files.append(ROOT/("surface_"+group+".csv"))
        for level in (1,2):
            loc,_=q.grid.loadgrid(q.grid.FAM[group][0],group,level)
            files.extend(loc/f for f in ("ready.json","pads/report.json","parts.json"))
        if not group.startswith("p"):
            files.append(q.grid.path(group,0)/"ready.json")
    files.extend(ROOT/f for f in ["study.csv","movement.csv","causes.csv","surface_U1.csv","surface_U3.csv"])
    files.extend(ROOT.glob("inherit/*/*.json"))
    check(len(list(ROOT.glob("inherit/*/difference.json")))==18,"controls")
    entries=[(f.relative_to(ROOT).as_posix(),f) for f in files]
    entries.extend(("code/"+f.name,f) for f in sorted(ROOT.parent.glob("*.py")))
    key="VI_VII_20261218_"+sha(ROOT/"plan.json")[:12]
    result=export6.archive(ROOT,key,entries)
    check(result["stored"] and result["storage_sha"]==result["sha256"],"archive")
    atomic(ROOT/"complete.json",dict(status,at=now(),archive=result))


def watch():
    with q.auto6.lock(ROOT/"watch.lock"):
        while not (ROOT/"STOP").exists():
            for name in q.grid.FAM:
                state=ROOT/name/"state.json"
                if not state.is_file() or read(state)["stage"]!="ready":
                    continue
                if not (ROOT/("surface_"+name+".csv")).is_file() and q.p.memory()>16:
                    surface.run(name)
            n=len(list(JOBS.glob("*.json")))
            if n==3*len(q.GROUPS) and all((ROOT/('surface_'+k+'.csv')).is_file() for k in q.grid.FAM):
                finish()
                return
            if n!=3*len(q.GROUPS) and all((ROOT/f"worker{k}.json").exists() and read(ROOT/f"worker{k}.json")["stage"] in
                   ("failed","finished_with_holds","finished","paused") for k in [1,2,3]):
                raise ValueError("incomplete")
            time.sleep(60)


if __name__=="__main__":
    if sys.argv[1]=="watch":
        watch()
    else:
        print(collect()[0])
        print("errors",len(list(JOBS.glob("*.err"))))
