"""ЭС3.7. Исходные разрешения, проверка уточнённых семейств и отдельная очередь VI."""
import pilot6 as p,group7
import group6,auto6,accept6,prepare6,export6,supp6,threads6
from pilot6 import (PR,N,HERE,PILOTS,check,sha,read,digest,now,memory,atomic,
                    once,validate,encode,os,sys,time)
from focus6 import bind6,connected6
from functools import lru_cache


def family(req):
    if req["subject"]=="U1" and "R100" in req["leads"]:return "back100"
    if req["subject"]=="U3" and "B60" in req["leads"]:return "side60"
    return None


def revised(origin):
    home=PR/"rev6"/origin.name
    home.mkdir(exist_ok=True,parents=True)
    return home


def inputs(people):
    old,grant=p.locate()
    source=prepare6.verify(old,grant)
    home=revised(old)
    once(home/"scope.json",grant)
    pads=lru_cache(None)(connected6.pair)
    for person in people:
        todo={k:v for k,v in grant["permits"].items() if k.startswith(person+"_")}
        index={}
        for k,perm in todo.items():
            r=auto6.verify_input(old,source,k)
            f=family(r)
            dest=home/k
            dest.mkdir(exist_ok=True)
            steps=read(old/k/"steps.json")
            if not f:
                req=r
            elif r["leads"]==["B60","A22"]:
                req,steps=connected6.connected(r,pads(r["level"]))
            else:
                req,steps=bind6.corrected(r,f)
            check(req["id"]==digest({x:y for x,y in req.items() if x!="id"}) and
                  all(r[x]==req[x] for x in r if x not in ("nodes","files","id")),"protocol")
            check(req["leads"]==perm["leads"] and req["record_id"]==perm["record"] and
                  all(perm[x] for x in ("approved","shown","release")),"permission")
            once(dest/"request.json",req)
            once(dest/"steps.json",steps)
            index[k]=dict(input=digest(req),steps=digest(steps),family=f,source=source["packets"][k]["input"])
        flag=dict(index=index,program=sha(__file__),pad=sha(connected6.__file__),binding=sha(bind6.__file__))
        once(home/(person+".json"),flag)
        print(person,len(index),sum(bool(v["family"]) for v in index.values()),flush=True)


def collect(home,grant):
    original=PR/"runs"/home.name
    source=prepare6.verify(original,grant)
    allrows={}
    for person in ("U1","U2","U3"):
        doc=read(home/(person+".json"))
        check(doc["program"]==sha(__file__) and doc["pad"]==sha(connected6.__file__) and
              doc["binding"]==sha(bind6.__file__),"builder")
        allrows.update(doc["index"])
    check(set(allrows)==set(grant["permits"]) and len(allrows)==1728,"inventory")
    proof=dict(version=home.name,packets=allrows,parent=sha(original/"verified.json"))
    for k,item in allrows.items():
        check(item["source"]==source["packets"][k]["input"],"origin")
        r=auto6.verify_input(home,proof,k)
        check(family(r)==item["family"] and (bool(item["family"])==(item["input"]!=item["source"])),"revision")
    once(home/"verified.json",proof)
    return proof


def controls(home,grant,proof):
    old=PR/"runs"/home.name
    check(read(PR/"check4/state.json")["stage"]==read(PR/"recheck/state.json")["stage"]=="passed","repeats")
    driver=group6.build(home)
    for i,k in enumerate(PILOTS):
        f=proof["packets"][k]["family"]
        direct=PR/"confirm"/f/(str(i)+"d") if f else old/k
        fast=PR/"confirm"/f/str(i) if f else PR/"check4"/str(i)
        d=home/k
        r=auto6.verify_input(home,proof,k)
        alt=driver.parent/k
        alt.mkdir(exist_ok=True)
        for folder in (direct,fast):
            check(sha(folder/"steps.json")==sha(d/"steps.json"),"same volume steps")
            validate(folder,r)
        auto6.store_raw(direct/"response.json",d/"response.json")
        once(d/"time.json",read(direct/("elapsed.json" if f else "time.json")))
        validate(d,r)
        for name in ("request.json","steps.json","response.json","elapsed.json"):
            auto6.store_raw(fast/name,alt/name)
        group6.cross(home,driver,k)
    once(home/"pilot_status.json",dict(stage="ready_for_review",done=len(PILOTS)))
    cross=group6.compare_all(home,driver)
    result=accept6.require(home,grant)
    check(result["total"]==cross["n"]==99 and cross["max_t"]<1.e-7 and
          all(v["sign_disagreements"]==0 for k,v in result["checks"].items() if k!="U3_passive"),"control")
    return result,cross


def plan(home,grant):
    obj=auto6.identity(home,grant)
    extra=["revision6.py","threads6.py","../focus6/connected6.py","../focus6/bind6.py","../focus6/nested6.py",
           "../focus6/bounded6.py","supp6.py","recheck6.py","again6.py"]
    obj["programs"].update({x:sha(HERE/x) for x in extra})
    obj.update(revision="ЭС3.7",changed={k:v["family"] for k,v in read(home/"verified.json")["packets"].items() if v["family"]})
    return obj


def run(expected):
    old,grant=p.locate()
    home=revised(old)
    proof=collect(home,grant)
    direct,cross=controls(home,grant,proof)
    driver=group6.build(home)
    agenda=plan(home,grant)
    code=digest(agenda)
    print(code,len(agenda["changed"]),flush=True)
    if not expected:return
    check(code==expected,"signature")
    folder=home/"full"/code
    folder.mkdir(exist_ok=True,parents=True)
    once(folder/"plan.json",agenda)
    status=folder/"status.json"
    state=dict(pid=os.getpid(),started=now(),version=code,total=1728,groups=251,done=len(PILOTS),passed_groups=0)
    def mark(stage,**kw):
        atomic(status,dict(state,stage=stage,updated=now(),available_gib=memory(),**kw))
    with auto6.lock(folder/"lock"):
        try:
            threads6.threads()
            mark("ready")
            once(folder/"admit.json",dict(version=code,checks=digest(direct),agreement=digest(cross)))
            used=set(PILOTS)
            holds=set()
            durations=[]
            for i,(g,keys) in enumerate(agenda["groups"].items()):
                if (PR/"STOP").exists() or (folder/"STOP").exists():raise InterruptedError("STOP")
                check(all(sha(HERE/f)==s for f,s in agenda["programs"].items()) and sha(p.CORE)==p.CORE_SHA,
                      "solver changed")
                state.update(current=g,index=i)
                mark("review")
                result=auto6.run_group(home,grant,proof,driver,folder,g,keys,i,mark)
                used.update(keys)
                holds.update(result["held"])
                if result["seconds"]>0:durations.append(result["seconds"])
                estimate=(250-i)*sum(durations)/len(durations) if len(durations)>=4 else None
                state.update(passed_groups=i+1,done=len(used),held=len(holds),estimated_seconds=estimate)
                mark("accepted")
                print(now(),g,len(used),len(holds),flush=True)
            check(used==set(grant["permits"]) and p.versions()==grant["inputs"],"completion")
            mark("collect")
            report=export6.compile6(home,grant,proof,driver,folder)
            mark("finished" if not report["held"] else "finished_with_holds",summary=report)
        except InterruptedError:
            mark("paused")
        except Exception as exc:
            mark("failed",reason=str(exc))
            raise


if __name__=="__main__":
    if sys.argv[1]=="prepare":inputs(sys.argv[2:])
    elif sys.argv[1]=="plan":run(None)
    elif sys.argv[1]=="run":run(sys.argv[2])
    else:raise ValueError("mode")
