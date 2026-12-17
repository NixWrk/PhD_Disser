"""ЭС3.8. Допуск после независимого контроля границы жира. Исходные ответы неизменны."""
import pilot6 as p,group7,revision6 as base
import types,sys,os
from pilot6 import PR,PILOTS,check,read,sha,once,digest,HERE,N,validate
from focus6 import final_bind6 as endpoints,interface6
import group6,prepare6,auto6,accept6


def revised(origin):
    home=PR/"verified6"/origin.name
    home.mkdir(exist_ok=True,parents=True)
    return home


def inputs():
    old,grant=p.locate()
    initial=base.revised(old)
    parent=base.collect(initial,grant)
    home=revised(old)
    once(home/"scope.json",grant)
    refs={}
    for k,item in parent["packets"].items():
        r=auto6.verify_input(initial,parent,k)
        d=home/k
        d.mkdir(exist_ok=True)
        if item["family"]=="side60":
            original=read(old/k/"request.json")
            check(digest(original)==item["source"],"original")
            req,steps=endpoints.corrected(original)
            check(set(r)==set(req) and all(req[x]==r[x] for x in r if x not in ("nodes","files","id"))
                  and req["id"]==digest({x:y for x,y in req.items() if x!="id"}),"U3 variant")
            once(d/"request.json",req)
            once(d/"steps.json",steps)
            item=dict(item,input=digest(req),steps=digest(steps))
        else:
            for name in ("request.json","steps.json"):auto6.store_raw(initial/k/name,d/name)
        refs[k]=item
    check(sum(v["family"]=="side60" for v in refs.values())==32,"affected records")
    once(home/"verified.json",dict(version=home.name,packets=refs,parent=sha(initial/"verified.json"),
          supplier=sha(endpoints.__file__),selection=sha(interface6.__file__)))
    print("prepared",len(refs),flush=True)


def collect(home,grant):
    original=PR/"runs"/home.name
    source=prepare6.verify(original,grant)
    parent=base.revised(original)
    data=read(home/"verified.json")
    check(data["parent"]==sha(parent/"verified.json") and data["version"]==home.name==digest(grant) and
          data["supplier"]==sha(endpoints.__file__) and data["selection"]==sha(interface6.__file__),"origin")
    check(set(data["packets"])==set(source["packets"]) and len(data["packets"])==1728,"all permits")
    prev=read(parent/"verified.json")
    for k,item in data["packets"].items():
        r=auto6.verify_input(home,data,k)
        check(base.family(r)==item["family"] and item["source"]==source["packets"][k]["input"],"origin")
        check((item["input"]!=prev["packets"][k]["input"])==(item["family"]=="side60"),"side60 only")
        if item["family"]=="side60":
            check(r["files"]["mesh"]["sha"]==read(interface6.WORK/"side60"/f"L{r['level']}"/"ready.json")["sha"],"grid")
    return data


def controls(home,grant,proof):
    old=PR/"runs"/home.name
    check(read(PR/"check4/state.json")["reason"]=="side60 mesh" and
          read(PR/"recheck/state.json")["stage"]=="passed" and
          read(PR/"interface/state.json")["stage"]=="passed","repeats")
    driver=group6.build(home)
    for i,k in enumerate(PILOTS):
        f=proof["packets"][k]["family"]
        loc=PR/("interface" if f=="side60" else "confirm")
        direct=loc/f/(str(i)+"d") if f else old/k
        fast=loc/f/str(i) if f else PR/"check4"/str(i)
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
    alt=read(PR/"confirm/side60/4/accepted.json")["rows"]
    check(accept6.compare(alt,read(home/PILOTS[4]/"accepted.json")["rows"])["ratio"]<=1,"independent grid")
    return result,cross


def plan(home,grant):
    result=base.plan(home,grant)
    result["revision"]="ЭС3.8"
    result["programs"].update({x:sha(HERE/x) for x in ("final6.py","interface_test6.py",
        "../focus6/interface6.py","../focus6/final_bind6.py")})
    return result


# Сохраняем один исполнитель, меняются поставщики входов и контрольные ответы.
run=types.FunctionType(base.run.__code__,dict(base.run.__globals__,revised=revised,collect=collect,
                       controls=controls,plan=plan),"run")
family=base.family


if __name__=="__main__":
    if sys.argv[1]=="prepare":inputs()
    elif sys.argv[1]=="plan":run(None)
    elif sys.argv[1]=="run":run(sys.argv[2])
    else:raise ValueError("mode")
