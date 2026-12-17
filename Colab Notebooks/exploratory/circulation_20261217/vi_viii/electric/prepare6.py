"""VI. Повторная сверка семи сеток и формирование входов без решения поля."""
from pilot6 import (N,HERE,PR,PLAN,read,sha,check,once,digest,now,atomic,kernel,q,
                    packet,versions,locate,memory,os,time,PILOTS)
from collections import defaultdict
from copy import deepcopy


def with_pad(model,pad,permission,grid):
    """Геометрия проверена prepare_one, площадка и назначение — audit и ticket."""
    r=deepcopy(model["request"])
    check(all(permission[k] is True for k in ("release","approved","shown")) and
          permission["scope"]=="VI" and pad["verified"] and
          (pad["subject"],pad["level"],pad["mesh_sha"])==(r["subject"],r["level"],r["files"]["mesh"]["sha"]) and
          pad["device"]==r["device"]=="Scorpion" and pad["frequency"]==r["frequency"]==100000 and
          grid["parts_sha"]==r["files"]["parts"]["sha"] and pad["record_id"]==permission["record"] and
          pad["leads"]==permission["leads"],"pad identity")
    kernel.check_session(pad["subject"],pad["leads"],pad["record_id"])
    check(pad["subject"]!="U1" or "T3" not in pad["leads"],"cut")
    ports=kernel.check_ports(pad["leads"],pad["ports"])
    r.update(record_id=pad["record_id"],leads=pad["leads"],ports=ports.tolist())
    r["files"]["pads"]=kernel.file_info(pad["path"],pad["sha"])
    r.pop("id")
    r["id"]=digest(r)
    return r


def verify(home,grant):
    proof=read(home/"verified.json")
    check(proof["version"]==home.name==digest(grant) and proof["builder"]==sha(__file__) and
          set(proof["packets"])==set(grant["permits"]) and grant["inputs"]==versions(),"verification")
    return proof


def make(home,grant):
    if (home/"verified.json").exists():return verify(home,grant)
    tickets=read(PLAN)["tickets"]
    work,_,_=q.matrix()
    sets={w["set_id"]:w for w in work}
    grouped=defaultdict(list)
    for k,t in tickets.items():
        b=t["batch"]
        grouped[(b["anchor"][:2],t["group"],b["level"])].append(k)
    check(set(grouped)==set(q.GRIDS),"grids")
    proof=dict(version=home.name,builder=sha(__file__),packets={},direct=[],grids=[])
    status=home/"prepare.json"
    def mark(stage,**kw):
        atomic(status,dict(stage=stage,pid=os.getpid(),done=len(proof["packets"]),updated=now(),**kw))
    try:
        for spec,keys in grouped.items():
            while memory()<5:
                mark("waiting",grid=spec)
                time.sleep(20)
            mark("verifying",grid=spec)
            pads,logs=q.audit(*spec)
            proof["grids"].extend(logs)
            location,geo,grid,report=q.packets(*spec)
            check(digest(pads)==digest(report["sets"]),"changed pads")
            templates={}
            for k in sorted(keys,key=lambda a:(a not in PILOTS,a)):
                if (PR/"STOP").exists():raise InterruptedError("STOP")
                t=tickets[k]
                b=t["batch"]
                perm=grant["permits"][k]
                w=sets[b["set_id"]]
                check(digest(t)==perm["ticket_sha"] and perm["batch_id"]==b["batch_id"]==k and
                      q.ticket(b,w,{spec:pads},t["program"])==t,"ticket "+k)
                template=b["anchor"],b["points"],b["policy"]
                if template not in templates or k in PILOTS:
                    model=q.prepare_one(k,perm)
                    check(model["status"]=="ready" and not model["reasons"],"request "+k)
                    templates.setdefault(template,model)
                    proof["direct"].append(k)
                obj=templates[template]
                req=with_pad(obj,pads[t["placement"]],perm,grid)
                check((req["anchor"],req["points"],req["policy"])==template and req["level"]==spec[2],"template")
                if k in proof["direct"]:
                    check(req==model["request"] and obj["steps"]==model["steps"],"direct preparation mismatch")
                f=home/k
                # Прямые контроли самостоятельно создают свои входы.
                if k not in PILOTS:
                    f.mkdir(exist_ok=True)
                    once(f/"request.json",req)
                    once(f/"steps.json",obj["steps"])
                proof["packets"][k]=dict(input=digest(req),steps=digest(obj["steps"]))
            print(now(),spec,len(keys),len(templates),flush=True)
        check(len(proof["packets"])==1728 and len(proof["grids"])==24 and
              versions()==grant["inputs"],"final counts")
        once(home/"verified.json",proof)
        mark("ready",direct=len(proof["direct"]))
    except Exception as exc:
        mark("failed",reason=str(exc))
        raise
    return verify(home,grant)


if __name__=="__main__":
    import msvcrt
    home,grant=locate()
    with (home/"verify.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        make(home,grant)
