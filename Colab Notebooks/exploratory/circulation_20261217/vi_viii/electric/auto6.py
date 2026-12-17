"""Автономная выдача VI. Неизменные допуски, независимая проверка и продолжение."""
import pilot6 as p
from pilot6 import (PR,N,HERE,PILOTS,ROOT,EXE,check,sha,read,digest,now,memory,other,atomic,
                    once,validate,encode,os,sys,psutil,time,shutil)
import accept6, prepare6, group6
import datetime, csv, io, msvcrt, hashlib, subprocess
from pathlib import Path
from contextlib import contextmanager


def groups(grant):
    raw=group6.groups(grant)
    order=["U1_M_T4_R100","U1_M_A_T4_R200","U2_S_A","U3_P_2026-10-22_unmarked_007",
           "U2_P_2026-10-05_unspecified_014","U1_M_T4_R200","U1_M_A_T4_R100",
           "U1_S_T4","U1_S_A","U2_S_T4","U3_S_A","U3_S_T4"]
    def rank(g):
        name=g.rsplit("_L",1)[0].removesuffix("_passive")
        return (order.index(name) if name in order else len(order),name,0 if "_L2_" in g else 1,g)
    return {g:sorted(raw[g]) for g in sorted(raw,key=rank)}


def identity(home,grant):
    driver=group6.build(home)
    names=["pilot6.py","prepare6.py","accept6.py","group6.m.in","group6.py","auto6.py","export6.py"]
    return dict(engine="VI",scope=home.name,driver=sha(driver),iv=sha(group6.IV),
          programs={name:sha(HERE/name) for name in names},inventory=sha(home/"verified.json"),
          groups=groups(grant),matlab=sha(EXE))


def live():
    return [x.pid for x in psutil.process_iter(["name"]) if (x.info["name"] or "").lower()=="matlab.exe"]


@contextmanager
def lock(path):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("a+b") as f:
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        yield


def reserve(stage,folder,msg):
    # Один процесс на серию, максимум два своих MATLAB. Внешние процессы не трогаем.
    start=time.monotonic()
    key=PR/"shared"
    key.mkdir(exist_ok=True)
    while True:
        check(time.monotonic()-start<7*86400,"resource timeout")
        if (PR/"STOP").exists() or (folder/"STOP").exists():raise InterruptedError("STOP")
        try:
            with lock(key/"lock"):
                valid={}
                for item in key.glob("*.json"):
                    state=read(item)
                    try:
                        proc=psutil.Process(state["owner"])
                        if state["active"] and proc.create_time()==state["created"]:
                            valid[item.stem]=[ch.pid for ch in proc.children(recursive=True)]
                    except psutil.Error:pass
                check(stage not in valid,"double issue")
                seen={pid for ids in valid.values() for pid in ids}
                other_matlab=any(pid not in seen for pid in live())
                available=memory()
                enough=available>=(20 if valid else 12)
                if enough and not other_matlab and len(valid)<2 and shutil.disk_usage(HERE).free>20*2**30:
                    receipt=key/(stage+".json")
                    atomic(receipt,dict(owner=os.getpid(),created=psutil.Process().create_time(),active=True))
                    return receipt
        except PermissionError:
            pass
        msg("resources")
        time.sleep(20)


def release(receipt):
    info=read(receipt)
    check(info["owner"]==os.getpid(),"lease")
    atomic(receipt,dict(info,active=False))


def event(folder,x):
    with (folder/"events.jsonl").open("ab") as f:f.write(encode(dict(at=now(),**x)))


def store_raw(src,dst):
    b=src.read_bytes()
    if not dst.exists():
        target=dst.with_suffix(".ready")
        target.write_bytes(b)
        target.replace(dst)
    check(dst.read_bytes()==b,"conflicting answer")


def verify_input(home,proof,k):
    folder=home/k
    expected=proof["packets"][k]
    check(sha(folder/"request.json")==expected["input"] and
          sha(folder/"steps.json")==expected["steps"],"request changed "+k)
    return read(folder/"request.json")


def finish_one(home,grant,proof,k,driver):
    r=verify_input(home,proof,k)
    folder=home/k
    receipt=validate(folder,r)
    ans=read(folder/"response.json")
    if k not in PILOTS:
        check(ans["group_sha"]==sha(driver) and ans["shared"] is True and
              all(row["qc"]["shared"] is True and row["qc"]["identity"]<1.e-7 for row in ans["rows"]),"operator")
    check(r["leads"]==grant["permits"][k]["leads"] and r["record_id"]==grant["permits"][k]["record"],"contact source")
    return receipt


def pairs(home,keys):
    """Фиксируем расхождение, не подменяем непринятый ответ лучшей сеткой."""
    out=[]
    for k in keys:
        controls=[]
        if "_L1_" in k:controls.append(("mesh",k.replace("_L1_","_L2_")))
        if "_Q1024" in k:controls.append(("quadrature",k.replace("_Q1024","_Q4096")))
        if k.endswith("_overlap"):controls.append(("overlap",k.removesuffix("_overlap")))
        if k.endswith("_passive"):controls.append(("passive",k.removesuffix("_passive")))
        for kind,b in controls:
            second=home/b/"accepted.json"
            if not second.exists():continue
            a1=read(home/k/"accepted.json")["rows"]
            a2=read(second)["rows"]
            result=accept6.compare(a1,a2)
            out.append(dict(first=k,second=b,kind=kind,**result,within=kind=="passive" or result["ratio"]<=1))
    return out


def run_group(home,grant,proof,driver,folder,g,keys,i,mark):
    rec=folder/(f"g{i:03}.json")
    if rec.exists():
        old=read(rec)
        check(old["group"]==g and set(old["receipts"])==set(keys),"wrong group")
        for k in keys:
            finish_one(home,grant,proof,k,driver)
            check(sha(home/k/"accepted.json")==old["receipts"][k],"group changed")
        return old
    unfinished=[k for k in keys if not (home/k/"response.json").exists()]
    check(not set(unfinished).intersection(PILOTS),"incomplete control")
    elapsed=0.
    if unfinished:
        lease=reserve("VI",folder,mark)
        try:
            for trial in range(2):
                active=PR/"work6"/folder.name[:12]/f"g{i:03}_{time.time_ns()}"
                active.mkdir(parents=True)
                files=[]
                for j,k in enumerate(unfinished):
                    r=verify_input(home,proof,k)
                    f=active/f"{j:02}"
                    f.mkdir()
                    once(f/"request.json",r)
                    files.append(f/"request.json")
                try:
                    def heartbeat(pid,secs,low):
                        if int(secs)%12<2:mark("solving",child=pid,elapsed=round(secs,1),min_gib=low)
                    group6.launch(active,driver,files,heartbeat)
                    elapsed=read(active/"elapsed.json")["seconds"]
                    break
                except ValueError as exc:
                    log=(active/"console.log").read_text(encoding="utf-8",errors="replace").lower()
                    startup=("startup error" in log or "license" in log or not log.strip())
                    event(folder,dict(group=g,trial=trial,reason=str(exc)))
                    if trial or not startup or any((f.parent/"response.json").exists() for f in files):raise
                    time.sleep(45)
            for k,f in zip(unfinished,files,strict=True):
                x=f.parent/"response.json"
                payload=read(x)
                p.kernel.decode(read(f),payload)
                check(payload["group_sha"]==sha(driver),"unverified code")
            for k,f in zip(unfinished,files,strict=True):
                store_raw(f.parent/"response.json",home/k/"response.json")
        finally:release(lease)
    receipts={};worst=0.;recip=0.
    for k in keys:
        d=finish_one(home,grant,proof,k,driver)
        receipts[k]=sha(home/k/"accepted.json")
        worst=max(worst,d["residual"])
        recip=max(recip,d["reciprocity"])
    checks=pairs(home,keys)
    result=dict(group=g,seconds=elapsed,receipts=receipts,comparisons=checks,finish=now(),
                residual=worst,reciprocity=recip,held=sorted({k for x in checks if not x["within"]
                                                          for k in (x["first"],x["second"])}))
    once(rec,result)
    event(folder,dict(group=g,accepted=len(receipts),seconds=elapsed,held=result["held"]))
    return result


def controller(mode,expected):
    import export6
    home,grant=p.locate()
    proof=prepare6.verify(home,grant)
    plan=identity(home,grant)
    code=digest(plan)
    print(code,flush=True)
    if mode=="plan":return
    check(expected==code and mode in ("run","follow"),"wrong signature")
    folder=home/"full"/code
    folder.mkdir(exist_ok=True,parents=True)
    driver=group6.build(home)
    once(folder/"plan.json",plan)
    status=folder/"status.json"
    state=dict(pid=os.getpid(),started=now(),version=code,total=1728,groups=251,done=0,passed_groups=0)
    def mark(stage,**kw):
        atomic(status,dict(state,stage=stage,updated=now(),available_gib=memory(),**kw))
    with lock(folder/"lock"):
        try:
            start=time.monotonic()
            while mode=="follow":
                if (PR/"STOP").exists() or (folder/"STOP").exists():raise InterruptedError("STOP")
                x,y=read(home/"pilot_status.json"),read(driver.parent/"status.json")
                check(x["stage"] not in ("failed","paused") and y["stage"] not in ("failed","paused"),"pilot failure")
                if x["stage"]=="ready_for_review" and y["stage"]=="passed":break
                check(time.monotonic()-start<2*86400,"pilot timeout")
                mark("controls",direct=x.get("done"),cross=y.get("done"))
                time.sleep(20)
            mark("verifying")
            direct=accept6.require(home,grant)
            cross=group6.compare_all(home,driver)
            check(direct["total"]==cross["n"]==99 and cross["max_t"]<1.e-7,"approval")
            check(digest(identity(home,grant))==code and p.versions()==grant["inputs"],"code changed")
            for k in PILOTS:finish_one(home,grant,proof,k,driver)
            once(folder/"admit.json",dict(version=code,checks=digest(direct),agreement=digest(cross)))
            state.update(done=len(PILOTS),held=0)
            used=set(PILOTS)
            stats={}
            holds=set()
            for i,(g,keys) in enumerate(plan["groups"].items()):
                if (PR/"STOP").exists() or (folder/"STOP").exists():raise InterruptedError("STOP")
                check(all(sha(HERE/f)==s for f,s in plan["programs"].items()) and sha(p.CORE)==p.CORE_SHA,
                      "solver changed")
                state.update(current=g,index=i)
                mark("review")
                result=run_group(home,grant,proof,driver,folder,g,keys,i,mark)
                stats[g]=result["seconds"]
                used.update(keys)
                holds.update(result["held"])
                durations=[t for t in stats.values() if t>0]
                estimate=(251-len(stats))*sum(durations)/len(durations) if len(durations)>=4 else None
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
    controller(sys.argv[1],sys.argv[2] if len(sys.argv)==3 else None)
