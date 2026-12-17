"""Разложение полного оператора из IV и независимая сверка с size6."""
from pilot6 import (HERE,N,ROOT,PR,EXE,check,sha,read,digest,once,atomic,quote,environment,
        now,memory,other,kernel,PILOTS,validate,CORE_SHA,CORE,locate,encode)
import os, time, subprocess, shutil, sys, psutil
from collections import defaultdict
from pathlib import Path
import numpy as np
IV=N.parents[1]/"hidden_ct_20261215/motion_series/electric/heart4.m"
IV_SHA="0aeba033ae4024627f50aec07c7283b3206eb67933153783a372cdf216b1c7af"
DIRECT_SHA="b23da74034676244ff26a4150cfb519e1f0ae155b219a6e3ab8f1c6c0b8df827"
SRC=HERE/"group6.m.in"


def source():
    def code(path,h):
        b=path.read_bytes()
        from hashlib import sha256
        check(sha256(b).hexdigest()==h,path.name)
        return b.decode("utf8").replace("\r\n","\n")
    v=code(kernel.DRIVER,DIRECT_SHA)
    old=code(IV,IV_SHA)
    a=SRC.read_text(encoding="utf-8")
    a+="\n"+v[v.index("function [G,id]=regionGradient"):]
    a+="\n"+old[old.index("function [x,it]=iterate"):]
    return a.encode("utf8")


def build(home):
    from hashlib import sha256
    data=source()
    key=digest(dict(code=sha256(data).hexdigest(),program=sha(__file__),scope=home.name))
    folder=home/"check"/key
    folder.mkdir(exist_ok=True,parents=True)
    f=folder/"batch6.m"
    if not f.exists():
        with f.open("xb") as file:file.write(data)
    check(f.read_bytes()==data and sha(CORE)==CORE_SHA,"generated driver")
    return f


def groups(grant):
    # Разные сеансы, пассивные электроды и альтернативные сетки разделены.
    allgroups=defaultdict(list)
    source=read(N/"private/checked.json")["tickets"]
    for k,item in grant["permits"].items():
        t=source[k]
        check(item["ticket_sha"]==digest(t),"ticket")
        key=f'{t["placement"]}_L{t["batch"]["level"]}_{item["group"]}'
        allgroups[key].append(k)
    check(sum(map(len,allgroups.values()))==1728 and len(allgroups)==251,"groups")
    return dict(allgroups)


def launch(work,driver,reqs,tick=None):
    check(driver.read_bytes()==source(),"group version")
    jobs=[dict(file=str(f),sha=sha(f)) for f in reqs]
    spec=dict(jobs=jobs,code=sha(driver),core=CORE_SHA,driver=DIRECT_SHA,root=str(ROOT),version="VI.group.1")
    file=work/"bundle.json"
    once(file,spec)
    env=environment(work)
    line=f"addpath({quote(driver.parent)});batch6({quote(file)});"
    tic=time.monotonic()
    with (work/"console.log").open("ab") as log:
        proc=subprocess.Popen([str(EXE),"-wait","-logfile",str(work/"matlab.log"),"-batch",line],
                    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        low=memory()
        while proc.poll() is None:
            low=min(low,memory())
            if tick:tick(proc.pid,time.monotonic()-tic,low)
            if time.monotonic()-tic>7200:
                try:
                    children=psutil.Process(proc.pid).children(recursive=True)
                    for child in children:
                        if child.name().lower()=="matlab.exe":child.terminate()
                    proc.terminate()
                except psutil.NoSuchProcess:pass
                raise TimeoutError("group")
            time.sleep(2)
    check(proc.returncode==0,"MATLAB exit "+str(proc.returncode))
    check(sha(file)==digest(spec) and all(sha(j["file"])==j["sha"] for j in jobs),"bundle changed")
    atomic(work/"elapsed.json",dict(seconds=time.monotonic()-tic,min_memory=low,finish=now()))


def cross(home,driver,k):
    folder=home/k
    req=read(folder/"request.json")
    validate(folder,req)
    data=read(folder/"response.json")
    d=driver.parent/k
    d.mkdir(exist_ok=True)
    once(d/"request.json",req)
    once(d/"steps.json",read(folder/"steps.json"))
    if not (d/"response.json").exists():
        launch(d,driver,[d/"request.json"])
    fast=validate(d,req)
    ans=read(d/"response.json")
    check(ans["group_sha"]==sha(driver) and ans["shared"] is True,"group origin")
    errors=[float(np.max(np.abs(np.array(a["T"])-b["T"]))) for a,b in zip(data["rows"],ans["rows"],strict=True)]
    check(max(errors)<1.e-7,"full comparison")
    result=dict(batch=k,direct=sha(folder/"response.json"),fast=fast["response"],max_t=max(errors),
             residual=fast["residual"],reciprocity=fast["reciprocity"],time=read(d/"elapsed.json")["seconds"])
    once(d/"comparison.json",result)
    return result


def compare_all(home,driver):
    rows=[]
    for k in PILOTS:
        check((driver.parent/k/"comparison.json").exists(),"reference missing")
        rows.append(cross(home,driver,k))
    out=dict(comparisons=rows,code=sha(driver),n=len(rows)*9,max_t=max(x["max_t"] for x in rows))
    once(driver.parent/"agreement.json",out)
    return out


def follow():
    import msvcrt
    home,grant=locate()
    driver=build(home)
    groups(grant)
    print(driver.parent.name,flush=True)
    log=driver.parent/"status.json"
    start=time.monotonic()
    def mark(stage,**kw):
        atomic(log,dict(stage=stage,pid=os.getpid(),updated=now(),**kw))
    with (driver.parent/"lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            for i,k in enumerate(PILOTS):
                while not (driver.parent/k/"comparison.json").exists():
                    status=read(home/"pilot_status.json")
                    check(status["stage"] not in ("failed","paused"),"direct interrupted")
                    if (PR/"STOP").exists():mark("paused");return
                    check(time.monotonic()-start<86400,"cross timeout")
                    ok=(home/k/"accepted.json").exists()
                    busy=other()
                    free=memory()
                    # Не занимать ресурсы посторонних процессов MATLAB.
                    if busy:
                        known=set()
                        try:
                            parent=psutil.Process(status["child"])
                            if parent.ppid()==status["pid"]:
                                known.add(parent.pid)
                                known.update(x.pid for x in parent.children(recursive=True))
                        except (KeyError,psutil.Error):pass
                        own=all(x.pid in known for x in psutil.process_iter(["name"])
                            if (x.info["name"] or "").lower()=="matlab.exe")
                    else:own=True
                    if ok and own and free>=(19 if busy else 10) and shutil.disk_usage(HERE).free>20*2**30:
                        break
                    mark("waiting",batch=k,done=i,available=free)
                    time.sleep(12)
                mark("checking",batch=k,done=i)
                r=cross(home,driver,k)
                print(now(),k,r["max_t"],r["time"],flush=True)
            out=compare_all(home,driver)
            mark("passed",done=len(PILOTS),max_t=out["max_t"])
        except Exception as exc:
            mark("failed",reason=str(exc))
            raise
if __name__=="__main__":
    follow()
