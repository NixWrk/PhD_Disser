"""VII. Контроль взаимодействия размера и положения по принятой опоре VI."""
from pilot6 import (N,HERE,PR,EXE,ROOT,PILOTS,sha,read,digest,now,memory,other,check,
                    quote,environment,once,atomic,locate,validate)
from accept6 import reference
from group6 import build
from motion7.api7 import prepare7
from runner7.adapter7 import DRIVER,make7,compare6,decode7
from runner7.contrast7 import contrast7,curvature7
import subprocess,os,psutil,time,shutil


def pins():
    return {f:sha(N/f) for f in ("motion7/api7.py","motion7/geometry7.py","motion7/build7.py",
            "runner7/adapter7.py","runner7/driver7.m","runner7/plan7.py","runner7/contrast7.py",
            "electric/direct7.py")}


def parent(folder):
    req=read(folder/"request.json")
    check((folder/"accepted.json").is_file(),"parent VI not accepted")
    meta=validate(folder,req)
    return req,read(folder/"response.json"),meta


def proof(folder,src):
    req=read(folder/"request.json")
    a=folder/"response.json"
    h=sha(a)
    out=read(a)
    r6,a6,meta=parent(src)
    check(folder.parent.name==req["batch_id"]==src.name and folder.name==req["block"],"folder identity")
    rows=decode7(req,out)
    checks=compare6(r6,a6,req,out)
    check(sha(a)==h and digest(req)==sha(folder/"request.json"),"response changed")
    if req["block"]=="z6":
        channels,gaps=contrast7(rows)
    else:
        channels,gaps=curvature7(rows),[]
    result=dict(input=digest(req),response=h,answer6=meta["response"],checks=checks,
        max_error_ohm=max(x["max_error_ohm"] for x in checks),rows=rows,channels=channels,gaps=gaps,
        residual=max(s["qc"]["system_relative_residual"] for s in out["rows"]),
        reciprocity=max(s["qc"]["reciprocity_ohm"] for s in out["rows"]))
    once(folder/"accepted.json",result)
    return result


def direct_id(home,grant):
    k=PILOTS[0]
    for i,item in enumerate(PILOTS[:2]):
        _,_,meta=parent(home/item)
        check(all(x["same"] and x["max_error"]<=1 for x in reference(i,meta["rows"])),"U1 control")
        c=read(build(home).parent/item/"comparison.json")
        check(c["max_t"]<1.e-7 and c["direct"]==meta["response"],"U1 cross")
    perm=grant["permits"][k]
    r6,_,_=parent(home/k)
    geo=prepare7(r6["anchor"],r6["level"],perm["group"],r6["points"],"z6")
    req=make7(r6,geo)
    check(req["batch_id"]==k and len(req["steps"])==15,"pilot")
    key=digest(dict(program=pins(),stage6=home.name,request=digest(req)))
    folder=home/"pilot7"/key/k/"z6"
    return folder,req


def launch():
    import msvcrt
    home,grant=locate()
    folder,req=direct_id(home,grant)
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/"request.json"
    once(file,req)
    status=folder.parents[1]/"progress.json"
    def mark(stage,**kw):
        atomic(status,dict(stage=stage,pid=os.getpid(),updated=now(),**kw))
    with (folder/"lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if not (folder/"response.json").exists():
                start=time.monotonic()
                while True:
                    if (PR/"STOP").exists():mark("paused");return
                    s=read(home/"pilot_status.json")
                    check(s["stage"] not in ("failed","paused"),"VI failed")
                    busy=other();own=False
                    try:
                        par=psutil.Process(s["child"])
                        if par.ppid()==s["pid"]:
                            ids={par.pid,*[ch.pid for ch in par.children(recursive=True)]}
                            own=all(x.pid in ids for x in psutil.process_iter(["name"])
                                    if (x.info["name"] or "").lower()=="matlab.exe")
                    except (psutil.Error,KeyError):pass
                    if (not busy or own) and memory()>=(19 if busy else 10) and shutil.disk_usage(HERE).free>20*2**30:
                        break
                    check(time.monotonic()-start<86400,"memory")
                    mark("waiting",free=memory())
                    time.sleep(10)
                check(digest(req)==sha(file) and sha(DRIVER)==req["driver"],"inputs")
                env=environment(folder)
                line=f"addpath({quote(DRIVER.parent)});driver7({quote(file)});"
                tic=time.monotonic()
                with (folder/"console.log").open("ab") as log:
                    p=subprocess.Popen([str(EXE),"-wait","-logfile",str(folder/"matlab.log"),"-batch",line],
                         cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                    while p.poll() is None:
                        mark("solving",child=p.pid,elapsed=round(time.monotonic()-tic,1),free=memory())
                        check(time.monotonic()-tic<7200,"timeout")
                        time.sleep(4)
                check(p.returncode==0,"MATLAB exit "+str(p.returncode))
                atomic(folder/"time.json",dict(seconds=time.monotonic()-tic,finish=now()))
            result=proof(folder,home/PILOTS[0])
            mark("passed",max_error=result["max_error_ohm"],residual=result["residual"])
        except Exception as exc:
            mark("failed",reason=str(exc))
            raise
if __name__=="__main__":launch()
