"""Контроли VI. Короткие каталоги TEMP, приёмка и перекрёстная проверка."""
import pilot6 as p,group6,auto6,accept6,prepare6
from pilot6 import (PR,N,HERE,PILOTS,ROOT,EXE,check,sha,read,digest,now,memory,other,atomic,
                    once,validate,encode,os,sys,psutil,time,shutil,subprocess,kernel,environment,quote)
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED


def solve(home,grant,k,proof,driver,cross=False):
    d=home/k
    req=p.packet(d,grant,k)
    auto6.verify_input(home,proof,k)
    work=PR/"ctrl"/str(time.time_ns())
    work.mkdir(parents=True)
    file=work/"request.json"
    once(file,req)
    if cross:
        ref=validate(d,req)
        alt=driver.parent/k
        alt.mkdir(exist_ok=True)
        once(alt/"request.json",req)
        once(alt/"steps.json",read(d/"steps.json"))
        if not (alt/"response.json").exists():
            group6.launch(work,driver,[file])
            kernel.decode(req,read(work/"response.json"))
            auto6.store_raw(work/"response.json",alt/"response.json")
            once(alt/"elapsed.json",read(work/"elapsed.json"))
        return group6.cross(home,driver,k)
    if not (d/"response.json").exists():
        line=f"addpath({quote(kernel.DRIVER.parent)});size6({quote(file)});"
        t=time.monotonic()
        with (work/"console.log").open("ab") as log:
            proc=subprocess.Popen([str(EXE),"-wait","-logfile",str(work/"matlab.log"),"-batch",line],
                    cwd=ROOT,env=environment(work),stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            low=memory()
            while proc.poll() is None:
                low=min(low,memory())
                check(time.monotonic()-t<7200,"timeout")
                time.sleep(3)
        check(proc.returncode==0,"MATLAB direct "+work.name)
        kernel.decode(req,read(work/"response.json"))
        auto6.store_raw(work/"response.json",d/"response.json")
        atomic(d/"time.json",dict(seconds=time.monotonic()-t,finish=now(),min_memory=low))
    return validate(d,req)


def run():
    home,grant=p.locate()
    driver=group6.build(home)
    proof=prepare6.verify(home,grant)
    direct=home/"pilot_status.json"
    alt=driver.parent/"status.json"
    def mark(stage,**kw):
        base=dict(stage=stage,pid=os.getpid(),updated=now(),total=len(PILOTS),**kw)
        atomic(direct,dict(base,done=sum((home/k/"accepted.json").exists() for k in PILOTS)))
        atomic(alt,dict(base,done=sum((driver.parent/k/"comparison.json").exists() for k in PILOTS)))
    with auto6.lock(home/"lock"),auto6.lock(driver.parent/"lock"),auto6.lock(home/"helper.lock"):
        check(not other(),"MATLAB already running")
        for f in [direct,alt]:
            a=read(f)
            once(f.parent/("prior_"+str(a["pid"])+".json"),a)
        plan=[(k,False) for k in PILOTS]+[(k,True) for k in PILOTS]
        try:
            active={}
            with ThreadPoolExecutor(2) as pool:
                while plan or active:
                    if (PR/"STOP").exists():mark("paused");return
                    if plan and len(active)<2 and memory()>(22 if active else 11) and shutil.disk_usage(HERE).free>20*2**30:
                        k,c=plan[0]
                        if not c or (home/k/"accepted.json").exists():
                            plan.pop(0)
                            active[pool.submit(solve,home,grant,k,proof,driver,c)]=(k,c)
                    mark("checking",running=list(active.values()),free=memory())
                    if not active:time.sleep(10);continue
                    completed,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
                    for job in completed:
                        k,c=active.pop(job)
                        v=job.result()
                        print(now(),k,"cross" if c else "direct",v["residual"],flush=True)
            mark("verifying")
            result=group6.compare_all(home,driver)
            atomic(alt,dict(stage="passed",done=len(PILOTS),updated=now(),pid=os.getpid(),max_t=result["max_t"]))
            atomic(direct,dict(stage="ready_for_review",done=len(PILOTS),updated=now(),pid=os.getpid()))
            d=accept6.evaluate(home,grant)
            once(home/"direct.json",d)
            print("original checks",d["passed"],d["checks"],flush=True)
        except Exception as x:
            mark("failed",reason=str(x))
            raise
if __name__=="__main__":run()
