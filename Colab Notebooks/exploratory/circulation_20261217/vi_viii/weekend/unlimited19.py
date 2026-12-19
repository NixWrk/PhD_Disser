"""Исполнение подготовленного плана на двух GPU. Контроль памяти и повтор при сбое CUDA."""
import os,sys,time,threading,subprocess
from pathlib import Path
import gpu18
from gpu18 import drive,pool

cv=threading.Condition()
active={}
last=-100.
limit=5
failed=False
cost={}
def available():
    used=sum(min(7,x.rss/pool.G) for x in pool.matlab() if x.rss>0.1*pool.G)
    free=pool.free()
    reserved=sum(s for card,s in active.values())
    return min(free+min(used,reserved),44)-reserved-8 if free>13 else 0

def free_card2():
    try:
        lines=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],timeout=5).splitlines()
        return int(lines[1])>9500
    except Exception:
        return False

def launch(args):
    global last,limit,failed
    if "--solve" not in args:
        return gpu18.original_cli(args)
    gid=args[args.index("--group-id")+1]
    d=drive.FIELD/"private"/name/"_jobs"/gid
    avoid=None
    for attempt in range(3):
        with cv:
            while True:
                if failed or (folder/"STOP").exists():
                    raise RuntimeError("stopped")
                slots={k:sum(a==k for a,s in active.values()) for k in (1,2)}
                choices=[1] if slots[1]<min(limit,4) else []
                if len(active)<limit and time.monotonic()-last>=7 and slots[2]<1 and free_card2():choices.append(2)
                if avoid in choices and len(choices)>1:choices.remove(avoid)
                if (choices and len(active)<limit and time.monotonic()-last>=7
                    and available()>=cost[gid]):
                    card=min(choices,key=slots.get)
                    active[gid]=(card,cost[gid])
                    last=time.monotonic()
                    print(drive.stamp(),gid,"GPU",card,"active",len(active),"free",round(pool.free(),1),flush=True)
                    break
                cv.wait(timeout=1.5)
        try:
            old=set(d.glob("*/console.log"))
            env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",CT_CARD=str(card))
            return subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).with_name("field_unlimited.py")),"field",*map(str,args[2:])],
                                  cwd=drive.N,env=env,capture_output=True,check=True,
                                  encoding="utf-8",errors="replace")
        except subprocess.CalledProcessError as exc:
            logs=set(d.glob("*/console.log"))-old
            with cv:
                if (attempt==2 or len(logs)!=1 or
                    (b"Exit Status: 0xc0000409" not in next(iter(logs)).read_bytes() and 'ValueError: timeout' not in exc.stderr)):
                    failed=True
                    raise
                avoid=card
                limit=4 if limit>4 else 3
                print(drive.stamp(),gid,exc.stderr.splitlines()[-1],card,"limit",limit,flush=True)
                last=time.monotonic()+12
        finally:
            with cv:
                del active[gid]
                cv.notify_all()

if __name__=="__main__":
    _,cmd,name,digest=sys.argv
    drive.require(cmd=="run" and name=="4de91dbb1ed3f7859a07","scope")
    folder=drive.OUT/name
    drive.versions=gpu18.programs
    drive.cli=launch
    with drive.lock():
        job,parents,root=drive.validate(folder,digest)
        drive.preflight()
        drive.require(not (folder/"finished.json").exists(),"complete")
        for b in drive.read(root/"plan.json")["groups"]:
            x=drive.read(root/b["batch_ids"][0]/b["group"]/"request.json")
            cost[b["id"]]=(4.55 if x["nodes"]<=690000 else 5.35 if x["nodes"]<900000 else 6.7)
        pool.insufficient=lambda m,n:m<13
        pool.execute=gpu18.compare
        try:
            if pool.dispatch(folder,job,parents,root,6):
                drive.archive(folder,job,root)
        except Exception as exc:
            drive.emit(folder/"error.json",dict(at=drive.stamp(),error=str(exc)))
            raise
