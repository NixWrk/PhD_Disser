"""Штатное переключение после завершения процессов старой очереди."""
from pathlib import Path
import os,sys,subprocess,time,json
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
from dispatch import BASE,LEDGER,FIELD,TEST,OUT,drive,setup,gates,check,read,digest,RUN,SHA
from audit import audit
import psutil

other=LEDGER.parent/("follow_"+RUN)

def start(args,name):
    with (TEST/(name+".out")).open("xb") as out,(TEST/(name+".err")).open("xb") as err:
        return subprocess.Popen([sys.executable,"-B","-X","utf8",*args],cwd=BASE,env=os.environ,
              stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)

def verify():
    gates()
    for c in [1,2]:
        single=OUT/"gpuonly"/f"g{c}_189_1"
        a=read(single/"pass.json")
        check(a["kernel"]==SHA and a["card"]==c and a["peak"]<1e-7 and a["new"]<read(TEST/single.name/"pass.json")["old"],"speed")
        for wd in [TEST/single.name,single,TEST/f"g{c}_182_2"]:
            print(wd.name,audit(wd),flush=True)
    print("U2",audit(OUT/"gpuonly"/"g2_183_1"),flush=True)
    job,parents,root=setup()
    before=read(TEST/"before.json")
    check(all(digest(FIELD/s)==h for s,h in before.items()),"previous results")
    print("restored",len(drive.restore(LEDGER,job,parents,root)),len(before),flush=True)

def switch():
    verify()
    check(read(other/"state.json")["stage"]=="stopped","watcher")
    with drive.lock():
        drive.preflight()
        for d in (LEDGER,other):
            check((d/"STOP").read_text()=="handoff37","stop")
        err=LEDGER/"error.json"
        if err.exists():
            check(read(err)["error"]=="stopped","unexpected error")
            err.rename(TEST/"old_stop.json")
        for d in (LEDGER,other):
            (d/"STOP").rename(TEST/("stop_"+d.name))
    watch=start(["series89/auto89.py","wait"],"watch")
    for _ in range(60):
        if read(other/"state.json")["stage"]=="waiting":break
        check(watch.poll() is None,"watch failed")
        time.sleep(1)
    check(read(other/"state.json")["stage"]=="waiting","no watcher")
    worker=start(["cost7/dispatch.py","run"],"run")
    print("pid",worker.pid,watch.pid,flush=True)
    for _ in range(100):
        check(worker.poll() is None,"worker failed")
        if "GPU" in (TEST/"run.out").read_text(errors="replace"):return
        time.sleep(1)
    raise RuntimeError("no dispatch")

if __name__=="__main__":
    if sys.argv[1:]==["run"]:switch()
    elif sys.argv[1:]==["verify"]:verify()
    else:raise ValueError("verify or run")
