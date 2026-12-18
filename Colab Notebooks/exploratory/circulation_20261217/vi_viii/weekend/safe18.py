"""Перезапуск после аварии nvcuda64.dll. Состав расчёта и критерии прежние."""
from pathlib import Path
import sys,time,threading,subprocess
import gpu18
from gpu18 import drive,pool
mutex=threading.Lock()
last=0.
def launch(args):
    global last
    if "--solve" not in args:
        return gpu18.launch(args)
    group=args[args.index("--group-id")+1]
    d=drive.FIELD/"private"/name/"_jobs"/group
    for attempt in range(2):
        with mutex:
            time.sleep(max(0,last+5-time.monotonic()))
            last=time.monotonic()
        old=set(d.glob("*/console.log"))
        try:
            return gpu18.launch(args)
        except subprocess.CalledProcessError:
            logs=set(d.glob("*/console.log"))-old
            if (attempt or len(logs)!=1 or b"Exit Status: 0xc0000409" not in next(iter(logs)).read_bytes()
                or (folder/"STOP").exists()):
                raise
            print(drive.stamp(),group,"0xc0000409",flush=True)
            time.sleep(25)
if __name__=="__main__":
    _,cmd,name,digest=sys.argv
    drive.require(cmd=="run" and name=="4de91dbb1ed3f7859a07","scope")
    folder=drive.OUT/name
    drive.versions=gpu18.programs
    drive.cli=launch
    gpu18.cards.get()
    with drive.lock():
        job,parents,root=drive.validate(folder,digest)
        drive.preflight()
        drive.require(not (folder/"finished.json").exists(),"complete")
        pool.cap=7
        pool.execute=gpu18.compare
        try:
            if pool.dispatch(folder,job,parents,root,4):
                drive.archive(folder,job,root)
        except Exception as exc:
            drive.emit(folder/"error.json",dict(at=drive.stamp(),error=str(exc)))
            raise
