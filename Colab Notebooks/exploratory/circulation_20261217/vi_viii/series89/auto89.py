"""Явная цепочка VII → VIII (условные циклы) → IX (прогноз и оценка)."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
import csv,datetime as dt,hashlib,json,sys,subprocess,time,shutil,zipfile
from pathlib import Path
from prepare89 import BASE, W, RUN, QUEUE, inventory, audit, pulse, read, require
from after_real import execute

LEDGER=W/RUN
HERE=Path(__file__).resolve().parent
OUT=W/("follow_"+RUN)
NAME="auto89"+RUN
PIN=OUT/"pins.json"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()

def pins():
    return {f.relative_to(BASE).as_posix():sha(f)
            for mod in ("series89","blind9","retry9","delay8","bridge8","fit8","pulse8","evidence8","inverse9")
            for f in (BASE/mod).iterdir() if f.suffix in (".py",".csv",".tsv")}

def state(stage,**kw):
    tmp=OUT/"state.tmp"
    tmp.write_text(json.dumps(dict(stage=stage,time=dt.datetime.now().isoformat(),**kw),
                              ensure_ascii=False),encoding="utf8")
    tmp.replace(OUT/"state.json")

def task(*args):
    with (OUT/"log.txt").open("ab") as log:
        subprocess.run([sys.executable,"-B","-X","utf8",*args],cwd=BASE,
                       stdout=log,stderr=subprocess.STDOUT,check=True)

def prepare_inputs(path):
    # Отдельная копия синтетических входов, построенная теми же функциями.
    original=pulse.folder
    try:
        pulse.folder=lambda v:path/original(v).name
        pulse.prepare()
        rows=inventory()
        require(len(rows)==96,"scope")
        with (path/"tissue.csv").open("w",encoding="utf8",newline="") as s:
            writer=csv.DictWriter(s,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    finally:
        pulse.folder=original

def verify():
    require(read(PIN)==pins(),"code_changed")
    read(LEDGER/"queue.json",QUEUE)

def preflight():
    OUT.mkdir(exist_ok=True)
    if not PIN.exists():
        with PIN.open("x",encoding="utf8") as s:json.dump(pins(),s)
    verify()
    prepare_inputs(OUT/"test")
    task("retry9/check.py","check")
    task("blind9/test_blind9.py","-q")
    require((Path(os.environ["PROJECT_ARCHIVE"])/"README.md").is_file(),"Z")
    items=audit()
    require(len(items)==360,"units")
    with (OUT/"test/fit.csv").open("wb") as s:
        subprocess.run([sys.executable,"-B","-X","utf8","fit8/fit.py"],cwd=BASE,stdout=s,check=True)
    require((OUT/"test/fit.csv").read_text(encoding="utf-8")== (BASE/"fit8/trials.csv").read_text(encoding="utf-8"),"fit")
    print("ready",sum(i["status"]=="passed" for i in items))

def run():
    verify()
    while not (LEDGER/"finished.json").exists():
        s=read(LEDGER/"status.json")
        if (LEDGER/"error.json").exists() or s["stage"].endswith("_failed"):
            raise RuntimeError("VII failed")
        if (OUT/"STOP").exists():
            state("stopped")
            return
        state("waiting",done=s["done"],accepted=s["accepted"])
        time.sleep(60)
    verify()
    state("audit")
    audit(final=True)
    state("VIII")
    folder=OUT/"VIII"
    folder.mkdir()
    prepare_inputs(folder)
    task("evidence8/test_admission.py","-q")
    task("fit8/test_fit.py","-q")
    task("series89/joint.py","--output",str(folder/"joint.csv"))
    require((folder/"joint.csv").read_text(encoding="utf-8")==(HERE/"joint.csv").read_text(encoding="utf-8"),"joint_result")
    with (folder/"fit.csv").open("xb") as s:
        subprocess.run([sys.executable,"-B","-X","utf8","fit8/fit.py"],cwd=BASE,stdout=s,check=True)
    require((folder/"fit.csv").read_text(encoding="utf-8")==(BASE/"fit8/trials.csv").read_text(encoding="utf-8"),"fit")
    verify()
    state("IX")
    task("retry9/check.py","load")
    execute(NAME)
    verify()
    inv=BASE/"blind9/private"/NAME
    state("archive")
    archive=OUT/(NAME+".zip")
    with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED) as z:
        for p in [PIN,OUT/"log.txt",LEDGER/"finished.json",*folder.rglob("*"),*inv.rglob("*"),
                  *(BASE/f for f in pins())]:
            if p.is_file():z.write(p,p.relative_to(BASE).as_posix())
    dest=Path(os.environ["PROJECT_ARCHIVE"])/archive.name
    with archive.open("rb") as a,dest.open("xb") as b:shutil.copyfileobj(a,b)
    require(sha(dest)==sha(archive),"Z archive")
    state("complete",sha=sha(dest),cases=read(inv/"lock.json")["cases"])

if __name__=="__main__":
    if sys.argv[1:]==["check"]:preflight()
    elif sys.argv[1:]==["wait"]:
        import msvcrt
        with (OUT/"watch.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            require(not (OUT/"VIII").exists(),"already_started")
            try:run()
            except Exception as e:
                state("error",error=str(e))
                raise
    else:raise ValueError("check or wait")
