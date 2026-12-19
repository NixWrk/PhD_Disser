"""Новая выдача оставшихся пакетов без замены контрольных точек VII."""
import os,sys,struct,ctypes,threading,time,subprocess,hashlib,shutil,json
from pathlib import Path
import psutil
from probe import FIELD,LEDGER,QUEUE,RUN,OUT,read,digest
from kernel import kernel
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(BASE/"weekend"),str(BASE)]
import gpu18
from gpu18 import drive,pool
check=drive.require
TEST=OUT/"gpu1"
SHA=hashlib.sha256(kernel()).hexdigest()
LOCK=threading.Condition()
ACTIVE={}
CAP=5
LAST=0
FAILED=False

def cores():
    fn=ctypes.windll.kernel32.GetSystemCpuSetInformation
    size=ctypes.c_uint()
    fn(None,0,ctypes.byref(size),None,0)
    buf=ctypes.create_string_buffer(size.value)
    check(fn(buf,size,ctypes.byref(size),None,0),"CPU sets")
    off=0
    slots={}
    while off<size.value:
        length,kind=struct.unpack_from("<II",buf,off)
        if kind==0:
            group,logical,core,_,_,eff=struct.unpack_from("<HBBBBB",buf,off+12)
            check(group==0,"CPU group")
            if eff==1 and core!=0:slots.setdefault(core,[]).append(logical)
        off+=length
    check(len(slots)>=5,"physical cores")
    return list(slots.values())


def gates():
    for card in (1,2):
        for i,lev,num in ((189,1,258),(182,2,65)):
            wd=TEST/f"g{card}_{i}_{lev}"
            a=read(wd/"pass.json")
            check(a["kernel"]==SHA==digest(wd/"local7.m") and a["card"]==card
                  and a["case"]==i and a["level"]==lev and a["count"]==num and a["peak"]<1e-7
                  and a["error"]<1e-7 and 0<a["new"]<a["old"],"control")
            log=(wd/"console.log").read_text(errors="replace")
            check(("RTX 6000 Ada" if card==1 else "RTX 4080") in log and "Exit Status" not in log,"device")
    check(digest(BASE/"weekend/field_unlimited.py")=="0b69f305574d708db708da93bf7cdf0ef4de400b8dd00937cdc40fc51d46c42a","base")

def choose(avoid):
    if len(ACTIVE)>=CAP or time.monotonic()-LAST<7:return
    free=pool.free()
    # Оставляем запас и на запущенные процессы, которые ещё загружают матрицы.
    if free<13 or free-sum(6.9 for _,_,t in ACTIVE.values() if time.monotonic()-t<48)<13:return
    busy=[v[0] for v in ACTIVE.values()]
    cards=[1] if busy.count(1)<4 else []
    if 2 not in busy:
        try:
            values=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],timeout=5).splitlines()
            if int(values[1])>9500:cards.append(2)
        except (ValueError,IndexError,subprocess.SubprocessError,OSError):pass
    if not cards:return
    card=min(cards,key=lambda k:(k==avoid,busy.count(k)))
    slot=next(v for v in SLOTS if all(v!=s for _,s,_ in ACTIVE.values()))
    return card,slot


def launch(args):
    global CAP,LAST,FAILED
    if "--solve" not in args:return gpu18.original_cli(args)
    gid=args[args.index("--group-id")+1]
    d=FIELD/"_jobs"/gid
    avoid=None
    for attempt in range(3):
        with LOCK:
            while True:
                check(not FAILED and not (LEDGER/"STOP").exists(),"stopped")
                selected=choose(avoid)
                if selected:
                    card,slot=selected
                    LAST=time.monotonic()
                    ACTIVE[gid]=card,slot,LAST
                    print(drive.stamp(),gid,"GPU",card,"cores",slot,"free",round(pool.free(),1),flush=True)
                    break
                LOCK.wait(timeout=2)
        try:
            prev=set(d.glob("*/console.log"))
            env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",
                     CT_CARD=str(card),CT_KERNEL=SHA,CT_CORES=",".join(map(str,slot)))
            return subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"fast_field.py"),
                                   "field",*map(str,args[2:])],cwd=BASE,env=env,capture_output=True,
                                  check=True,encoding="utf-8",errors="replace")
        except subprocess.CalledProcessError:
            logs=set(d.glob("*/console.log"))-prev
            with LOCK:
                if attempt==2 or len(logs)!=1 or b"Exit Status: 0xc0000409" not in next(iter(logs)).read_bytes():
                    FAILED=True
                    raise
                avoid=card
                CAP=max(3,CAP-1)
                LAST=time.monotonic()+12
                print(drive.stamp(),"retry",gid,card,CAP,flush=True)
        finally:
            with LOCK:
                del ACTIVE[gid]
                LOCK.notify_all()


def setup():
    global SLOTS
    SLOTS=cores()
    drive.versions=gpu18.programs
    drive.cli=launch
    pool.insufficient=lambda m,n:m<13
    pool.execute=gpu18.compare
    job,parents,root=drive.validate(LEDGER,QUEUE)
    check(root==FIELD and not (LEDGER/"finished.json").exists(),"queue")
    return job,parents,root

def run():
    gates()
    with drive.lock():
        job,parents,root=setup()
        drive.preflight()
        before=drive.restore(LEDGER,job,parents,root)
        check(all(before.get(i) for i in range(184)),"controls")
        print(drive.stamp(),"restored",len(before),SHA,flush=True)
        try:
            if pool.dispatch(LEDGER,job,parents,root,5):
                drive.archive(LEDGER,job,root)
        except Exception as exc:
            drive.emit(LEDGER/"error.json",dict(at=drive.stamp(),error=str(exc)))
            raise

if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        job,parents,root=setup()
        print(SLOTS,len(drive.restore(LEDGER,job,parents,root)),SHA,flush=True)
    elif sys.argv[1:]==["run"]:run()
    else:raise ValueError("check or run")
