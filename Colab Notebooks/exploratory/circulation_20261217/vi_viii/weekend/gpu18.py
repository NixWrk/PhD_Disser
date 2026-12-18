"""Отдельная очередь с плотным треугольным блоком на GPU и контролем по CPU."""
from pathlib import Path
import sys, os, queue, subprocess, json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
BASE = "277b5afa2ac210fe90a9"
CPU = "5171eef84044f56b5495201a869e0228ad663232af2820d55db090c583e2b888"


def field():
    from field7 import runner
    original = runner.driver()

    def driver():
        runner.check(runner.h(original) == CPU, "unexpected CPU code")
        code = original.decode()
        edits = {
            "counter=0;": """card=str2double(getenv('CT_CARD'));
assert(ismember(card,[1,2]));
dev=gpuDevice(card);fprintf('GPU %s\\n',dev.Name);
assert(dev.AvailableMemory>24*double(size(R,1))^2+512*1024^2);
Rg=full(gpuArray(R)); Rtg=Rg'; Bg=gpuArray(B0);
counter=0;""",
            "[y,it]=iterate(R,Rt,D,B0);":
            "[yg,it]=iterate(Rg,Rtg,gpuArray(D),Bg);y=gather(yg);",
        }
        for old,new in edits.items():
            runner.check(code.count(old)==1,"gpu fragment")
            code=code.replace(old,new)
        return code.encode()
    runner.driver=driver
    runner.main(sys.argv[2:])


if __name__=="__main__" and sys.argv[1]=="field":
    field()
    sys.exit(0)

import drive
import bench18 as pool
import numpy as np

versions=drive.versions
original_cli=drive.cli
cards=queue.Queue()
for card in [1,2,1,2,1]:
    cards.put(card)


def programs():
    result=versions()
    for path in [Path(__file__).resolve(), HERE/"bench18.py"]:
        result[path.relative_to(drive.N).as_posix()]=drive.sha(path)
    return result


def launch(args):
    if args[:2]!=["-m","field7.runner"]:
        return original_cli(args)
    card=cards.get()
    try:
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",CT_CARD=str(card))
        return subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                               "field",*map(str,args[2:])],cwd=drive.N,env=env,
                              capture_output=True,check=True,encoding="utf-8",errors="replace")
    finally:
        cards.put(card)


def compare(folder,job,parents,root,idx):
    unit=job["units"][idx]
    ok=drive.execute(folder,job,parents,root,idx)
    if ok is None or unit["group"]!="real":
        return ok
    cpu=drive.OUT/BASE
    prev=drive.checkpoint(cpu,idx)
    if not prev.exists():
        drive.require(not unit["control"],"missing CPU control")
        return ok
    old=drive.read(cpu/"queue.json")["units"][idx]
    drive.require(old["ids"]==unit["ids"],"CPU order")
    verify=drive.inspect(drive.FIELD/"private"/BASE,old,parents)
    prior=drive.read(prev)
    drive.require(all(json.loads(json.dumps(v))==prior[k] for k,v in verify.items()),"CPU receipt")
    peak=0.
    for key in unit["ids"]:
        a=drive.FIELD/"private"/BASE/key/"real"
        b=root/key/"real"
        def data(p):
            req=drive.read(p/"request.json")
            ans=drive.read(p/"response.json")
            drive.require(ans["group_sha"]==req["driver_sha"],"code")
            t=np.array([r["T"] for r in ans["rows"]])
            return {k:v for k,v in req.items() if k not in ("id","driver_sha")},t
        x,s=data(a)
        y,t=data(b)
        drive.require(x==y and s.shape==t.shape,"physical inputs")
        z=t-s
        drive.require(np.isfinite(z).all(),"finite")
        peak=max(peak,float(abs(z).max()),float(abs(z-z[1]).max()))
    drive.require(peak<1e-7 and ok==prior["passed"],"CPU mismatch")
    drive.emit(folder/f"cpu{idx:04}.json",dict(peak=peak,source=drive.sha(prev)),locked=True)
    return ok


def main():
    drive.versions=programs
    drive.cli=launch
    if sys.argv[1]=="prepare":
        job=drive.build("final","expanded","all")
        folder=drive.OUT/job["run"]
        drive.validate(folder,drive.sha(folder/"queue.json"))
        return
    drive.require(sys.argv[1]=="run" and len(sys.argv)==4,"args")
    name,digest=sys.argv[2:]
    drive.require(len(name)==20 and name.isalnum() and name!=BASE,"scope")
    folder=drive.OUT/name
    with drive.lock():
        job,parents,root=drive.validate(folder,digest)
        drive.preflight()
        drive.require(not (folder/"finished.json").exists(),"complete")
        pool.cap=6.9
        pool.execute=compare
        try:
            if pool.dispatch(folder,job,parents,root,5):
                drive.archive(folder,job,root)
        except Exception as exc:
            drive.emit(folder/"error.json",dict(at=drive.stamp(),error=str(exc)))
            raise


if __name__=="__main__":
    main()
