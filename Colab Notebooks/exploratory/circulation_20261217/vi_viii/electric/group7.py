"""VII. Проверка нового блока по VI. Группировка не меняет граничных условий."""
import pilot6 as p
from pilot6 import (HERE,N,PR,ROOT,PILOTS,EXE,check,sha,read,digest,now,memory,environment,quote,once,atomic,os,time,
                     subprocess,psutil)
from pathlib import Path
import numpy as np
from hashlib import sha256
import group6,direct7
from motion7.api7 import prepare7,BLOCKS,states
from motion7.xy7 import prepare_xy7
from runner7.adapter7 import make7,decode7,compare6,DRIVER
from runner7.contrast7 import contrast7,curvature7
from functools import lru_cache


def source7():
    # Новые поля описывают состояния VII. Решение полной системы и контроль
    # невязки взяты без изменений из проверенного генератора VI.
    src=group6.source().decode("utf-8")
    replacements=[
        ("batch6","batch7"),("VI.group.1","VII.group.1"),("p.study,'VI'","p.study,'VII'"),
        ("assert(isequal(p.steps(:)',[0 -3 3 -6 6 -12 12 -24 24]));",
         """assert(ismember(string(p.block),["z6","xy","rot","deform"]));
    assert(strcmp(p.driver6,state.driver6));
    assert(numel(fieldnames(p.files))==numel(p.steps)+4 && p.steps(1).dh_ml==0 && p.steps(1).z_mm==0);
    assert(numel(unique(string({p.steps.key})))==numel(p.steps));"""),
        ("'original',s.original","'original',s.original,'volume',s.volume(:)"),
        ("row.step_ml=p.steps(j);","""row.key=p.steps(j).key;
        row.volume_ml=region.volume'*fractions(:,4);
        assert(abs(row.volume_ml-p.steps(j).volume_ml)<1.e-7);"""),
        ("fprintf('VI ","fprintf('VII ")]
    for old,new in replacements:
        check(old in src,"source fragment")
        src=src.replace(old,new)
    return src.encode("utf-8")


def code7(home,grant):
    original,req=direct7.direct_id(home,grant)
    check(read(original.parents[1]/"progress.json")["stage"]=="passed" and
          sha(original/"request.json")==digest(req),"pilot identity")
    src=source7()
    version=digest(dict(inputs=direct7.pins(),added=sha(N/"motion7/xy7.py"),reference=sha(original/"response.json"),
        code=sha256(src).hexdigest(),engine=sha(__file__),scope=home.name))
    folder=PR/"test7"/version[:16]
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/"batch7.m"
    if not file.exists():
        with file.open("xb") as target:target.write(src)
    check(file.read_bytes()==src,"driver")
    once(folder/"version.json",dict(version=version,matlab=sha(file)))
    return file,original


@lru_cache(maxsize=96)
def geometry(anchor,level,group,points,block):
    if block=="xy" and anchor.startswith("U1_"):
        return prepare_xy7(anchor,level,group,points,.25)
    return prepare7(anchor,level,group,points,block)


def prepare(src,grant,block,work):
    r,a,_=direct7.parent(src)
    perm=grant["permits"][src.name]
    g=geometry(r["anchor"],r["level"],perm["group"],r["points"],block)
    out=make7(r,g)
    check(out["batch_id"]==src.name and out["block"]==block and
          out["group"]==perm["group"] and len(out["steps"])==len(states(block)),"request7")
    work.mkdir(parents=True,exist_ok=True)
    once(work/"request.json",out)
    return work/"request.json"


def launch(work,driver,reqs,tick=None):
    check(driver.read_bytes()==source7(),"VII versions")
    spec=dict(jobs=[dict(file=str(f),sha=sha(f)) for f in reqs],code=sha(driver),core=p.CORE_SHA,
              driver=sha(DRIVER),driver6=group6.DIRECT_SHA,root=str(ROOT),version="VII.group.1")
    file=work/"bundle.json"
    once(file,spec)
    env=environment(work)
    # Ограничения на C++-интегрирование геометрии не должны замедлять MATLAB.
    env.pop("OMP_THREAD_LIMIT",None)
    env["OMP_NUM_THREADS"]="4"
    line=f"addpath({quote(driver.parent)});batch7({quote(file)});"
    tic=time.monotonic()
    with (work/"console.log").open("ab") as log:
        proc=subprocess.Popen([str(EXE),"-wait","-logfile",str(work/"matlab.log"),"-batch",line],
                    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        low=memory()
        while proc.poll() is None:
            low=min(low,memory())
            if tick:tick(proc.pid,time.monotonic()-tic,low)
            if time.monotonic()-tic>10800:
                try:
                    children=psutil.Process(proc.pid).children(recursive=True)
                    for ch in children:
                        if ch.name().lower()=="matlab.exe":ch.terminate()
                    proc.terminate()
                except psutil.NoSuchProcess:pass
                raise TimeoutError("group7")
            time.sleep(2)
    check(proc.returncode==0,"MATLAB exit "+str(proc.returncode))
    check(sha(file)==digest(spec) and all(sha(j["file"])==j["sha"] for j in spec["jobs"]),"bundle7 changed")
    atomic(work/"elapsed.json",dict(seconds=time.monotonic()-tic,min_memory=low,finish=now()))


def curvature(rows):
    if rows[0]["block"]!="xy" or not rows[0]["anchor"].startswith("U1_"):
        return curvature7(rows)
    # При u=2x наклон по x вдвое больше наклона по u. Сигнал сохраняем.
    normalized=[dict(r,x_mm=r["x_mm"]*2,y_mm=r["y_mm"]*2) for r in rows]
    return [dict(r,step=r["step"]/2,slope=r["slope"]*2) for r in curvature7(normalized)]


def receive(home,k,folder,driver):
    r,a,_=direct7.parent(home/k)
    req=read(folder/"request.json")
    out=read(folder/"response.json")
    check(digest(req)==sha(folder/"request.json") and req["batch_id"]==k and
          out["group_sha"]==sha(driver) and out["shared"] is True and
          all(v["qc"]["identity"]<1.e-7 for v in out["rows"]),"VII source")
    common=compare6(r,a,req,out)
    rows=decode7(req,out)
    if req["block"]=="z6":
        channels,gaps=contrast7(rows)
    else:
        channels,gaps=curvature(rows),[]
    result=dict(batch=k,block=req["block"],input=digest(req),response=sha(folder/"response.json"),
         parent=sha(home/k/"response.json"),rows=rows,channels=channels,gaps=gaps,
         max_common=max(x["max_error_ohm"] for x in common),
         residual=max(x["qc"]["system_relative_residual"] for x in out["rows"]),
         reciprocity=max(x["qc"]["reciprocity_ohm"] for x in out["rows"]))
    once(folder/"accepted.json",result)
    return result


def demo(home,grant,driver,original):
    loc=driver.parent
    # Строгое сопоставление всех матриц на 15 состояниях, включая совместные смещения.
    ref=read(original/"response.json")
    direct7.proof(original,home/PILOTS[0])
    files=[prepare(home/PILOTS[0],grant,block,loc/block) for block in BLOCKS]
    check(sha(loc/"z6/request.json")==sha(original/"request.json"),"same input7")
    if not (loc/"elapsed.json").exists():
        check(not any((f.parent/"response.json").exists() for f in files),"partial pilot7")
        launch(loc,driver,files)
    results=[receive(home,PILOTS[0],f.parent,driver) for f in files]
    fast=read(loc/"z6/response.json")
    err=max(float(np.max(np.abs(np.asarray(d["T"])-v["T"]))) for d,v in zip(ref["rows"],fast["rows"],strict=True))
    check(err<1.e-7,"full T7 direct")
    result=dict(reference=sha(original/"response.json"),accelerated=sha(loc/"z6/response.json"),
           code=sha(driver),max_direct=err,max_common=max(v["max_common"] for v in results),
           residual=max(v["residual"] for v in results),seconds=read(loc/"elapsed.json")["seconds"])
    once(loc/"checked.json",result)
    return result
