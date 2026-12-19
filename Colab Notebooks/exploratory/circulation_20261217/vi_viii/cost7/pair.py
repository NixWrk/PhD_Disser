"""Парный контроль обеих GPU вне публикации результатов."""
from probe import FIELD, LEDGER, QUEUE, read, digest, OUT
from kernel import kernel
import subprocess,os,json,time,sys,psutil
from pathlib import Path
import numpy as np


def verify(req,ans,sha,code):
    if (ans["kernel_sha"]!=code or ans["input_sha"]!=sha or ans["group_sha"]!=req["driver_sha"]
            or ans["id"]!=req["id"] or len(ans["rows"])!=len(req["steps"])):
        raise ValueError("binding")
    for step,r in zip(req["steps"],ans["rows"]):
        q=r["qc"]
        t=np.array(r["T"])
        if not (r["key"]==step["key"] and abs(step["volume_ml"]-r["volume_ml"])<1e-7
                and t.shape==(len(req["ports"][0]),)*2 and np.isfinite(t).all() and (t.diagonal()>0).all()
                and abs(t-t.T).max()<1e-7 and 1<=q["iterations"]<=100
                and all(0<=q[k]<1e-7 for k in ("system_relative_residual","identity","reciprocity_ohm"))):
            raise ValueError("quality")


def test(root,card,i,level,paired=True):
    job=read(LEDGER/"queue.json",QUEUE)
    unit=job["units"][i]
    g,=[b for b in read(FIELD/"plan.json",job["plan"])["groups"] if b["id"] in unit["jobs"] and b["level"]==level]
    cp=read(LEDGER/f"case{i:04}.json")
    assert cp["passed"]
    base,=(FIELD/"_jobs"/g["id"]).glob("*/bundle.json")
    spec=read(base)
    wd=root/f"g{card}_{i}_{level}"
    wd.mkdir()
    code=wd/"local7.m"
    code.write_bytes(kernel())
    spec.update(kernel_sha=digest(code),paired=paired)
    if i==182:spec["jobs"]=spec["jobs"][:1]
    ref=[]
    for k,j in enumerate(spec["jobs"]):
        req=read(Path(j["file"]),j["sha"])
        key=req["batch_id"]
        saved=read(FIELD/key/"approx/accepted.json",cp["answers"][key])
        ref.append(read(FIELD/key/"approx/response.json",saved["response_sha"]))
        p=wd/str(k)/"request.json"
        p.parent.mkdir()
        p.write_bytes(Path(j["file"]).read_bytes())
        j["file"]=str(p)
    bundle=wd/"bundle.json"
    bundle.write_text(json.dumps(spec),encoding="utf8")
    (wd/"pref").mkdir()
    env=dict(os.environ,MATLAB_PREFDIR=str(wd/"pref"),TEMP=str(wd),TMP=str(wd),CT_CARD=str(card))
    cmd=f"addpath('{FIELD}');addpath('{wd}');local7('{bundle}')"
    with (wd/"console.log").open("xb") as log:
        proc=subprocess.run(["matlab","-wait","-singleCompThread","-batch",cmd],env=env,cwd=wd,
            creationflags=subprocess.CREATE_NO_WINDOW,stdout=log,stderr=subprocess.STDOUT)
    lines=(wd/"console.log").read_text(errors="replace").splitlines()
    print(lines[-5:],flush=True)
    if proc.returncode:raise ValueError("MATLAB")
    peak=0.
    for j,r in zip(spec["jobs"],ref):
        p=Path(j["file"])
        ans=read(p.with_name("response.json"))
        verify(read(p,j["sha"]),ans,j["sha"],digest(code))
        t=lambda x:np.asarray([row["T"] for row in x["rows"]])
        delta=t(ans)-t(r)
        peak=max(peak,abs(delta).max(),abs(delta-delta[1]).max())
    count,full,local,audit,error=map(float,[s for s in lines if s.startswith("PROFILE ")][-1].split()[1:])
    elapsed=float([s for s in lines if s.startswith("VII ")][-1].split()[3][:-1])
    assert peak<1e-7 and error<1e-7
    if paired:assert full>local+audit and count>=60
    else:assert count>=6 and full==audit
    result=dict(card=card,case=i,level=level,count=count,peak=peak,error=error,paired=paired,old=elapsed-local if paired else None,
                new=elapsed-full+audit,kernel=digest(code),seconds=elapsed)
    (wd/"pass.json").write_text(json.dumps(result))
    print(result,flush=True)

if __name__=="__main__":
    root=OUT/sys.argv[1]
    root.mkdir(exist_ok=True)
    only=sys.argv[2:]==["only"]
    for i,level in ([(189,1)] if only else [(189,1),(182,2)]):
        for card in (1,2):
            if (root/f"g{card}_{i}_{level}/pass.json").exists():continue
            if only:assert psutil.virtual_memory().available>13.5*2**30
            else:
                while psutil.virtual_memory().available<15.5*2**30:time.sleep(5)
            test(root,card,i,level,not only)
