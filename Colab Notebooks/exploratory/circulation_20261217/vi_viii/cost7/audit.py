"""Проверка ответов ускоренного ядра по исходным критериям VI и VII."""
from fast_field import r,sha,snapshot,FIELD,verify
from probe import OUT,LEDGER,QUEUE,read,digest
from kernel import kernel
import numpy as np
import sys

def audit(wd):
    job=read(LEDGER/"queue.json",QUEUE)
    plan=read(FIELD/"plan.json",job["plan"])
    src=r.Inputs(plan["parents"],plan["index"])
    code=r.h(kernel())
    assert code==sha(wd/"local7.m")
    spec=read(wd/"bundle.json")
    nr=0
    peak=0.
    for j in spec["jobs"]:
        p=wd/r.Path(j["file"]).parent.name
        req=read(p/"request.json",j["sha"])
        key=req["batch_id"]
        parent=src.parent(key)
        real=read(FIELD/key/"real/request.json")
        zero=r.recheck(FIELD/key/"real",real,parent)
        ans,stamp=snapshot(p/"response.json")
        verify(req,ans,j["sha"],code)
        check=r.decode(req,ans,parent,stamp,zero)
        orig=read(FIELD/key/"approx/accepted.json")
        saved=read(FIELD/key/"approx/response.json",orig["response_sha"])
        assert orig["request_sha"]==j["sha"] and len(orig["rows"])==len(check["rows"])
        vals=lambda rows:np.asarray([row["T"] for row in rows["rows"]])
        d=vals(ans)-vals(saved)
        peak=max(peak,abs(d).max(),abs(d-d[1]).max())
        nr+=len(d)
    assert peak<1e-7
    return nr,peak

if __name__=="__main__":
    for wd in sorted((OUT/"gpu1").glob("g*")):
        if (wd/"pass.json").exists():print(wd.name,audit(wd),flush=True)
