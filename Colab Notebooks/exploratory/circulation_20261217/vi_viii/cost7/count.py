"""Число состояний и повторов, без чтения поля и без запуска MATLAB."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[v]="1"
from collections import Counter,deque
from functools import lru_cache
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from probe import FIELD,LEDGER,QUEUE,read,digest


@lru_cache(maxsize=40000)
def signature(path,sha,points,column,base,region,region_sha):
    file=Path(path)
    if digest(file)!=sha:
        raise ValueError("input")
    c=loadmat(file,variable_names=["counts"])["counts"]
    assert c.ndim==3 and c.shape[1:]==(2,5) and c.dtype==np.uint16
    x=c[:,column-1,:]
    if not np.all(x.sum(axis=1)==points) or points not in (1024,4096):
        raise ValueError("fraction")
    norm=x*(4096//points)
    if base:
        if digest(Path(region))!=region_sha:
            raise ValueError("region")
        original=loadmat(region,variable_names=["original"])["original"][base:]*4096
        if not np.array_equal(original,original.astype(np.uint16)):
            raise ValueError("noninteger")
        norm[base:]=original
    return hashlib.sha256(norm.tobytes()).digest()


def count():
    job=read(LEDGER/"queue.json",QUEUE)
    plan=read(FIELD/"plan.json",job["plan"])
    controls={gid for unit in job["units"] if unit["control"] and unit["group"]=="approx" for gid in unit["jobs"]}
    counts=Counter()
    geometries=Counter()
    operators=Counter()
    by=Counter()
    observed=0
    replay=0
    reusable=Counter()
    sessions={}
    for block in plan["groups"]:
        if block["group"]!="approx":
            counts["real"]+=block["states"]
            continue
        masks=[]
        setup=set()
        tags=set()
        inputs=set()
        for key in block["batch_ids"]:
            req=read(FIELD/key/"approx/request.json",block["requests"][key])
            tags.add((req["set_id"],req["record_id"]))
            files=req["files"]
            inputs.add((req["points"],req["column"],req["base_cells"],tuple(files[f"step{x}"]["sha"] for x in range(len(req["steps"])))))
            setup.add((tuple(files[s]["sha"] for s in ("mesh","parts","pads","region")),
                       tuple(req["rho"]),tuple(map(tuple,req["ports"])),req["anchor"]))
            for i,step in enumerate(req["steps"]):
                v=files[f"step{i}"]
                # VI_control возвращает добавленные ячейки к исходным долям.
                token=signature(v["path"],v["sha"],req["points"],req["column"],req["base_cells"] if i==0 and req["domain"]=="expanded" else 0,
                                files["region"]["path"] if i==0 else "", files["region"]["sha"] if i==0 else "")
                masks.append(token)
                counts["family_"+step.get("variant","ref").split("_")[0]]+=1
        if len(setup)!=1 or len(masks)!=block["states"]:
            raise ValueError("group")
        fifo=deque(maxlen=16)
        counts["groups"]+=1
        counts["total"]+=len(masks)
        counts["unique"]+=len(set(masks))
        misses=0
        for x in masks:
            if x not in fifo:
                fifo.append(x)
                counts["fifo"]+=1
                misses+=1
        by[block["anchor"],len(masks),misses,len(set(masks))]+=1
        if block["id"] in controls:
            logs=(FIELD/"_jobs"/block["id"]).glob("*/console.log")
            for p in logs:
                for line in p.read_text(errors="ignore").splitlines():
                    if line.startswith("VII 4/4 "):
                        observed+=int(line.split()[2])
                        replay+=misses
                        if int(line.split()[2])!=misses:
                            raise ValueError("FIFO")
                        controls.remove(block["id"])
                        break
                if block["id"] not in controls:
                    break
        setup=setup.pop()
        operators[setup]+=1
        cache_key=(setup,tuple(sorted(inputs)))
        reusable[cache_key]+=len(set(masks))
        sessions.setdefault(cache_key,set()).update(tags)
        geometries[setup[0][3],frozenset(masks)]+=1
    if controls:
        raise ValueError("missing controls")
    print("FIFO comparison",observed,replay)
    print(by)
    print("repeat setups",Counter(map(len,sessions.values())))
    print("duplicates by mathematical input",sum(v-v//len(sessions[k]) for k,v in reusable.items()))
    print("same session",Counter(len({x[1] for x in vv}) for vv in sessions.values() if len(vv)>1))
    print(dict(counts))
    print("operator families",len(operators),"geometry families",len(geometries),
          "distinct files and columns",signature.cache_info())

if __name__=="__main__":
    count()
