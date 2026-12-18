"""Геометрическая проверка расширенной сетки IX. Только маски, без поля."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import csv, sys, json, hashlib, time
from pathlib import Path
import psutil
from itertools import pairwise,product
N=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(N/"weekend"),str(N),str(N/"size")]
from wide import g, np, require, OUT, sha

dest=Path(__file__).parent/"private"
def cells(nodes):
    hs=sorted({h for h,z in nodes})
    zs=sorted({z for h,z in nodes})
    return [(a,b,c,d) for (a,b),(c,d) in product(pairwise(hs),pairwise(zs))
            if all(nodes[h,z] for h,z in product((a,b),(c,d)))]


def screen():
    f=OUT/"wide.json"
    require(sha(f)=="3db4d146b98222f8b41c6a152eabd698656e8b8aea9cdd34bdd3653ac97271ff","source")
    prior=json.loads(f.read_bytes())
    require(not prior["electrical_release"] and sha(N/"weekend/wide.py")==prior["code"],"code")
    for anchor in sorted({s["anchor"] for s in prior["states"]}):
        rows=[s for s in prior["states"] if s["anchor"]==anchor]
        model=g.Size(anchor)
        st=model.static
        unit=abs(np.linalg.det(st["affine"][:3,:3]))/1000
        nodes={}
        for s in rows:
            require(s["mask"]==model.info["phase"]["mask"],"mask")
            if s["z"]!=0:
                nodes[s["h"],s["z"]]=s["clear"]
                continue
            for z in [0,-1,1,-2,2,-3,3]:
                while psutil.virtual_memory().available<7*2**30:
                    time.sleep(3)
                mat=np.array(s["transform"],dtype=float)
                mat[2,3]+=z
                raw=g.project(model.h,np.linalg.solve(st["affine"],mat),st["labels"])
                ml=raw*unit
                require(abs(ml.sum()-model.volume-s["h"])<1e-6,"volume")
                clear=bool(max(ml[g.m.BONE],ml[g.m.OUT])<=1.e-9)
                if z==0:
                    require(clear==s["clear"] and abs(ml[g.m.BONE]-s["bone"])<1e-9,"control")
                nodes[s["h"],z]=clear
        require(len(nodes)==225,"grid")
        print(anchor,sum(nodes.values()),len(cells(nodes)),flush=True)
        del model
        yield anchor,nodes


def coverage(grids):
    file=N/"transitions7/transitions.csv"
    require(sha(file)=="2b2731f76bda284f6e6c3d37aff47ec2e65d52b40942b640f9d408c07a3a282c","transitions")
    with file.open(encoding="utf-8-sig") as src:
        pairs=list(csv.DictReader(src))
    require(len(pairs)==len({p["pair"] for p in pairs})==88,"pairs")
    for k,nodes in grids.items():
        valid=cells(nodes)
        subset=[p for p in pairs if p["subject"]+"_R"+p["rr"]==k]
        values=[(float(p["dH_ml"]),float(p["dz_mm"])) for p in subset]
        def inside(h,z):
            return any(a<=h<=b and c<=z<=d for a,b,c,d in valid)
        print(k,"total, narrow, expanded_h, both",len(values),
              sum(abs(h)<=6 and abs(z)<=.5 for h,z in values),
              sum(inside(h,z) and abs(z)<=.5 for h,z in values),
              sum(inside(h,z) for h,z in values))


if __name__=="__main__":
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    grids=dict(screen())
    dest.mkdir(exist_ok=True)
    (dest/"geometry.json").write_text(json.dumps({k:[[h,z,v] for (h,z),v in n.items()]
                                                    for k,n in grids.items()}),encoding="utf8")
    coverage(grids)
