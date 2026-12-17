"""VI. Вложенные сетки для расширенного набора контактов. Решатель не вызывается."""
from pathlib import Path
import sys, os, gc, json, inspect
from tempfile import TemporaryDirectory
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME/"size"))
import inputs6 as src
from protocol6 import sha, read, encode, digest, check, pinned
sys.path.insert(0,str(src.REFINE/"mesh"))
import grids as g
import numpy as np
from scipy.io import loadmat

OUT=HOME/"private"/"nested"
def proposals(who):
    group="contacts3" if who=="U3" else "contacts12"
    return read(HOME/group/"private/patches.json")[who]

def coords(who):
    sets=proposals(who)
    # Сгущение вокруг спорной точки не даёт разрешения применять такую площадку.
    return {k:np.asarray([p["xyz"] for p in v],dtype=float) for k,v in sets.items()
            if v and k!="AE5" and all("xyz" in p for p in v)}

def centres(who,group):
    keys=coords(who)
    if group=="all":
        return keys
    check(group in ("side","front","back"),"group")
    return {k:v for k,v in keys.items() if k.startswith("A") or
            (group=="side" and k.startswith("B")) or (group=="front" and k.startswith("T")) or
            (group=="back" and k.startswith(("L","R"))) or k in ("T4","R100","R200")}

def build(who,level,group="all"):
    check(who in ("U1","U2","U3") and level in (1,2),"grid")
    path=OUT/f"{who}_{group}_L{level}"
    path.mkdir(parents=True,exist_ok=True)
    ready=path/"ready.json"
    _,folder,_,proof,_=src.static(who)
    leads=centres(who,group)
    check(all(q.ndim==2 and q.shape[1]==3 and np.isfinite(q).all() for q in leads.values()),"coords")
    spec=dict(person=who,level=level,group=group,root=proof["mesh"],prep=proof["prep"],
              centres=digest({k:v.tolist() for k,v in leads.items()}),rad=list(g.RADII[level]),
              versions={Path(x).name:sha(x) for x in [__file__,g.__file__,g.core.__file__,
                          inspect.getsourcefile(g.refine_screened),inspect.getsourcefile(g.volumes)]})
    if level==2:
        prev=OUT/f"{who}_{group}_L1"
        pm=read(prev/"ready.json")
        check(pm["spec"]["centres"]==spec["centres"] and pm["spec"]["root"]==proof["mesh"]
              and pm["sha"]==sha(prev/"mesh.mat"),"L1 identity")
        spec["previous"]=pm["sha"]
    if ready.is_file():
        info=read(ready)
        check(info["sha"]==sha(path/"mesh.mat") and info["spec"]==spec,"stale grid")
        print(path.name,"verified")
        return info
    check(not g.room(path),"insufficient memory or disk")
    root=loadmat(folder/"mesh.mat",variable_names=["nodes_mm","elems","boundary"])
    x0,e0,b0=root["nodes_mm"],root["elems"]-1,root["boundary"]-1
    if level==1:
        x,e,b=x0,e0,b0
    else:
        z=loadmat(prev/"mesh.mat")
        x,e,b=z["nodes_mm"],z["elems"]-1,z["boundary"]-1
    selected=np.zeros(len(e),bool)
    stats={}
    for arms,rad in [(True,spec["rad"][1]),(False,spec["rad"][0])]:
        pts=np.unique(np.vstack([v for k,v in leads.items() if k.startswith("A")==arms]),axis=0)
        hits=g.select_parents(x,e,pts,rad)
        stats["arms" if arms else "chest"]=len(pts)
        selected|=hits
    print(path.name,"contacts",stats,"selected",int(selected.sum()),flush=True)
    with TemporaryDirectory(dir=path) as temp:
        dest=Path(temp)
        try:
            result,qc,_,hist=g.refine_screened(x,e,b,selected,dest,1200000,
                                                promotion_rounds=12,max_promoted=10000)
            check(result is not None and qc["passed"] and qc["all_positive"],"mesh quality")
        finally:
            for fn in dest.glob("quality_attempt_*.local.json"):
                (path/fn.name).write_bytes(fn.read_bytes())
        xx,ee,bb,ep,bp=result[:5]
        check(np.array_equal(xx[:len(x)],x) and np.array_equal(xx[:len(x0)],x0),"vertices")
        v=g.volumes(xx,ee)
        shape=g.boundary_identity(x,b,xx,bb,bp)
        rel=g.check_volumes(x,e,v,ep)
        parent,face= (ep,bp) if level==1 else (z["parent"].ravel()[ep]-1,z["face_id"].ravel()[bp]-1)
        orig=g.boundary_identity(x0,b0,xx,bb,face) if level==2 else shape
        check(shape["passed"] and orig["passed"],"surface")
        tot=g.check_volumes(x0,e0,v,parent)
        changed=np.flatnonzero(np.any(ee!=e0[parent],axis=1))
        print(path.name,"nodes",len(xx),"remapped",len(changed),flush=True)
        prep=pinned(folder/"preparation.local.json",proof["prep"])
        cfg=prep["configuration"]
        for srcfile in [cfg["inputs"]["ct"],*cfg["inputs"]["masks"].values()]:
            check(sha(srcfile)==prep["sources"][srcfile],"CT digest")
        ct,hu,masks,lab,_=g.core.load_inputs(cfg)
        del hu,masks
        frac,_,meta=g.core.integrate_materials(xx,ee[changed],lab,ct.affine)
        check(set(frac)=={1024,4096},"integration")
        for q,f in frac.items():
            check(np.all(f>=0) and np.all(f*q==np.rint(f*q)) and np.all(f.sum(1)==1),"partition")
        values=dict(nodes_mm=xx,elems=ee+1,boundary=bb+1,parent=parent+1,face_id=face+1,
                    changed=changed+1,frac=frac[4096],low=frac[1024],
                    immediate_parent=ep+1,immediate_face=bp+1)
        out=dest/"mesh.mat"
        g.matfile(out,values)
        back=loadmat(out)
        for k,a in values.items():check(np.array_equal(back[k],np.atleast_2d(a)),k)
        info=dict(spec=spec,sha=sha(out),nodes=len(xx),elements=len(ee),changed=len(changed),
                  quality=qc,surface=shape,root_surface=orig,attempts=len(hist),integration=meta,
                  immediate_rel=rel,root_rel=tot,contacts=stats,leads=sorted(leads))
        g.publish(out,path/"mesh.mat")
        check(sha(path/"mesh.mat")==info["sha"],"mesh digest")
        ready.write_bytes(encode(info))
        print(path.name,"ready",flush=True)
        return info

if __name__=="__main__":
    for arg in sys.argv[1:]:
        person,group=arg.split(":")
        for level in (1,2):
            build(person,level,group)
            gc.collect()
