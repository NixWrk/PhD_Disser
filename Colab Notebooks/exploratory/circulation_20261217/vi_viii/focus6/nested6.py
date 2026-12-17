"""ЭС3.3. Два вложенных уточнения исходной L1 для семейств с отказами."""
from pathlib import Path
import sys,os,time,gc,inspect,hashlib
HERE=Path(__file__).resolve().parent
N=HERE.parent
sys.path.insert(0,str(N))
from refine6 import g,src,centres,OUT,sha,read,encode,check,pinned,digest,np,loadmat
from size import kernel
import pack6
import materials6
from scipy.sparse import csc_matrix
import psutil

WORK=HERE/"private"
FAMILIES={"back100":("U1",["T4","R100","A","L100"]),"back200":("U1",["T4","R200","A","L200"]),
          "side60":("U3",["A","B60"])}
# Шаги только геометрические. Уточняем область внутри уже сгущённой окрестности.
RADII={1:(7.,4.),2:(4.,2.8)}


def reserve():
    start=time.monotonic()
    while psutil.virtual_memory().available<12*2**30:
        if time.monotonic()-start>7200:raise ValueError("RAM")
        time.sleep(20)


def build(family,level):
    reserve()
    person,leads=FAMILIES[family]
    _,folder,_,proof,_=src.static(person)
    old=OUT/(person+"_all_L1") if level==1 else WORK/family/"L1"
    before=read(old/"ready.json")
    check(sha(old/"mesh.mat")==before["sha"] and before["quality"]["passed"],"parent")
    loc=WORK/family/f"L{level}"
    loc.mkdir(exist_ok=True,parents=True)
    spec=dict(family=family,person=person,level=level,parent=before["sha"],leads=leads,
              radii=list(RADII[level]),prep=proof["prep"],root=proof["mesh"],program=sha(__file__))
    if (loc/"ready.json").is_file():
        info=read(loc/"ready.json")
        check(info["spec"]==spec and sha(loc/"mesh.mat")==info["sha"],"changed")
        return
    root=loadmat(folder/"mesh.mat",variable_names=["nodes_mm","elems","boundary"])
    x0,e0,b0=root["nodes_mm"],root["elems"]-1,root["boundary"]-1
    z=loadmat(old/"mesh.mat")
    x,e,b=z["nodes_mm"],z["elems"]-1,z["boundary"]-1
    selected=np.zeros(len(e),bool)
    all_points=centres(person,"all")
    for arms,rad in [(True,RADII[level][1]),(False,RADII[level][0])]:
        pts=np.unique(np.vstack([all_points[k] for k in leads if k.startswith("A")==arms]),axis=0)
        selected|=g.select_parents(x,e,pts,rad)
    print(family,level,"selected",selected.sum(),flush=True)
    dest=loc/str(time.time_ns())
    dest.mkdir()
    result,qc,_,hist=g.refine_screened(x,e,b,selected,dest,1200000,promotion_rounds=12,max_promoted=10000)
    check(result is not None and qc["passed"] and qc["all_positive"],"mesh quality")
    xx,ee,bb,ep,bp=result[:5]
    check(np.array_equal(xx[:len(x)],x) and np.array_equal(xx[:len(x0)],x0),"vertices")
    v=g.volumes(xx,ee)
    shape=g.boundary_identity(x,b,xx,bb,bp)
    rel=g.check_volumes(x,e,v,ep)
    parent=z["parent"].ravel()[ep]-1
    face=z["face_id"].ravel()[bp]-1
    orig=g.boundary_identity(x0,b0,xx,bb,face)
    check(shape["passed"] and orig["passed"],"surface")
    tot=g.check_volumes(x0,e0,v,parent)
    changed=np.flatnonzero(np.any(ee!=e0[parent],axis=1))
    print("nodes",len(xx),"changed",len(changed),flush=True)
    prep=pinned(folder/"preparation.local.json",proof["prep"])
    cfg=prep["configuration"]
    for file in [cfg["inputs"]["ct"],*cfg["inputs"]["masks"].values()]:
        check(sha(file)==prep["sources"][file],"source")
    ct,hu,masks,lab,_=g.core.load_inputs(cfg)
    del hu,masks
    prev_id=ep[changed]
    take=np.all(ee[changed]==e[prev_id],axis=1)
    prev_keys=z["changed"].ravel()-1
    idx=np.searchsorted(prev_keys,prev_id[take])
    check(np.array_equal(prev_keys[idx],prev_id[take]),"L1 lookup")
    fresh,_,meta=g.core.integrate_materials(xx,ee[changed[~take]],lab,ct.affine)
    frac={}
    for q,key in ((4096,"frac"),(1024,"low")):
        f=np.empty((len(changed),5),dtype=fresh[q].dtype)
        f[take]=z[key][idx]
        f[~take]=fresh[q]
        check(np.all(f>=0) and np.all(f*q==np.rint(f*q)) and np.all(f.sum(1)==1),"partition")
        frac[q]=f
    values=dict(nodes_mm=xx,elems=ee+1,boundary=bb+1,parent=parent+1,face_id=face+1,
                changed=changed+1,frac=frac[4096],low=frac[1024],
                immediate_parent=ep+1,immediate_face=bp+1)
    out=loc/"mesh.mat"
    check(not out.exists(),"prior mesh")
    g.matfile(out,values)
    back=loadmat(out)
    for k,a in values.items():check(np.array_equal(back[k],np.atleast_2d(a)),k)
    info=dict(spec=spec,sha=sha(out),nodes=len(xx),elements=len(ee),changed=len(changed),
              quality=qc,surface=shape,root_surface=orig,attempts=len(hist),integration=meta,
              immediate_rel=rel,root_rel=tot,leads=leads,reused=int(take.sum()))
    (loc/"ready.json").write_bytes(encode(info))
    print("ready",family,level,len(xx),flush=True)


if __name__=="__main__":
    for key in sys.argv[1:]:
        for level in (1,2):
            build(key,level)
            gc.collect()
