"""VII. Отдельная привязка B60 У3 после уточнения границы жира."""
from . import adapter7 as a
from .adapter7 import (p,check,base,np,loadmat,json,hashlib,lru_cache,Path)
from focus6 import final_bind6 as b,interface6 as geom,bind6
import types


def scope(src,dst):
    for r in (src,dst):base._identity(r,"VI")
    check(src["subject"]=="U3" and "B60" in src["leads"],"B60")
    check(set(src)==set(dst) and all(src[k]==dst[k] for k in src.keys()-{"nodes","files","id"})
          and src["files"].keys()==dst["files"].keys(),"conditions")
    root=geom.WORK/"side60"/f"L{src['level']}"
    check(all(Path(dst["files"][k]["path"])==root/(k+".mat") for k in ("mesh","parts"))
          and src["id"]!=dst["id"],"origin")
    return "side60",root


def fingerprint(src,dst,root):
    old=a._fingerprint(src,dst,root)
    parent=geom.BASE if src["level"]==1 else root.parent/"L1"
    return old+tuple((str(f),f.stat().st_size,f.stat().st_mtime_ns,f.stat().st_ino) for f in
        [parent/"mesh.mat",parent/"ready.json",Path(geom.__file__),Path(b.__file__)])


@lru_cache(maxsize=32)
def verify(before,after,signature):
    src,dst=json.loads(before),json.loads(after)
    family,root=scope(src,dst)
    if a._connected(src):
        check(p.sha(b.connected6.__file__)==a.CONNECTED,"connected_version")
        pad=a._connected_pad(src,root,bind6.pack6.proposals("U3"))
        rebuilt,_=b.connected(src,pad)
    else:rebuilt,_=b.corrected(src)
    check(p.encode(rebuilt)==after,"request")
    for f in src["files"].values():base._file(f)
    x,y=(loadmat(r["files"]["mesh"]["path"],variable_names=["nodes_mm"])["nodes_mm"] for r in (src,dst))
    old,new=(loadmat(r["files"]["region"]["path"]) for r in (src,dst))
    order=a._mapping(old,new,x,y)
    same=a._state_files_match(src,dst,order)
    t0,a0,c0=a._positions(src,x)
    t1,a1,c1=a._positions(dst,y)
    da=float(np.max(np.abs(a0-a1)))
    dc=float(np.max(np.linalg.norm(c0-c1,axis=1)))
    check(np.array_equal(t0,t1) and da<1.e-4 and dc<1.e-5,"contact")
    check(signature==fingerprint(src,dst,root),"files_changed")
    meta=dict(family=family,cells=len(order),reordered=int(np.count_nonzero(order!=np.arange(len(order)))),
              order_sha=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
              contacts=len(t0),area_error_mm2=da,centre_error_mm=dc,verified_steps=len(p.STEPS),
              grid_sha=p.sha(root/"ready.json"),parts_sha=p.sha(root/"parts.json"),pad_manifest=a._pad_manifest(src),
              pads_sha=p.sha(root/"pads"/a._pad_manifest(src)),selection=p.sha(geom.__file__),binding=p.sha(__file__))
    return None if same else order,meta


edge=types.FunctionType(a.make7.__code__,dict(a.make7.__globals__,_scope=scope,_bind=verify,_fingerprint=fingerprint))


def make7(src,dst,geometry):
    return (edge if src["subject"]=="U3" else a.make7)(src,dst,geometry)


def decode7(req,result):
    if req["subject"]=="U3":
        flag=req["remesh7"]
        check(flag["selection"]==p.sha(geom.__file__) and flag["binding"]==p.sha(__file__),"interface7")
    return a.decode7(req,result)


compare6=a.compare6
