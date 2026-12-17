"""ЭС3.8. Контроль сгущения только на границе жира в окрестности B60."""
import sys,types,gc
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
if __package__:
    from . import bind6 as b
else:
    import bind6 as b
m=b.geom
from refine6 import sha,read,check,digest
WORK=m.WORK/"interface"
BASE=m.WORK/"side60/L1"
RADII={1:(4.5,0.),2:(4.,0.)}


class Parent:
    def __truediv__(self,key):
        check(key=="U3_all_L1","parent")
        return BASE


class Selection:
    def __init__(self,prior):
        self.prior=prior

    def __getattr__(self,key):return getattr(m.g,key)

    def select_parents(self,x,e,pts,radius):
        keep=np.zeros(len(e),bool)
        if not radius:return keep
        src=m.loadmat(self.prior/"mesh.mat",variable_names=["changed","frac"])
        f=src["frac"][:,4]
        ids=src["changed"].ravel()[(f>0)&(f<1)]-1
        check(len(pts)==4,"B60")
        d=cKDTree(pts).query(x[e[ids]].mean(1))[0]
        keep[ids[d<=radius]]=True
        check(keep.any(),"empty")
        return keep


def build(level):
    prev=BASE if level==1 else WORK/"side60/L1"
    fun=m.build
    config=dict(fun.__globals__,g=Selection(prev),WORK=WORK,RADII=RADII,OUT=Parent(),__file__=__file__)
    types.FunctionType(fun.__code__,config)("side60",level)


def grid_info(person,family,level):
    check(person=="U3" and family=="side60" and level in (1,2),"interface")
    loc=WORK/family/f"L{level}"
    meta=read(loc/"ready.json")
    prev=BASE if level==1 else WORK/family/"L1"
    spec=meta["spec"]
    check(spec["program"]==sha(__file__) and spec["radii"]==list(RADII[level]) and
          spec["parent"]==read(prev/"ready.json")["sha"]==sha(prev/"mesh.mat") and
          spec["level"]==level and spec["person"]==person and spec["family"]==family and
          meta["quality"]["passed"] and meta["surface"]["passed"] and meta["root_surface"]["passed"] and
          meta["sha"]==sha(loc/"mesh.mat") and meta["nodes"]<=1200000,"interface identity")
    return loc,meta


def make(level):
    config=dict(b.make.__globals__,grid_info=grid_info,use=lambda fn,grids=grid_info:b.use(fn,grids))
    types.FunctionType(b.make.__code__,config)("side60",level)


def corrected(req,family):
    fn=b.corrected
    return types.FunctionType(fn.__code__,dict(fn.__globals__,grid_info=grid_info))(req,family)


if __name__=="__main__":
    for level in (1,2):
        build(level)
        gc.collect()
    for level in (1,2):
        make(level)
        gc.collect()
