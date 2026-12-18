"""ЭС3.9а. Вложенное сгущение с неизменными границами площадок."""
from pathlib import Path
import sys,time,gc,types,os,traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import pilot6 as p
from focus6 import bind6 as b
from pilot6 import sha,read,check,once,digest,now,atomic
from scipy.spatial import cKDTree
import numpy as np
m=b.geom
ROOT=HERE/"private"
SETS={"p1":("U1","L60 L100 L140 R60 R140"),"p3":("U3","L60 L100 R60 R100 R140")}
for who,names in [(1,"B60 B80 B100 B120"),(3,"B80 B100 BV60 BV140")]:
    for k in names.split():SETS[str(who)+k]=("U"+str(who),k)
def targets(name):return SETS[name][1].split()
FAM={name:(w,targets(name)+["A","A22","A_rev"]+(["T4"] if name=="p3" else [])) for name,(w,_) in SETS.items()}
geom=types.SimpleNamespace(**dict(vars(m),WORK=ROOT,FAMILIES=FAM))
def bind(fn,**kw):return types.FunctionType(fn.__code__,dict(fn.__globals__,**kw),fn.__name__,fn.__defaults__)
def path(name,i):return ROOT/name/f"L{i}" if i else ROOT/"pre"/name/"L1"
def prior(name,i):
    if i==2:return path(name,1)
    if i==1 and not name.startswith("p"):return path(name,0)
    return m.OUT/(FAM[name][0]+"_all_L1")
def loadgrid(person,name,level):
    loc=path(name,level)
    grid=read(loc/"ready.json")
    spec=grid["spec"]
    parent=prior(name,level)
    check(grid["sha"]==sha(loc/"mesh.mat") and grid["quality"]["passed"] and
          grid["surface"]["passed"] and grid["root_surface"]["passed"] and
          spec["program"]==sha(__file__) and spec["person"]==person and spec["family"]==name and
          spec["level"]==(level or 1) and spec["leads"]==FAM[name][1] and grid["nodes"]<=1200000 and
          spec["parent"]==read(parent/"ready.json")["sha"]==sha(parent/"mesh.mat"),"mesh")
    return loc,grid
make=bind(b.make,geom=geom,grid_info=loadgrid,use=lambda fn,grids=loadgrid:b.use(fn,grids))
corrected=bind(b.corrected,geom=geom,grid_info=loadgrid)
class Parent:
    def __init__(self,src):self.src=src
    def __truediv__(self,key):return self.src
class Method:
    def __init__(self,name,i):self.name=name;self.i=i
    def __getattr__(self,key):return getattr(m.g,key)
    def select_parents(self,x,e,points,radius):
        if radius==0:return np.zeros(len(e),bool)
        name=self.name;i=self.i
        keys=m.centres(FAM[name][0],"all")
        pts=np.unique(np.vstack([keys[k] for k in targets(name)]),axis=0)
        if name.startswith("p") or not i:return m.g.select_parents(x,e,pts,radius)
        z=m.loadmat(prior(name,i)/"mesh.mat",variable_names=["changed","frac"])
        f=z["frac"][:,4]
        idx=z["changed"].ravel()[(f>0)&(f<1)]-1
        dist=cKDTree(pts).query(x[e[idx]].mean(1))[0]
        keep=np.zeros(len(e),bool);keep[idx[dist<=radius]]=True
        check(keep.any(),"empty")
        return keep
def build(name,i):
    loc=path(name,i)
    if (loc/"ready.json").is_file():loadgrid(FAM[name][0],name,i);return
    if i==0:radii=[5.8,5.2,4.7]
    elif name.startswith("p"):radii=[7.,6.] if i==1 else [4.5,4.,3.5,3.]
    else:radii=[4.4,4.] if i==1 else [3.8,3.55,3.25,3.,2.8]
    for rad in radii:
        try:
            print(now(),name,i,rad,flush=True)
            fn=bind(m.build,WORK=ROOT if i else ROOT/"pre",FAMILIES=FAM,RADII={i or 1:(rad,0.)},g=Method(name,i),__file__=__file__,
                    OUT=Parent(prior(name,i)))
            fn(name,i or 1)
            break
        except ValueError as ex:
            if "bounded shape/resource screens" not in str(ex) or rad==radii[-1]:raise
            print("shape/size refusal",rad,flush=True);gc.collect()
def run(names):
    import auto6
    for name in names:
        loc=ROOT/name;loc.mkdir(parents=True,exist_ok=True)
        def mark(stage,**kw):atomic(loc/"state.json",dict(stage=stage,pid=os.getpid(),at=now(),**kw))
        with auto6.lock(loc/"mesh.lock"):
            try:
                for i in ([1,2] if name.startswith("p") else [0,1,2]):
                    if (ROOT/"STOP").exists():mark("paused");return
                    mark("grid",level=i);build(name,i);gc.collect()
                for i in [1,2]:
                    if (ROOT/"STOP").exists():mark("paused");return
                    mark("materials",level=i);make(name,i);gc.collect()
                mark("ready")
            except Exception as x:
                mark("failed",reason=str(x));traceback.print_exc()
if __name__=="__main__":run(sys.argv[1:])
