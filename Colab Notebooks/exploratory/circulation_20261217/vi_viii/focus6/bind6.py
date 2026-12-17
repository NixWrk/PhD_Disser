"""Контроль ЭС3.3. Перенос тех же площадок и проверка индивидуальной сетки."""
from pathlib import Path
import sys,time,gc,types,shutil
if __package__:
    from . import nested6 as geom
else:
    import nested6 as geom
from refine6 import sha,read,encode,check,digest,g
from size import kernel
import materials6,pack6,passive6
import numpy as np


def grid_info(person,family,level):
    who,leads=geom.FAMILIES[family]
    check(person==who and level in (1,2),"scope")
    loc=geom.WORK/family/f"L{level}"
    grid=read(loc/"ready.json")
    spec=grid["spec"]
    check(grid["sha"]==sha(loc/"mesh.mat") and grid["quality"]["passed"] and
          grid["surface"]["passed"] and grid["root_surface"]["passed"] and
          spec["program"]==sha(geom.__file__) and spec["person"]==person and spec["family"]==family and
          spec["level"]==level and spec["leads"]==leads and grid["nodes"]<=1200000,"supplement")
    old=geom.OUT/(person+"_all_L1") if level==1 else geom.WORK/family/"L1"
    check(spec["parent"]==read(old/"ready.json")["sha"]==sha(old/"mesh.mat"),"parent")
    return loc,grid


class Files:
    """Создание нового файла в закрытом каталоге с проверкой SHA после копирования."""
    def __getattr__(self,key):return getattr(g,key)
    def publish(self,src,dest):
        with src.open("rb") as f,dest.open("xb") as target:
            shutil.copyfileobj(f,target,4*2**20)
        check(sha(src)==sha(dest),"parts copy")


def use(fn,grids=grid_info):
    # Исходные модули VI неизменны. Подменяем только адрес сетки и способ записи файла.
    return types.FunctionType(fn.__code__,dict(fn.__globals__,grid_info=grids,g=Files()),fn.__name__,fn.__defaults__)


def make(family,level):
    person,leads=geom.FAMILIES[family]
    loc,grid=grid_info(person,family,level)
    t=time.monotonic()
    while g.room(loc):
        check(time.monotonic()-t<7200,"memory")
        time.sleep(10)
    rec=use(materials6.properties)(person,family,level)
    check(rec["mesh_sha"]==grid["sha"] and rec["builder"]==sha(materials6.__file__),"parts")
    if not (loc/"pads/report.json").exists():use(pack6.build)(person,family,level)
    report=read(loc/"pads/report.json")
    check(report["contacts"]==digest({k:v for k,v in pack6.proposals(person).items() if k in leads})
          and report["program"]==sha(pack6.__file__),"pads")
    if family=="side60" and not (loc/"pads/passive.json").exists():
        use(passive6.build,lambda who,_,lev:grid_info(who,family,lev))(level)
    print(family,level,"READY",flush=True)


def corrected(req,family):
    level=req["level"]
    person=req["subject"]
    check(req["id"]==digest({k:v for k,v in req.items() if k!="id"}) and req["confirmed"] and
          req["device"]=="Scorpion" and req["frequency"]==100000 and req["study"]=="VI" and
          req["driver"]==sha(kernel.DRIVER),"original")
    loc,grid=grid_info(person,family,level)
    rec=read(loc/"parts.json")
    report=read(loc/"pads/report.json")
    check(req["files"]["mesh"]["sha"]==read(geom.OUT/f"{person}_all_L{level}"/"ready.json")["sha"]
          and rec["mesh_sha"]==grid["sha"] and rec["builder"]==sha(materials6.__file__) and
          report["sha"]==grid["sha"] and report["program"]==sha(pack6.__file__),"origin")
    opts=[v for v in report["sets"].values() if v.get("verified") and v["leads"]==req["leads"]
          and v["record_id"]==req["record_id"] and v["ports"]==req["ports"]]
    if len(req["ports"])>4*len(req["leads"]):
        check(family=="side60","unknown passive")
        opts=[read(loc/"pads/passive.json")]
    check(len(opts)==1,"one set")
    pad=opts[0]
    check(pad["verified"] and pad["ports"]==req["ports"] and
          pad["record_id"]==req["record_id"] and pad["leads"]==req["leads"],"polarity")
    for key in ("terminal","area_mm2","zc"):
        a=g.loadmat(req["files"]["pads"]["path"],variable_names=[key])[key]
        b=g.loadmat(pad["path"],variable_names=[key])[key]
        np.testing.assert_allclose(a,b,rtol=0,atol=1.e-5)
    obj=kernel.prepare(req["anchor"],level,req["policy"],dict(pad,approved=True,shown=True),
                       points=req["points"],external_grid=rec)
    check(obj["status"]=="ready",str(obj["reasons"]))
    ans=obj["request"]
    for field in ("anchor","subject","steps","leads","record_id","ports","points","policy","rho","level","geometry"):
        check(req[field]==ans[field],"unrelated change")
    return ans,obj["steps"]


if __name__=="__main__":
    for key in sys.argv[1:]:
        fam,lev=key.split(":")
        make(fam,int(lev))
        gc.collect()
