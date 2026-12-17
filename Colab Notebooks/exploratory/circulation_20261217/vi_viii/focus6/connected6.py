"""Перенос подключённой сборки 2×2 на руки У3. Исходные площадки сохранены."""
from . import bind6 as b
from refine6 import check,read,sha,encode,digest,g
from size import kernel
import pack6
import numpy as np


def pair(level):
    loc,grid=b.grid_info("U3","side60",level)
    ps=pack6.proposals("U3")
    desc,=[x for x in pack6.physical()[0] if x["person"]=="U3" and x["leads"]=="B60+A22" and x["record_id"].endswith("/006")]
    surf=pack6.Boundary(g.loadmat(loc/"mesh.mat",variable_names=["nodes_mm","boundary","face_id"]))
    active={k:[surf.project(q) for q in ps[k]] for k in ("B60","A22")}
    data,ports,leads=pack6.assemble(desc,ps,active,surf.surface)
    path=loc/"pads/connected.mat"
    if not path.exists():g.matfile(path,data)
    saved=g.loadmat(path)
    for k,v in data.items():check(np.array_equal(saved[k],np.atleast_2d(v)),"readback")
    kernel.check_pads(saved,surf.surface,len(ports))
    pad=dict(subject="U3",level=level,mesh_sha=grid["sha"],leads=leads,record_id=desc["record_id"],
             ports=ports.tolist(),path=str(path),sha=sha(path),device="Scorpion",frequency=100000,
             verified=True,program=sha(__file__),contacts=digest({k:ps[k] for k in leads}))
    flag=loc/"pads/connected.json"
    if not flag.exists():flag.write_bytes(encode(pad))
    check(read(flag)==pad,"receipt")
    return pad


def connected(req,pad):
    loc,grid=b.grid_info("U3","side60",req["level"])
    check(req["subject"]=="U3" and req["leads"]==["B60","A22"] and req["confirmed"] and
          all(req[x]==pad[x] for x in ("record_id","leads","ports","device","frequency","level")),"A22")
    for key in ("terminal","area_mm2","zc"):
        a=g.loadmat(req["files"]["pads"]["path"],variable_names=[key])[key]
        np.testing.assert_allclose(a,g.loadmat(pad["path"],variable_names=[key])[key],rtol=0,atol=1.e-5)
    obj=kernel.prepare(req["anchor"],req["level"],req["policy"],dict(pad,approved=True,shown=True),
                       points=req["points"],external_grid=read(loc/"parts.json"))
    check(obj["status"]=="ready",str(obj["reasons"]))
    return obj["request"],obj["steps"]
