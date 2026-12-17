"""ЭС3.3. Те же девять проб VI на принятой исходной сетке V. Без запуска MATLAB."""
from io import BytesIO
from pathlib import Path
import hashlib
import sys
import numpy as np
from scipy.io import loadmat, savemat
from scipy.sparse import coo_matrix
from size import kernel as k, protocol6 as p
from runner7.adapter7 import _parent
from .history import II, HERE, VERSION, plans, saved, check

PRIVATE = HERE/"private"
ANCHORS = {"U1_R1":"da306de537405213153d5bdb7f763af5441c07a3ee15202c732dcace78c80bf5",
           "U1_R2":"5d8444037e12ea0d3f611b8df81ceb0efe5eb6a38aec1a566361af957d8d9c65"}
PATCH = "777474c4bd3091bf32f5b7c6a322bbed891525e6731674224da51cf3188ae957"
ROLES = ["I+","V+","V-","I-"]


def _arm(x, faces):
    # Интеграл произведений базисных функций P1 на всех гранях одного вывода.
    ids, ix = np.unique(faces,return_inverse=True)
    ix=ix.reshape(-1,3)
    a,b,c = x[faces-1].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    check((area>0).all(),"arm_area")
    mass = area[:,None,None]*(np.eye(3)+1)/12*1.e-6/.01
    m=coo_matrix((mass.ravel(),(np.repeat(ix,3,axis=1).ravel(),np.tile(ix,(1,3)).ravel())),
                 shape=(len(ids),len(ids)))
    return ids,m.toarray()


def _write(data):
    stream=BytesIO()
    savemat(stream,data)
    raw=b"MATLAB 5.0 MAT-file, ES3.3 VI on V".ljust(116,b" ")+stream.getvalue()[116:]
    digest=hashlib.sha256(raw).hexdigest()
    PRIVATE.mkdir(exist_ok=True)
    path=PRIVATE/(digest+".mat")
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(p.sha(path)==digest,"pads_readback")
    return dict(path=str(path),sha=digest)


def _pads(r,old,meta):
    files=old["files"]
    folder=II/"pads/private"/f"U1_L{r['level']}"
    receipt=p.pinned(folder/"ready.json",meta["pads"])
    check([x.replace("−","-") for x in receipt["roles"]]==ROLES
          and receipt["mesh_sha"]==files["mesh"]["sha"] and receipt["mesh_marker_sha"]==meta["grid"]
          and receipt["support_sha"]==files["support"]["sha"]
          and receipt["pads_sha"]==files["pads"]["sha"],"pads_origin")
    geom=p.pinned(folder/"geometry.json",receipt["geometry_sha"])["contacts"]
    patches=p.pinned(HERE.parent/"contacts12/private/patches.json",PATCH)["U1"]
    for key in ("pads","support"):
        k.file_info(**dict(path=files[key]["path"],expected=files[key]["sha"]))
    pd=loadmat(files["pads"]["path"])
    extra=loadmat(files["support"]["path"])
    current=loadmat(r["files"]["pads"]["path"])
    x=loadmat(files["mesh"]["path"],variable_names=["nodes_mm"])["nodes_mm"]
    now=loadmat(r["files"]["mesh"]["path"],variable_names=["nodes_mm"])["nodes_mm"]
    n=len(r["leads"])*4
    terminal=np.arange(1,n+1)
    check(pd["zc"].item()==current["zc"].item()==.01 and
          np.array_equal(current["terminal"].ravel(),terminal),"terminal_order")
    result=dict(zc=.01,terminal=terminal,area_mm2=[])
    audit=[]
    for i,lead in enumerate(r["leads"]):
        check([v["pole"] for v in patches[lead]]==ROLES,"polarity")
        for j,patch in enumerate(patches[lead],1):
            key=f"{lead}_{j}"
            tag=str(4*i+j)
            if lead=="A":
                ids,m=_arm(x,pd[f"face{j}"])
            else:
                ids,m=extra["nodes"+key].ravel(),extra["mass"+key]
            area=float(m.sum()*.01*1.e6)
            centre=x[ids-1].T@m.sum(1)/m.sum()
            vi=current["mass"+tag]
            centre6=now[current["nodes"+tag].ravel()-1].T@vi.sum(1)/vi.sum()
            da=max(abs(area-a) for a in (patch["area"],vi.sum()*.01*1.e6,
                                          current["area_mm2"].ravel()[4*i+j-1]))
            dc=max(float(np.linalg.norm(centre-a)) for a in (centre6,patch["centre"],geom[key]["centre"]))
            check(patch["qc"]=="pass" and da<1.e-4 and dc<1.e-5 and
                  np.linalg.norm(np.array(geom[key]["model"])-patch["xyz"])<1.e-7,"contact_change")
            result["nodes"+tag]=ids
            result["mass"+tag]=m
            result["area_mm2"].append(area)
            audit.append(dict(lead=lead,pole=patch["pole"],area_error_mm2=float(da),centre_error_mm=dc))
    return _write(result),audit


def _geometry(r,old,meta):
    folder,record=k.geometry(r["anchor"])
    check(p.sha(folder/"geometry.json")==ANCHORS[r["anchor"]] and
          record["key"]==r["geometry"] and record["region_sha"]==r["files"]["region"]["sha"],
          "anchor_geometry")
    grid=record["grids"][str(r["level"])]
    check(grid["version"]==p.II and grid["nodes"]==old["nodes"] and all(
        grid[key+"_sha"]==old["files"][key]["sha"] and
        Path(grid[key])==Path(old["files"][key]["path"]) for key in ("mesh","parts")),"grid_origin")
    mesh=Path(grid["mesh"])
    ready=p.pinned(mesh.parent/"ready.json",meta["grid"])
    material=p.pinned(mesh.parent/"parts_fresh.json",meta["operator"])
    check(ready["sha"]==material["mesh"]==grid["mesh_sha"] and ready["quality"]["passed"]
          and ready["parent_sha"]==record["info"]["static"]["mesh"]
          and material["sha"]==grid["parts_sha"] and material["variant"]=="fresh"
          and material["zone"]==grid["zone_sha"] and material["units"]=="m","grid_quality")
    region=loadmat(folder/"region.mat")
    cells=loadmat(mesh,variable_names=["elems","nodes_mm","parent","changed","frac"])
    ref=loadmat(r["files"]["mesh"]["path"],variable_names=["nodes_mm"])["nodes_mm"]
    k.compatible(region,cells,ref,grid["nodes"])
    del cells,ref
    check(p.sha(p.HERE/"verify6.py")=="154f9bcf2bcb153536ee10cd8a436672666129533ef07b2915d63761a38e4b93",
          "verify6_version")
    sys.path.insert(0,str(p.HERE))
    try:
        from size.verify6 import match_v
    finally:
        sys.path.pop(0)
    steps={v["step_ml"]:next(i for i in v["integrations"] if i["points"]==4096)
           for v in record["steps"]}
    f=folder/steps[0]["file"]
    check(p.sha(f)==steps[0]["sha"],"zero_geometry")
    return match_v(int(r["anchor"][-1]),region,loadmat(f)["counts"],
                   {h:v["ml"] for h,v in steps.items()})


def request6(original):
    """Вход — подлинный запрос VI. Выход — dict для size6.m и size.kernel.decode."""
    r=original
    check(isinstance(r,dict) and r.get("anchor") in ANCHORS,"U1_only")
    batch=_parent(r)
    source=plans()
    jobs=[j for j in source[1]["tasks"] if j["level"]==r["level"] and
          j["rr"]==int(r["anchor"][-1]) and j["policy"]==r["policy"] and
          set(source[1]["cases"][j["case"]]["leads"])==set(r["leads"])]
    check(len(jobs)==1,"no_V_placement")
    job=jobs[0]
    old,_=saved(job,source)
    for field,path in (("contact_code",II.parent/"series/contact_set.m"),
                       ("arm_code",II.parent/"paired/arm_faces.m"),
                       ("boundary_code",p.CORE.parent/"trkg4_cem_contact_matrix.m"),
                       ("driver",p.CT/"inverse_series/electric/one5.m")):
        check(p.sha(path)==old[field],"V_program")
    for f in r["files"].values():
        k.file_info(f["path"],f["sha"])
    meta=source[0]["inputs"][f"U1_L{r['level']}_fresh"]
    count,steps,err=_geometry(r,old,meta)
    pads,audit=_pads(r,old,meta)
    contacts={key:r[key] for key in ("subject","level","device","frequency","leads","ports","record_id")}
    contacts.update(pads,mesh_sha=meta["files"]["mesh"],verified=True,
                    shown=r["confirmed"],approved=r["confirmed"])
    packet=k.prepare(r["anchor"],r["level"],r["policy"],contacts,points=r["points"])
    check(packet["status"]=="ready",str(packet["reasons"]))
    q=packet["request"]
    check(all(q[key]==value for key,value in r.items() if key not in ("id","files","nodes"))
          and all(q["files"][key]["sha"]==val["sha"] for key,val in r["files"].items()
                  if key not in ("mesh","parts","pads")),"changed_experiment")
    q.pop("id")
    q["legacy6"]=dict(parent_id=r["id"],input_sha=p.digest(r),batch_id=batch["batch_id"],
                      version=VERSION,case=job["id"],source_sha=p.digest(old),program=p.sha(__file__),
                      common_cells=int(count),volumes=steps,max_volume_error_ml=float(err),
                      max_area_error_mm2=max(row["area_error_mm2"] for row in audit),
                      max_centre_error_mm=max(row["centre_error_mm"] for row in audit))
    q["id"]=p.digest(q)
    return q
