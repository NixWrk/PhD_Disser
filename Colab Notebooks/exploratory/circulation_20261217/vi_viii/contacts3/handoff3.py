"""Независимая сверка передаваемого списка площадок и выводов на границе L0."""
from collections import Counter
from itertools import combinations
from source3 import (np, HERE, OUT, PROJECT, ROLES, PRIOR, rows, read, require, save, sha,
                     checked, close, csv_out, loadmat)
from placements3 import support, cKDTree, AREA, area_centre
from geometry12 import clipped, connected
from surface_check import upper

POLE_COUNTS = {"A22":(2,2,2,2), "A14":(1,4,4,1)}
ANGLES = dict(top=90, bottom=270, front=180, back=0)
POSITIONS = dict(top="верх", bottom="низ", front="спереди", back="сзади")


def check_group(code, patches, status):
    require(status in ("prior","proposal") and (status=="prior")== (code in PRIOR),
            "Непригодный статус")
    order = [p for p,n in zip(ROLES,POLE_COUNTS.get(code,(1,1,1,1))) for _ in range(n)]
    require([p["pole"] for p in patches]==order,"Порядок и число физических площадок")
    pts = np.array([p["xyz"] for p in patches])
    require(pts.shape==(len(order),3) and np.isfinite(pts).all() and
            len(np.unique(pts,axis=0))==len(order),"Координаты")
    for p in patches:
        require(p["qc"]=="pass" and ("faces" in p) != ("radius" in p), "Тип площадки")
        if "faces" in p:
            a = np.asarray(p["faces"])
            require(a.dtype.kind in "iu" and a.ndim==1 and len(a)>0 and a.min()>=1
                    and len(set(a))==len(a),"Индекс грани")
        else:
            require(1.8 < p["radius"] < 3.2,"Радиус")
    if code.startswith("A"):
        require(all((p["xyz"][0]<0)==(p["pole"][1]=="+") for p in patches),"Сторона руки")
    elif code[0] in "LRB":
        sign = 1 if code.startswith("L") else -1
        require(np.all(pts[:,0]*sign>0) and np.all(np.diff(pts[:,1 if code.startswith("BV") else 2])>0),
                "Сторона или ось")
    else:
        require(code[0]=="T" and np.all(pts[:,1]<0), "Передняя поверхность")


def axis_for(pid):
    if pid.startswith("arm"):
        return {"front":(1,-1),"back":(1,1),"bottom":(2,-1)}.get(pid.split("_")[-1],(2,1))
    return (1,1) if pid[0] in "LR" else ((1,-1) if pid[0]=="T" else (0,-1))


def recheck(patches, pads, meta, mesh):
    x,b=mesh["nodes_mm"],mesh["boundary"]-1
    tri=x[b]
    centre=tri.mean(axis=1)
    r=dict(x=x,b=b,tree=cKDTree(centre),radius=np.linalg.norm(tri-centre[:,None,:],axis=2).max())
    diffs=[]
    for code,group in patches.items():
        ids=sum(meta["groups"][code]["groups"].values(),[])
        support(ids,pads)
        for obj,pid in zip(group,ids,strict=True):
            point=np.array(obj["xyz"])
            if "faces" in obj:
                faces=np.array(obj["faces"])-1
                require(np.max(faces)<len(b),"Грань вне границы")
                polygons=tri[faces]
            else:
                polygons,faces,measured,_=clipped(r,point,obj["radius"])
                close(measured,AREA,1e-6)
            require(connected(b[faces]) and set(np.unique(b[faces])+1)==set(pads[pid]["nodes_1"]),
                    "Связность или узлы")
            area, actual=area_centre(polygons)
            diffs.append([abs(area-obj["area"]),float(np.linalg.norm(actual-obj["centre"]))])
            require(abs(area/AREA-1)<.1 and np.linalg.norm(actual-point)<.75,"Площадь или перенос")
    require(np.max(diffs)<1e-8,"Восстановление по номерам граней и радиусам")
    gap={}
    for axis,sign in sorted(set(map(axis_for,pads))):
        ids=[pid for pid in pads if axis_for(pid)==(axis,sign)]
        flip=np.ones(3)
        flip[axis]=sign
        bbox=tri*flip
        distances=list(upper(bbox,np.array([pads[pid]["model"] for pid in ids])*flip,axis))
        gap.update(dict(zip(ids,distances,strict=True)))
    require(max(map(abs,gap.values()))<1e-5, "Проекция находится за наружной поверхностью")
    return np.max(diffs,axis=0),gap


def export():
    paths,report=checked()
    meta=read(OUT/"pads.json")
    require(meta["frame"]=="LPS" and meta["units"]=="mm" and meta["level"]==0 and
            meta["mesh_sha"]==report["mesh_sha"] and not any(meta[k] for k in ("verified","approved","shown")),
            "Паспорт геометрии")
    states=rows(HERE/"status.csv")
    require([s["lead"] for s in states]==[v["lead"] for v in rows(PROJECT/"coverage.csv") if v["person"]=="U3"]
            and Counter(s["status"] for s in states)=={"prior":5,"proposal":20,"missing":1},"Сводка")
    contacts=rows(OUT/"contacts.csv")
    require(sha(OUT/"contacts.csv")==meta["contacts_sha256"],"Смена контактов")
    patches=read(OUT/"patches.json")["U3"]
    pads=meta["pads"]
    require(list(patches)==[s["lead"] for s in states if s["status"]!="missing"] and "AE5" not in patches,
            "Состав для сборщика")
    all_rows,originals,distances,area_by_port=[],[],[],[]
    for code,seq in patches.items():
        g=meta["groups"][code]
        check_group(code,seq,g["status"])
        ids=sum(g["groups"].values(),[])
        source_rows=[a for a in contacts if a["lead"]==code]
        for j,(item,pid,entry) in enumerate(zip(seq,ids,source_rows,strict=True)):
            p=pads[pid]
            require(entry["pole"]==item["pole"] and entry["person"]=="U3" and
                    entry["status"]==g["status"] and entry["source"].startswith(pid+"|"+p["type"]+"|")
                    and entry["source"].endswith(f"area_mm2={item['area']:.8f}"),"Привязка CSV")
            close(np.array([float(entry[k+"_mm"]) for k in "xyz"]),item["xyz"])
            close(item["xyz"],p["model"])
            close(item["centre"],p["centre"])
            close(p["area_mm2"],item["area"])
            raw=dict(entry)
            for k,val in zip("xyz",p["raw"]):
                raw[k+"_mm"]=val
            originals.append(raw)
            pos=pid.split("_")[-1]
            axial=angle=arc=side=position=None
            if pid.startswith("arm"):
                angle=ANGLES[pos]
                position=POSITIONS[pos]
                side="R" if pid.startswith("arm0") else "L"
                axial=20 if "_U_" in pid else 120
            if "arc_mm" in g["measures"]:
                arc=g["measures"]["arc_mm"][j]
                side="L" if code.startswith("L") else "R"
            all_rows.append(dict(person="U3",lead=code,source=entry["source"],pole=entry["pole"],
                    status=entry["status"],index=j+1,kind=p["type"],nominal_diameter_mm=5,
                    area_mm2=p["area_mm2"],extent_mm=p["extent_mm"],offset_mm=p["offset_mm"],
                    transfer_mm=p["transfer_mm"],raw_to_ct_mm=p["ds_mm"],raw_to_L0_mm=p["dm_mm"],
                    margin_mm=p["margin_mm"],**{k+"_"+s+"_mm":v for k in ("model","centre")
                         for s,v in zip("xyz",p[k])},clip_radius_mm=p.get("radius_mm"),
                    faces_count=len(p["boundary_face_ids_1"]) if "faces" in item else None,
                    angle_deg=angle,axial_mm=axial,arc_mm=arc,position=position,side=side,
                    patch_qc=item["qc"],flag="",wire_polarity="unverified"))
        for pole,names in g["groups"].items():
            area_by_port.append(dict(person="U3",lead=code,pole=pole,physical_count=len(names),
                 area_mm2=round(sum(pads[n]["area_mm2"] for n in names),6),
                 span_min_mm=round(min(pads[n]["span_mm"] for n in names),6),
                 span_max_mm=round(max(pads[n]["span_mm"] for n in names),6)))
        for i,j in combinations(range(len(seq)),2):
            def distance(key):
                return np.linalg.norm(np.array(pads[ids[i]][key])-pads[ids[j]][key])
            arc=g["measures"].get("arc_mm")
            distances.append(dict(person="U3",lead=code,i=i+1,j=j+1,pole_i=seq[i]["pole"],pole_j=seq[j]["pole"],
                   raw_mm=distance("raw"),L0_mm=distance("model"),centres_mm=distance("centre"),
                   arc_mm=abs(arc[i]-arc[j]) if arc is not None else None))
    require(len(contacts)==len(all_rows)==110,"Лишние метки")
    mesh=loadmat(paths["mesh"],variable_names=["nodes_mm","boundary"])
    errors,gaps=recheck(patches,pads,meta,mesh)
    csv_out(OUT/"raw_contacts.csv",originals)
    csv_out(OUT/"pads.csv",all_rows)
    csv_out(OUT/"distance.csv",distances)
    csv_out(HERE/"ports.csv",area_by_port)
    require(len(meta["trials"])==7,"Проб должно быть семь")
    for rec in meta["trials"]:
        support(rec["active"]+rec["passive_v4_assumption"],pads)
    data=dict(max_abs_area_mm2=errors[0],max_xyz_error_mm=errors[1],max_ray_mm=max(map(abs,gaps.values())),
              positions=len({tuple(p["xyz"]) for seq in patches.values() for p in seq}),
              saved=sum("faces" in p for seq in patches.values() for p in seq),
              total=len(contacts),pairs=sum(t["simultaneous_pair"] for t in meta["trials"]),
              filenames={f:sha(OUT/f) for f in ("contacts.csv","patches.json","pads.json","static.npz",
                  "raw_contacts.csv","pads.csv","distance.csv","inputs.json","index.html")})
    save("handoff.json",data)
    print({k:v for k,v in data.items() if k!="filenames"})


if __name__=="__main__":
    export()
