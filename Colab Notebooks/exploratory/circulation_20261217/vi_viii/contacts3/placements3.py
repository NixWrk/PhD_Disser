"""Воспроизведение площадок v4 и независимые предложения только по анатомии У3."""
from source3 import (HERE, OUT, PROJECT, LPS, ROLES, PRIOR, rows, read, sha, save, checked,
                     csv_out, close, require, loadmat, np, nib)
import sys
import trimesh
import pyvista as pv
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy import ndimage as ndi
from ct_fem_contact_placement import skin_arc
from contacts import area_centre, cut_contacts
from pads import disk, AREA
import prepare_view as view

# Функция traced пользуется переданной поверхностью, не открывает чужие паспорта.
sys.path.insert(0, str(HERE.parent/"contacts12"))
from sources12 import traced

OFF = np.array([-.5,-.25,.25,.5])
TT = ("arm0_I","arm0_U","arm1_U","arm1_I")
TITLES = {"A":"ТТРКГ 1×1", "A_rev":"Перестановка I и V", "A22":"ТТРКГ 2×2",
          "A14":"ТТРКГ 1×4", "AE5":"АЕПС-5 · эскиз на правой руке"}
for k in range(2,8):
    TITLES["T"+str(k)] = "ТЕПС-"+str(k)
for prefix, title, sizes in [("B","Справа вдоль тела",[60,80,100,120,140]),
                             ("BV","Справа поперёк",[60,140]),
                             ("R","Спина справа",[60,100,140,200]),
                             ("L","Спина слева",[60,100,140,200])]:
    for k in sizes:
        TITLES[prefix+str(k)] = f"{title} · {k} мм"


def origin(code):
    if code in PRIOR:
        return ("prior","Центры и площадки модели v4. Координаты на человеке не измерены.",
                "22.10.2026 · геометрия v4")
    if code == "AE5":
        return ("missing","Нет пробы и привязки АЕПС. В эскизе V− совпадает с I+ на правой руке ТТРКГ.",
                "protocol")
    desc = {"A14":"Пары V дополнены спереди и сзади на цилиндрах.",
            "A_rev":"Пары I и V поменяны местами на тех же верхних площадках."}
    label = desc.get(code)
    if code.startswith("BV"):
        label = "Вторая ось через центр продольной сборки. Положительные полюса спереди."
    if code.startswith("T"):
        label = "Предложение по контуру сердца и передней поверхности. Знаки полюсов условны."
    if code[0] in "LR":
        label = "Продольная дуга над лёгким. Отступ задан от середины проекции лёгких."
    return ("proposal", label or "Дополнительный размер на той же продольной дуге справа.",
            "модель рук У3" if code.startswith("A") else "индивидуальная КТ У3")


def reference(paths):
    plan, config, meta, qc = map(lambda k:read(paths[k]), ("arms","config","contacts","cem"))
    old = plan["reconstructed_centres"]
    require(not plan["measured_positions"] and plan["original_centres_preserved_separately"]
            and config["contacts"]["physical_centres_lps_mm"] == old
            and config["contacts"]["scenarios"] == meta["scenarios"], "План и паспорт")
    saved = {}
    for s, case in zip(meta["scenarios"],qc["scenarios"],strict=True):
        name, tt, role = s["id"].split("_")
        d = name[1:]
        names = ["TT_I0","TT_U0","TT_U1","TT_I1"] if role=="ttrkg" else list("AMNB")
        require(case["id"] == s["id"] and s["drive_groups"] == names[::3]
                and s["measure_groups"] == names[1:3], "Полярность выводов")
        for i,k in enumerate(names):
            ids = ([TT[i]+"_top"] + ([TT[i]+"_bottom"] if tt=="TT2x2" else [])
                   if role == "ttrkg" else ["side"+d+"_"+k])
            require(s["groups"][k] == ids, "Состав вывода")
        for q in case["contacts"]:
            pid = q["id"]
            close(q["raw_lps_mm"],old[pid]["raw_lps_mm"])
            require(q == saved.setdefault(pid,q), "Площадка зависит от схемы")
    require(len(saved)==20 and len(meta["scenarios"])==8, "Покрытие v4")
    return plan, config, saved


def arm_points(plan, config, raw):
    leads = {}
    for j,cyl in enumerate(config["synthetic_cylinders"]):
        join = plan["joins"][j]
        x, sign = cyl["cut_x_mm"], cyl["direction"]
        y,z = join["centre_yz_mm"]
        r = join["radius_mm"]
        close(r*2*np.pi,370)
        require(sign == 2*j-1 and sign*x>0 and join["cross_section_covered_fraction"]>1-1e-8,
                "Сторона руки или стык")
        for kind,dx in (("I",120),("U",20)):
            prefix = f"arm{j}_{kind}_"
            for side,dz in (("top",r),("bottom",-r)):
                close(raw[prefix+side],[x+sign*dx,y,z+dz])
        for tag,dy in (("front",-r),("back",r)):
            raw[f"arm{j}_U_{tag}"] = [x+sign*20,y+dy,z]
        if j==0:
            # Отдельный эскиз на одной прямой, без утверждения о соответствии схеме статьи.
            require(cyl["outward_length_mm"]>=160, "Длина цилиндра")
            for name,d in zip("AMNB",90+120*OFF):
                raw["armAE_"+name] = [x+sign*d,y,z+r]
    for code in ("A","A22","A14","A_rev"):
        groups = {}
        order = TT if code!="A_rev" else (TT[1],TT[0],TT[3],TT[2])
        for pole,prefix in zip(ROLES,order):
            pads = ["top"]
            if code=="A22":
                pads += ["bottom"]
            if code=="A14" and pole.startswith("V"):
                pads += ["bottom","front","back"]
            groups[pole] = [prefix+"_"+tag for tag in pads]
        leads[code] = groups
    leads["AE5"] = {p:["armAE_"+k] for p,k in zip(ROLES,"AMNB")}
    return leads


def thorax(paths, plan, report):
    pts, prior = traced(dict(plan=plan,skin_path=paths["surface"]))
    require(prior=={"B60","B100","B140"}, "Три боковые сборки")
    h = np.asarray(report["heart_bbox_ijk"])
    mid = report["heart_center_lps_mm"]
    half = np.abs(np.diff(nib.affines.apply_affine(report["affine_lps_mm"],h),axis=0)[0])/2
    ct = nib.load(paths["ct"])
    subject = read(paths["passport"])["subject_alias"]
    _, mask, step, origin_mm = view.source_arrays(dict(affine=LPS@ct.affine, ct=ct, subject=subject))
    body, lung = mask("body"),mask("lung")
    def front(x,z):
        i,k = np.rint(([x,z]-origin_mm[::2])/step[::2]).astype(int)
        idx = np.flatnonzero(body[i,:,k])
        require(len(idx)>0 and idx[0]>0, "Обрезка спереди")
        return origin_mm+step*np.array([i,idx[0]-.5,k])
    # Нормированные смещения от центра исходной маски, исключая любые чужие координаты.
    patterns = {
        "T2":[(-1.3,1.35),(-.65,.675),(.65,-.675),(1.3,-1.35)],
        "T3":[(-1.6,1.55),(-.65,-1),(.65,-1),(1.6,1.55)],
        "T4":[(0,1.45),(0,.725),(0,-.725),(0,-1.45)],
        "T5":[(0,.70),(0,.35),(0,-.35),(0,-.70)],
        "T6":[(-.65,-.48),(-.65,.48),(.65,.48),(.65,-.48)],
        "T7":[(-.65,.48),(.65,.48),(.65,-.48),(-.65,-.48)]}
    for code, pattern in patterns.items():
        pts[code] = np.array([front(mid[0]+x*half[0],mid[2]+z*half[2]) for x,z in pattern])
    # Сечение задней поверхности. В базисе (-Y,X,Z) спина имеет наименьшую первую координату.
    mesh = pv.read(paths["surface"])
    tri = mesh.points[mesh.faces.reshape(-1,4)[:,1:]].astype(float)
    cols = np.flatnonzero(lung.any(axis=(1,2)))
    x0 = origin_mm[0]+step[0]*(cols.min()+cols.max())/2
    sizes = [60,100,140,200]
    offsets = np.unique(np.r_[0,np.outer(sizes,OFF).ravel()])
    lines = {}
    for side,sign in [("R",-1),("L",1)]:
        x = x0+70*sign
        i = round((x-origin_mm[0])/step[0])
        k = np.flatnonzero(lung[i].any(axis=0))
        z = origin_mm[2]+step[2]*(k.min()+k.max())/2
        selected = (tri[:,:,0].min(1)<=x+.1)&(tri[:,:,0].max(1)>=x-.1)
        strip = tri[selected][:,:,[1,0,2]].reshape(-1,3)*[-1,1,1]
        plane = trimesh.Trimesh(strip,np.arange(len(strip)).reshape(-1,3),process=True)
        curve = skin_arc(plane,x,z,offsets)[:,[1,0,2]]*[1,-1,1]
        require(np.all(np.diff(curve[:,2])>0) and np.all(curve[:,1]>0), "Дуга спины")
        lines[side] = dict(origin=[x,z], arc_mm=offsets, trace=curve)
        for size in sizes:
            pts[side+str(size)] = curve[np.searchsorted(offsets,size*OFF)]
    geometry = {}
    for code, points in pts.items():
        axis,sign = (0,-1) if code.startswith("B") else (1,-1 if code.startswith("T") else 1)
        edges = []
        for point in points:
            ind = np.rint((point-origin_mm)/step).astype(int).tolist()
            ind[axis] = slice(None)
            line = body[tuple(ind)]
            ids = np.flatnonzero(line)
            end = ids[0] if sign<0 else ids[-1]
            require(0 < end < len(line)-1, "Контур касается обрезки")
            edges.append(point[axis]-origin_mm[axis]-step[axis]*(end+sign*.5))
        geometry[code] = dict(ray_offset_mm=edges)
        if code[0] in "BRL":
            n = int(code.lstrip("BRLV"))
            geometry[code]["arc_mm"] = n*OFF
            require(np.all(np.diff(points[:,1 if code.startswith("BV") else 2])>0), "Порядок полюсов")
        if code[0] in "RL":
            require(np.all((points[:,0]-x0)*(1 if code[0]=="L" else -1)>0),"Сторона спины")
    return pts, geometry, lines, origin_mm-step/2, origin_mm+step*(np.array(body.shape)-.5)


def definitions(paths, report):
    plan, config, saved = reference(paths)
    raw = {k:q["raw_lps_mm"] for k,q in saved.items()}
    leads = arm_points(plan,config,raw)
    pts, measures, lines, lo, hi = thorax(paths,plan,report)
    for code, q in pts.items():
        leads[code] = {}
        for pole,key,point in zip(ROLES,"AMNB",q):
            pid = ("side"+code[1:] if code in PRIOR else code)+"_"+key
            if pid in raw:
                close(point,raw[pid],1e-5)
            else:
                raw[pid] = point
            leads[code][pole] = [pid]
    require(set(leads)==set(TITLES) and len(leads)==26, "Покрытие")
    return raw, leads, saved, plan, measures, lines, lo, hi


def physical(paths, raw, saved, plan, lo, hi):
    data = loadmat(paths["mesh"],variable_names=["nodes_mm","boundary"])
    x, b = data["nodes_mm"], data["boundary"]-1
    model = pv.PolyData(x,np.column_stack([np.full(len(b),3),b]))
    ct_skin = pv.read(paths["stl_body"])
    points = np.asarray(list(raw.values()))
    _, skin = ct_skin.find_closest_cell(points,return_closest_point=True)
    _, mesh = model.find_closest_cell(points,return_closest_point=True)
    margin, cut = cut_contacts(points,skin,mesh,lo,hi)
    bary = x[b].mean(axis=1)
    tree = cKDTree(bary)
    rmax = np.max(np.linalg.norm(x[b]-bary[:,None,:],axis=2))
    result = {}
    for j,(pid,q) in enumerate(raw.items()):
        is_arm = pid.startswith("arm")
        require((is_arm and (q[0]<lo[0] or q[0]>hi[0])) or
                (not is_arm and not cut[j] and margin[j]>5), "Плоскость обрезки "+pid)
        p = mesh[j]
        if pid in saved:
            item = saved[pid]
            pos = np.asarray(item["fem_projected_lps_mm"])
            # Сохраняем именно проекцию из паспорта. Ближайшая точка к исходному центру отдельно.
            faces = np.array(item["boundary_face_ids"])-1
            nodes = np.unique(b[faces])
            polys = x[b[faces]]
            area0, centre0 = item["actual_area_mm2"], item["centroid_lps_mm"]
            detail = dict(type="v4_faces", boundary_face_ids_1=item["boundary_face_ids"],
                          earlier=plan["input_centres"][pid]["raw_lps_mm"],
                          remesh=item["source_projected_lps_mm"])
        else:
            pos = p
            def patch(radius):
                return disk(x,b,tree,rmax,pos,radius=radius)
            radius = brentq(lambda r:patch(r)[1].sum()-AREA,1.8,3.2,xtol=1e-7)
            nodes, mass, centre0, polys = patch(radius)
            area0 = float(mass.sum())
            detail = dict(type="disk_clip_128",radius_mm=radius)
        area,centre = area_centre(polys)
        close(area0,area,1e-8)
        close(centre0,centre,1e-8)
        v = np.vstack(polys)
        extent = float(np.linalg.norm(v-pos,axis=1).max())
        offset = float(np.linalg.norm(centre-pos))
        require(abs(area/AREA-1)<.10 and offset<.75 and extent<3.7, "Размер площадки "+pid)
        detail.update(raw=q, skin=skin[j], closest=p, model=pos, centre=centre,
                      nodes_1=nodes+1, polygons=polys, diameter_nominal_mm=5,
                      area_mm2=area, diameter_equiv_mm=np.sqrt(4*area/np.pi),
                      span_mm=pdist(v).max(), extent_mm=extent, offset_mm=offset,
                      transfer_mm=np.linalg.norm(centre-q), ds_mm=np.linalg.norm(skin[j]-q),
                      dm_mm=np.linalg.norm(p-q), margin_mm=margin[j],
                      synthetic_arm=is_arm, cut=bool(cut[j]))
        result[pid] = detail
    pos = np.array([a["model"] for a in result.values()])
    _, on_surface = model.find_closest_cell(pos,return_closest_point=True)
    close(pos,on_surface,1.e-5)
    return result


def support(ids,pads):
    used = set()
    for pid in ids:
        require(used.isdisjoint(pads[pid]["nodes_1"]), "Общие узлы "+pid)
        used.update(pads[pid]["nodes_1"])
    return used


def assembly(groups, pads):
    out = {}
    for code, info in groups.items():
        if info["status"] not in {"prior","proposal"}:
            continue
        out[code] = []
        for pole, ids in info["groups"].items():
            for pid in ids:
                pad = pads[pid]
                item = dict(pole=pole, xyz=pad["model"], area=pad["area_mm2"],
                            centre=pad["centre"], qc="pass")
                if pad["type"]=="v4_faces":
                    item["faces"] = pad["boundary_face_ids_1"]
                else:
                    item["radius"] = pad["radius_mm"]
                out[code].append(item)
    return {"U3":out}


def export():
    paths,r = checked()
    raw,leads,saved,plan,measures,lines,lo,hi = definitions(paths,r)
    pads = physical(paths,raw,saved,plan,lo,hi)
    states, contacts, dims, grouped = [],[],[],{}
    for row in rows(PROJECT/"coverage.csv"):
        if row["person"]!="U3":
            continue
        lead = row["lead"]
        groups = leads[lead]
        status,reason,origin_text = origin(lead)
        ids = sum(groups.values(),[])
        support(ids,pads)
        shapes = [pads[k] for k in ids]
        measures.setdefault(lead,{})
        m = measures[lead]
        for label in ["raw","model","centre"]:
            loc = np.array([p[label] for p in shapes])
            m[label+"_pair_distances_mm"] = np.linalg.norm(loc[:,None,:]-loc[None,:,:],axis=2)
        if "ray_offset_mm" in m:
            require(max(map(abs,m["ray_offset_mm"]))<2., "Другая ветвь контура")
        grouped[lead] = dict(groups=groups, status="review" if lead=="AE5" else status,
                             title=TITLES[lead], measures=m)
        states.append(dict(person="U3",lead=lead,status=status,reason=reason,origin=origin_text))
        if lead=="AE5":
            continue
        dims.append(dict(person="U3",lead=lead, pads=len(ids),
                         per_pole="/".join(str(len(groups[p])) for p in ROLES),
                         nominal_mm=5, min_area_mm2=round(min(p["area_mm2"] for p in shapes),6),
                         max_area_mm2=round(max(p["area_mm2"] for p in shapes),6),
                         max_offset_mm=round(max(p["offset_mm"] for p in shapes),6),
                         max_transfer_mm=round(max(p["transfer_mm"] for p in shapes),6),
                         signed_wire_verified=0))
        for pole, group in groups.items():
            for pid in group:
                p = pads[pid]
                x,y,z = p["model"]
                ref = f"{pid}|{p['type']}|d_nom_mm=5|area_mm2={p['area_mm2']:.8f}"
                contacts.append(dict(person="U3",lead=lead,pole=pole,x_mm=x,y_mm=y,z_mm=z,
                                     source=ref,status=status))
    require(len(states)==26 and len(contacts)==110,"Покрытие или число контактов")
    close(raw["armAE_N"],raw["arm0_I_top"])
    shared = set(pads["armAE_N"]["nodes_1"]) & set(pads["arm0_I_top"]["nodes_1"])
    require(len(shared)==53,"Конфликт АЕПС")
    save("sketch.json",dict(person="U3", lead="AE5", status="missing", qc="review",
                            reason="V- совпадает с I+ ТТРКГ", shared_nodes=len(shared),
                            groups=grouped["AE5"], pads={k:p for k,p in pads.items() if k.startswith("armAE")}))
    trials = []
    for trial in r["trials"]:
        a,b = trial["BEI1"],trial["BEI2"]
        active = sum((sum(leads[k].values(),[]) for k in (a,b) if k),[])
        passive = [k for k in saved if k.endswith("_bottom")] if b=="A" else []
        support(active+passive,pads)
        trials.append(dict(record=trial["record"],BEI1=a,BEI2=b,roles="inferred",active=active,
                           passive_v4_assumption=passive,switching=trial["record"]=="004",
                           simultaneous_pair=bool(a and b and trial["record"]!="004"),
                           inactive_uncertain=trial["record"] in {"002","003","004","007"}))
    csv_out(OUT/"contacts.csv",contacts)
    save("patches.json", assembly(grouped,pads))
    save("pads.json",dict(person="U3",level=0,mesh_sha=r["mesh_sha"],frame="LPS",units="mm",
                          shown=False,approved=False,verified=False,diameter_nominal_mm=5,
                          contacts_sha256=sha(OUT/"contacts.csv"),groups=grouped,pads=pads,
                          trials=trials,back=lines,joins=plan["joins"],code_trace_sha=sha(
                              HERE.parent/"contacts12/sources12.py")))
    csv_out(HERE/"status.csv",states)
    csv_out(HERE/"checks.csv",dims)
    for code in ("A","A22","A14","B60","B100","B140"):
        item = grouped[code]
        print(code,item["groups"])
    print("Строки статуса, переданные метки, идентификаторы с эскизом",len(states),len(contacts),len(pads))


if __name__=="__main__":
    export()
