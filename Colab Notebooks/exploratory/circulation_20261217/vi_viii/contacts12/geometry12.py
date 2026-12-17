"""Сверка групп, расстояний и границ контакта на сохранённой поверхности L0."""
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from shapely.geometry import Polygon

from sources12 import POLES, close, require, traced
from contacts import area_centre, cut_contacts
from pads import AREA, DIMS
from surface_check import upper

ANGLES = {"верх":90, "низ":270, "спереди":180, "сзади":0}
R = np.array([-.5, -.25, .25, .5])
N = dict(A=4, A22=8, A14=10, A_rev=4)


def groups(code, poles, raw):
    counts = dict(A22=(2,2,2,2), A14=(1,4,4,1)).get(code, (1,1,1,1))
    require(tuple(poles) == tuple(np.repeat(POLES, counts)), "Число или порядок площадок " + code)
    require(np.shape(raw) == (sum(counts),3) and np.isfinite(raw).all(), "Число координат")
    require(min(np.linalg.norm(a-b) for a,b in combinations(raw,2)) > 5, "Наложение центров")


def active(r, token):
    """Только подключённые группы. Запись всех находящихся рядом контактов отдельно."""
    row, = [a for a in r["catalog"]["scenarios"] if a["id"] == token]
    qc, = [a for a in r["saved"]["scenarios"] if a["id"] == token]
    require(qc["passed"] and qc["node_disjoint"] and qc["faces_induced_and_bound"]
            and set(qc["present_contact_ids"]) == set(row["present_contact_ids"]), "Физический набор")
    keys = [*row["drive_groups"], *row["measure_groups"]]
    require(len(set(keys)) == 4, "Группы полюсов")
    pads = {q["id"]: q for q in qc["contacts"]}
    for key, index in zip(keys, qc["drive_ports"] + qc["measure_ports"], strict=True):
        port = qc["ports"][index-1]
        require(port["id"] == key and port["contact_ids"] == row["groups"][key], "Порядок портов")
    chosen = [(pole, pads[pid]) for pole,k in zip(POLES, [0,2,3,1])
              for pid in row["groups"][keys[k]]]
    ids = {a["id"] for _,a in chosen}
    require(len(ids) == len(chosen) and ids <= set(row["present_contact_ids"]), "Двойное подключение")
    r.setdefault("contexts", {})[token] = dict(active=sorted(ids), other=sorted(set(pads)-ids))
    return chosen


def seed(role, name, xy, kind, **kwargs):
    return dict(pole=role, source=name, raw=np.array(xy, float), kind=kind, **kwargs)


def from_catalog(r, token):
    by_id = {q["id"]:q for q in r["catalog"]["physical_contacts"]}
    items = []
    for pole, q in active(r, token):
        pid = q["id"]
        close(q["raw_lps_mm"], by_id[pid]["raw_lps_mm"])
        close(q["raw_lps_mm"], r["plan"]["reconstructed_centres"][pid]["raw_lps_mm"])
        inputs = r["plan"]["input_centres"][pid]["raw_lps_mm"]
        items.append(seed(pole, "L0/"+pid, q["raw_lps_mm"], "saved_faces", ref=q, initial=inputs))
    return items


def arm_check(r, code, items):
    for pole in POLES:
        side = 0 if pole[1] == "+" else 1
        arm = r["cfg"]["synthetic_cylinders"][side]
        yz = np.array(r["plan"]["joins"][side]["centre_yz_mm"])
        distal = (pole[0] == "I") != (code == "A_rev")
        step = 120 if distal else 20
        xx = arm["cut_x_mm"] + (2*side-1)*step
        expected = [90] if code != "A22" else [90,270]
        if code == "A14" and pole[0] == "V":
            expected = [0,90,180,270]
        found = []
        for q in items:
            if q["pole"] != pole:
                continue
            p = q["raw"]
            close(p[0], xx)
            require(p[0] < r["lo"][0] if not side else p[0] > r["hi"][0], "Сторона руки")
            v = p[1:]-yz
            angle = round(np.rad2deg(np.arctan2(v[1],v[0]))) % 360
            angle_rad = np.deg2rad(angle)
            close(v, arm["radius_mm"]*np.array([np.cos(angle_rad), np.sin(angle_rad)]))
            q.update(angle=angle, distance=step, side="L" if side else "R",
                     position=next(k for k,a in ANGLES.items() if a == angle))
            found.append(angle)
        require(sorted(found) == expected, "Ошибка расположения на окружности")


def arm_variants(r):
    a = from_catalog(r, "L60_TT1x1_ttrkg")
    close([s["raw"] for s in a], [t["raw"] for t in r["old"]["leads"]["A"]])
    both = from_catalog(r, "L140_TT2x2_ttrkg")
    rev = [dict(t, pole=p) for p,t in zip(POLES, [a[1],a[0],a[3],a[2]])]
    if r["who"] == "U2":
        wide = from_catalog(r, "L140_TT1x4_ttrkg")
    else:
        wide = []
        for pole in POLES:
            if pole[0] == "I":
                wide.extend(dict(q) for q in a if q["pole"] == pole)
                continue
            pair = [dict(q) for q in both if q["pole"] == pole]
            top, bottom = [q["raw"] for q in pair]
            mid = (top+bottom)/2
            radius = np.linalg.norm(top-bottom)/2
            wide.extend(pair)
            for direction,tag in [(-1,"front"),(1,"back")]:
                wide.append(seed(pole, "cylinder/"+pole+"/"+tag,
                                 mid+[0,direction*radius,0], "clipped_disk"))
    result = dict(A=a, A22=both, A14=wide, A_rev=rev)
    for code, items in result.items():
        arm_check(r, code, items)
    return result


def lateral_check(raw, axis, width, mid):
    require(np.all(raw[:,0] < mid[0]) and np.all(np.diff(raw[:,axis])>0), "Правая сторона или ось")
    close(np.ptp(raw[:,3-axis]), 0, 1.e-5)
    chords = np.linalg.norm(np.diff(raw, axis=0), axis=1)
    require(np.all(chords <= width*np.diff(R)+1.e-4), "Хорда больше заданной дуги")


def assemble(r):
    leads = arm_variants(r)
    pts, originals = traced(r)
    mid = (r["lo"]+r["hi"])/2
    for code, raw in pts.items():
        axis = 1 if code.startswith("BV") else 2
        n = int(code[2:] if axis == 1 else code[1:])
        lateral_check(raw, axis, n, mid)
        if code in originals:
            candidates = [from_catalog(r, q["id"]) for q in r["catalog"]["scenarios"]
                          if q["id"].startswith("L"+str(n)+"_") and q["id"].endswith("_lateral")]
            for group in candidates:
                close([q["raw"] for q in group], raw, 1e-5)
                require([q["ref"]["id"] for q in group] == [f"side{n}_{a}" for a in "AMNB"],
                        "Полюса боковой сборки")
                require([q["ref"]["boundary_face_ids"] for q in group] ==
                        [q["ref"]["boundary_face_ids"] for q in candidates[0]], "Смена граней")
            leads[code] = candidates[0]
        else:
            leads[code] = [seed(p, "arc/"+code+"/"+p, a, "clipped_disk") for p,a in zip(POLES,raw)]
        for q,d in zip(leads[code],n*R):
            q["arc"] = d
    for code, old in r["old"]["leads"].items():
        if code == "A":
            continue
        leads[code] = [seed(p, "placements/"+code+"/"+p, v["raw"],
                       "prior_disk" if "area" in v else "excluded", old=v) for p,v in zip(POLES,old)]
        if code[0] in "LR":
            raw = np.array([q["raw"] for q in leads[code]])
            require(np.all((raw[:,0]-mid[0])*(1 if code[0]=="L" else -1)>0) and
                    np.all(raw[:,1]>mid[1]) and np.all(np.diff(raw[:,2])>0), "Сторона спины")
            for q,d in zip(leads[code],int(code[1:])*R):
                q["arc"] = d
    if r["who"] == "U1":
        # Отдельная геометрическая проба. Оригиналы T3 остаются неизменными.
        candidate = np.array([q["raw"] for q in leads["T3"]])
        trial = candidate[[0,3]].copy()
        trial[:,2] = r["hi"][2]-10
        body = r["native"]
        tri = body.points[body.faces.reshape(-1,4)[:,1:]]
        tri = tri[tri[:,:,2].max(1)>trial[0,2]-1]
        flip = [1,-1,1]
        trial[:,1] -= list(upper(tri*flip, trial*flip, 1))
        candidate[[0,3]] = trial
        leads["T3_alt"] = [seed(p,"anterior/"+p,a,"clipped_disk",initial=q["raw"])
                           for p,a,q in zip(POLES,candidate,leads["T3"])]
    # Эскизы на каждой руке вне реестра. Длины совпадают с проверочной схемой У3.
    for j,side in enumerate(("R","L")):
        cyl = r["cfg"]["synthetic_cylinders"][j]
        require(cyl["outward_length_mm"]>=160 and cyl["direction"]==2*j-1, "Продолжение руки")
        y,z = r["plan"]["joins"][j]["centre_yz_mm"]
        leads["AE5_"+side] = [seed(p,"sketch/"+side+"/"+p,
            [cyl["cut_x_mm"]+(2*j-1)*d,y,z+cyl["radius_mm"]],"clipped_disk",
            angle=90, distance=d, side=side, position="верх", flag="sketch_only")
            for p,d in zip(POLES,90+120*R)]
    for code, items in leads.items():
        groups(code, [q["pole"] for q in items], [q["raw"] for q in items])
    return leads


def clipped(r, point, fixed=None):
    """Геометрическая часть правила ЭС1.5 без сборки матриц."""
    ids = np.asarray(r["tree"].query_ball_point(point,r["radius"]+3.3))
    tri = r["x"][r["b"][ids]]
    normals = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    heights = np.einsum("ij,ij->i", tri[:,0]-point,normals)
    angle = np.arange(DIMS)*(2*np.pi/DIMS)
    circle = np.c_[np.cos(angle),np.sin(angle)]
    parts = []
    for i in np.flatnonzero(abs(heights)<3.3):
        h,n = heights[i],normals[i]
        origin = point+h*n
        u = np.cross(n,np.eye(3)[np.argmin(abs(n))])
        u /= np.linalg.norm(u)
        frame = np.array([u,np.cross(n,u)])
        piece = Polygon((tri[i]-origin)@frame.T)
        if piece.distance(Polygon(circle*3.3)) < 1e-7:
            parts.append((ids[i], h, origin, frame, piece))

    def crop(rad):
        area, polys, faces = 0., [], []
        for fid, h, origin, frame, piece in parts:
            if abs(h) >= rad:
                continue
            polygon = piece.intersection(Polygon(circle*np.sqrt(rad*rad-h*h)))
            if polygon.area < 1.e-11:
                continue
            area += polygon.area
            polys.append(np.array(polygon.exterior.coords)[:-1]@frame+origin)
            faces.append(fid)
        return area, polys, np.array(faces)
    radius = fixed if fixed is not None else brentq(lambda z:crop(z)[0]-AREA,1.8,3.2,xtol=1.e-7)
    area, polys, faces = crop(radius)
    return polys, faces, area, radius


def connected(faces):
    remaining = [set(tri) for tri in faces]
    if not remaining:
        return False
    pending = [remaining.pop()]
    while pending:
        f = pending.pop()
        added = [tri for tri in remaining if len(tri & f)>=2]
        pending.extend(added)
        remaining = [tri for tri in remaining if len(tri & f)<2]
    return not remaining


def patch(r, item):
    p = item["model"]
    old = item.get("old", {})
    if item["kind"] == "excluded":
        item.update(qc="cut" if item["cut"] else "scheme_excluded", nodes=set())
        return
    if item["kind"] == "saved_faces":
        ref = item["ref"]
        faces = np.array(ref["boundary_face_ids"])-1
        require(faces.min() >= 0 and faces.max() < len(r["b"]), "Номер грани")
        polys = r["x"][r["b"][faces]]
        close(ref["nominal_area_mm2"], AREA)
        close(ref["fem_projected_lps_mm"], p, 1e-5)
        require(ref["passed"] and set((r["b"][faces]+1).ravel()) == set(ref["node_ids"]),
                "Вершины сохранённой площадки")
        reference = ref["actual_area_mm2"]
        close(area_centre(polys)[1], ref["centroid_lps_mm"])
    else:
        polys, faces, reference, radius = clipped(r, p, old.get("radius_mm"))
        item["radius"] = radius
        if old:
            close(reference, old["area"])
            close(area_centre(polys)[1], old["centre"])
            require(len(polys) == len(old["polygons"]), "Состав граней")
            close(np.vstack(polys), np.vstack(old["polygons"]))
    area, centre = area_centre(polys)
    close(area, reference)
    vertices = np.vstack(polys)
    extent = np.max(np.linalg.norm(vertices-p,axis=1))
    offset = np.linalg.norm(p-centre)
    valid = (abs(area/AREA-1)<.1 and offset<.75 and extent<=3.7 and connected(r["b"][faces]))
    if item.get("side") is None:
        valid &= np.all(np.minimum(vertices-r["lo"], r["hi"]-vertices)>.05)
    item.update(qc="pass" if valid else "review", span=pdist(vertices).max(),
                nodes=set(r["b"][faces].ravel()), faces=faces+1,
                polygons=polys, extent=extent, area=area, centre=centre, offset=offset,
                transfer=np.linalg.norm(centre-item["raw"]))


def verify(r, leads):
    tri = r["x"][r["b"]]
    bary = tri.mean(1)
    r.update(tree=cKDTree(bary), radius=float(np.max(np.linalg.norm(tri-bary[:,None,:],axis=2))))
    seq = [q for items in leads.values() for q in items]
    raw = np.array([q["raw"] for q in seq])
    _, skin = r["native"].find_closest_cell(raw,return_closest_point=True)
    _, model = r["boundary"].find_closest_cell(raw,return_closest_point=True)
    margin, cut = cut_contacts(raw, skin, model, r["lo"], r["hi"])
    for k,item in enumerate(seq):
        item.update(skin=skin[k],model=model[k],ds=np.linalg.norm(raw[k]-skin[k]),
                    dm=np.linalg.norm(raw[k]-model[k]),margin=margin[k],cut=bool(cut[k]))
        if "old" in item:
            old = item["old"]
            close(item["skin"],old["skin"])
            close(item["model"],old["model"])
            require(item["cut"] == old["cut"], "Изменился обрез")
        patch(r,item)
    for code,items in leads.items():
        cuts = [q["pole"] for q in items if q["cut"]]
        blocked = r["who"]=="U1" and code=="T3"
        require(cuts == (["I+","I-"] if blocked else []), "Неожиданный обрез " + code)
        if not blocked:
            for a,b in combinations(items,2):
                require(a["nodes"].isdisjoint(b["nodes"]), "Общие узлы " + code)
            if code=="A":
                for q,v in zip(items,r["old"]["leads"]["A"]):
                    close(q["area"],v["area"])
                    close(q["centre"],v["centre"])
    # Внешняя точка луча справа и ближайшая точка в 3D могут различаться.
    side = [(code,q) for code,items in leads.items() if code.startswith("B") for q in items]
    flip = np.array([-1.,1.,1.])
    native = r["native"]
    facets = native.points[native.faces.reshape(-1,4)[:,1:]].astype(float)
    inputs = np.array([q["raw"] for _,q in side])
    projected = np.array([q["model"] for _,q in side])
    ct_gap = list(upper(facets*flip, inputs*flip, 0))
    model_gap = list(upper(tri*flip, inputs*flip, 0))
    nearest_gap = list(upper(tri*flip, projected*flip, 0))
    for (code,q),a,b,c in zip(side,ct_gap,model_gap,nearest_gap):
        q.update(ct_ray=a,model_ray=b,projected_ray=c)
        close(q["ds"],0.,1e-5)
        close(c,0.,1e-5)
        if abs(a)>1e-5:
            require((r["who"],code,q["pole"])==("U1","BV60","V-"),"Новый перегиб бокового контура")
            close([a,b],[.263198,-.605857],.00001)
            q["flag"]="lateral_fold"
    for s,k in (("R",0),("L",3)):
        overlapping = leads["AE5_"+s][2]
        close(overlapping["raw"],leads["A"][k]["raw"])
        require(overlapping["nodes"] & leads["A"][k]["nodes"], "Контроль конфликта АЕПС")
        overlapping["flag"] = "coincides_with_A"
    if r["who"]=="U2":
        close(leads["R100"][3]["raw"], leads["R200"][2]["raw"],1e-9)
        for q in (leads["R100"][3],leads["R200"][2]):
            gap, = upper(tri, [q["raw"]], 1)
            close(gap, .4696, .0001)
            q.update(flag="posterior_fold",posterior_gap=gap)
    return Counter(i["qc"] for i in seq)
