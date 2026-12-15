"""Independent directional test of the L0 projection onto the posterior and upper surfaces."""
import csv
import io
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union
from sheets import (AMBER, BLUE, HERE, INK, OUT, PAPER, PEOPLE, PINK, PRIVATE, STATUS,
                    SUB, freeze, label, read, require, save, sha, write_json)
from landmarks import CFG, ROOT, pv


def upper(faces, targets, axis):
    # Intersect a line parallel to one axis with all triangles spanning the other
    # two coordinates. Include edges. Parallel triangles do not give isolated hits.
    uv = faces[:, :, [k for k in range(3) if k != axis]]
    lo, hi = uv.min(axis=1)-1e-8, uv.max(axis=1)+1e-8
    for target in targets:
        p = np.delete(target,axis)
        idx = np.flatnonzero((lo[:,0]<=p[0]) & (p[0]<=hi[:,0]) & (lo[:,1]<=p[1]) & (p[1]<=hi[:,1]))
        tri = uv[idx]
        block = (tri[:,1:]-tri[:,:1]).transpose(0,2,1)
        ok = np.abs(np.linalg.det(block)) > 1e-11
        ab = np.linalg.solve(block[ok], (p-tri[ok,0])[:,:,None])[:,:,0]
        weights = np.c_[1-ab.sum(axis=1),ab]
        inside = weights.min(axis=1) >= -1e-7
        require(inside.any(),"no isolated surface intersection")
        hits = np.sum(faces[idx[ok],:,axis]*weights,axis=1)
        yield float(hits[inside].max()-target[axis])


def section(faces, origin):
    """Segments in the sagittal plane through the nearest point, in relative Y and Z."""
    origin = np.asarray(origin)
    chosen = faces[(np.abs(faces-origin).min(axis=1)<5).all(axis=1)]
    local = chosen-origin
    result = []
    for tri in local:
        if tri[:,0].min()>0 or tri[:,0].max()<0:
            continue
        edges = []
        for a,b in zip(tri,np.roll(tri,-1,axis=0)):
            if a[0]==0:
                edges.append(a[1:])
            if a[0]*b[0]<0:
                edges.append((a+(b-a)*a[0]/(a[0]-b[0]))[1:])
        if len(edges)==2:
            result.append(edges)
    return np.array(result)


def detail(panels):
    img = Image.new("RGB",(1830,1160),PAPER)
    d = ImageDraw.Draw(img)
    label(d,(40,47),"У2   /   Справа на спине   ·   общий участок двух вариантов",39,INK,True)
    label(d,(41,105),"100 мм, I−   или   200 мм, V−     /     Раздельные установки. На каждом сечении оси проходят через ближайшую точку.",25,SUB)
    for j,(title,segments,gap) in enumerate(panels):
        x,y = 35+900*j,198
        label(d,(x+7,y-42),title,28,INK,True)
        patch = Image.new("RGB",(862,731),"#0a1420")
        pen = ImageDraw.Draw(patch)
        def screen(v):
            return tuple(np.rint([362,356]+np.asarray(v)*[410,-410]).astype(int))
        for n in range(-4,6):
            a,b = screen([n/4,n/4])
            pen.line((a,0,a,731),"#213647",2)
            pen.line((0,b,862,b),"#213647",2)
        for a,b in segments:
            pen.line([screen(a),screen(b)],INK,4)
        u,v = screen([gap,0])
        pen.line((362,356,833,356),PINK,3)
        pen.polygon([(u+33,v),(u+52,v-9),(u+52,v+9)],PINK)
        for a,tone,tag in [(362,AMBER,"Б"),(u,BLUE,"П")]:
            pen.ellipse((a-10,346,a+10,366),fill=tone,outline=PAPER,width=2)
            label(pen,(a,312),tag,25,tone,True,"mm")
        dist = f"{gap:.4f} мм".replace(".",",")
        label(pen,((u+362)//2,404),dist,25,PINK,True,"mm")
        label(pen,(26,34),"Выше ↑",23,SUB,True)
        label(pen,(836,695),"К спине →",23,SUB,True,"rm")
        img.paste(patch,(x,y))
    label(d,(42,972),"Б   Ближайшая точка к исходному центру",25,AMBER,True)
    label(d,(940,972),"П   Первое пересечение при подходе со спины",25,BLUE,True)
    label(d,(41,1033),"Сагиттальные сечения через Б, шаг сетки 0,25 мм. Линия поверхности показана белым. Горизонтальные расстояния измерены вдоль Y.",24,INK)
    label(d,(41,1090),"Положение исходных центров сохранено. Выбор точки на коже требует проверки. Форма контура зависит от сегментации и сетки.",24,SUB)
    save(img,"U2_posterior_detail.png")


def check(who):
    meta = read(OUT/(who+"_contacts.json"))
    job = read(PRIVATE/"paired"/(who+"_L0")/"pads.json")["job"]
    require(job["subject"] == who and sha(Path(job["mesh"])) == meta["contacts_source"]["mesh.mat"],
            "surface identity")
    mesh = loadmat(job["mesh"],variable_names=["nodes_mm","boundary"])
    faces = mesh["nodes_mm"][mesh["boundary"]-1]
    result, panels = {}, []
    leads = [(code,q) for code,values in meta["leads"].items() if code[0] in "RL" for q in values]
    points = [q["skin"] for _,q in leads]
    name = Path(job["mesh"]).parents[1].name
    cfg, = [c for c in read(CFG)["subjects"] if c["subject_alias"] == name]
    native = ROOT/cfg["directory"]/"body.stl"
    require(sha(native)==meta["contacts_source"]["body"],"CT body")
    poly = pv.read(native)
    native_tri = poly.points[poly.faces.reshape(-1,4)[:,1:]].astype(float)
    ds = list(upper(native_tri,points,1))
    if who=="U2":
        i = next(i for i,(code,q) in enumerate(leads) if code=="R100" and q["role"]=="I−")
        for title, surface, target, gap in [
                ("Поверхность по КТ",native_tri,points[i],ds[i]),
                ("Сетка L0",faces,leads[i][1]["model"],None)]:
            segments = section(surface,target)
            a,b = segments[:,0],segments[:,1]
            ix = (a[:,1]*b[:,1] <= 1e-10) & (np.abs(a[:,1]-b[:,1])>1e-10)
            y = a[ix,0]+(b[ix,0]-a[ix,0])*a[ix,1]/(a[ix,1]-b[ix,1])
            direct = next(upper(surface,[target],1))
            np.testing.assert_allclose(y.max(),direct,rtol=0,atol=1.e-7)
            panels.append((title,segments,direct))
        detail(panels)
    del native_tri
    for family, axis in (("RL",1),("A",2)):
        points = [q["model"] for code,v in meta["leads"].items() if code[0] in family for q in v]
        errors = list(upper(faces, points, axis))
        result[family] = dict(count=len(errors), max_abs_mm=max(map(abs,errors)), delta_mm=errors)
        require(len(points) == (32 if axis == 1 else 4), "point count")
    require(result["A"]["max_abs_mm"]<1e-5, "arm upper surface")
    output = []
    for (code,q),ct,l0 in zip(leads,ds,result["RL"]["delta_mm"]):
        polygons = [Polygon(np.asarray(p)[:,[0,2]]) for p in q["polygons"]]
        multiple = sum(p.area for p in polygons)-unary_union(polygons).area
        output.append(dict(participant=who, lead=code, role=q["role"], gap_CT_mm=f"{abs(ct):.8f}",
                           gap_L0_mm=f"{abs(l0):.8f}", excess_projected_area_mm2=f"{max(0,multiple):.8f}",
                           first_CT=int(abs(ct)<1e-5),first_L0=int(abs(l0)<1e-5), status=STATUS))
    return dict(status=STATUS, participant=who, controls=result), output


def inspect():
    buf = io.StringIO(newline="")
    writer = None
    for who in PEOPLE:
        obj, entries = check(who)
        print(who, [(k,v["count"],v["max_abs_mm"]) for k,v in obj["controls"].items()])
        write_json(OUT/(who+"_surface.json"),obj)
        if writer is None:
            writer = csv.DictWriter(buf, list(entries[0]), lineterminator="\n")
            writer.writeheader()
        writer.writerows(entries)
    freeze(HERE/"surface.csv",buf.getvalue().encode())


if __name__ == "__main__":
    inspect()
