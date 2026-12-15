"""Private, offline reader for CT projections, individual slices and the saved 3-D boundary."""
import argparse
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from plotly.offline import get_plotlyjs
import pyvista as pv
from vtkmodules.vtkFiltersCore import vtkQuadricClustering

from landmarks import CFG, HERE, LABELS, PRIVATE, ROOT, check_reference, load, nib, read, require, sha

INK, SUB, PAPER, CARD = "#edf5fa", "#a9c1cf", "#0c1722", "#132433"
AMBER, BLUE, PINK, LUNG = "#ffca62", "#52dcff", "#ff878b", "#66cbbf"
COLORS = [AMBER, BLUE, BLUE, AMBER]
ALIAS = {"nik": "Ник", "georg": "Георгий"}
SCALE = 2


def font(n, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if bold else "segoeui.ttf"), n)


def label(d, xy, s, n=24, color=INK, bold=False, anchor="lm"):
    d.text(xy, s, font=font(n, bold), fill=color, anchor=anchor)


def encode(img, kind="PNG"):
    b = io.BytesIO()
    img.save(b, format=kind, quality=94, compress_level=4)
    return "data:image/" + kind.lower() + ";base64," + base64.b64encode(b.getvalue()).decode()


def source_arrays(r):
    # Reorient to increasing LPS using the actual affine, never assume an axial storage order.
    aff = r["affine"]
    orient = nib.orientations.io_orientation(aff)
    out = aff @ nib.orientations.inv_ornt_aff(orient, r["ct"].shape)
    require(np.max(np.abs(out[:3,:3]-np.diag(out.diagonal()[:3]))) < 1e-6 and
            np.all(out.diagonal() > 0), "oblique CT needs a different renderer")
    translation = out[:3,3]
    spacing = out.diagonal()[:3]
    ct = nib.orientations.apply_orientation(np.asanyarray(r["ct"].dataobj), orient)
    subject = r["subject"]
    entry, = [v for v in read(CFG)["subjects"] if v["subject_alias"] == subject]
    passport = read(ROOT / entry["source_passport"])
    def mask(name):
        h = passport["products"][name]["mask_sha256"]
        path, = [Path(p) for p, s in passport["sources"].items() if s == h]
        require(sha(path) == h, "mask data")
        im = nib.load(path)
        np.testing.assert_allclose(im.affine, r["ct"].affine, rtol=0, atol=1e-5)
        require(im.shape == r["ct"].shape, "mask grid")
        return nib.orientations.apply_orientation(np.asanyarray(im.dataobj), orient) > 0
    return ct, mask, spacing, translation


def front(ct, mask, spacing):
    # True frontal projection of HU restricted to the body, with anatomical contours.
    body = mask("body")
    footprint = body.any(axis=1)
    depth = ndi.gaussian_filter(np.argmax(body, axis=1).astype(float), 1.7)
    gx, gz = np.gradient(depth)
    shade = (1 + .23*gx - .32*gz) / np.sqrt(1 + gx*gx + gz*gz)
    first = np.where(body, np.clip(ct, 50, 900), 0).max(axis=1).astype(float)
    white = 21 + 44*shade + 123*(np.maximum(0, first-65) / 835)**.68
    rgb = white[:,:,None] * np.array([.92,1.,1.05])
    rgb[~footprint] = [8, 17, 26]
    for part,color,alpha in [("lung",[41,179,164],.28),("heart",[245,98,105],.55)]:
        area = mask(part).any(axis=1)
        rgb[area] = (1-alpha)*rgb[area] + alpha*np.array(color)
        edge = area & ~ndi.binary_erosion(area)
        rgb[edge] = np.array(color)*.99 + 26
    img = Image.fromarray(np.uint8(np.clip(rgb.transpose(1,0,2)[::-1],0,255)))
    return img.resize((round(ct.shape[0]*spacing[0]*SCALE),round(ct.shape[2]*spacing[2]*SCALE)),
                      Image.Resampling.BICUBIC)


def annotate(img, points, extent, tags, tones):
    # Leading lines point to original JSON coordinates. Do not shift markers onto the mesh.
    draw = ImageDraw.Draw(img)
    width, height = img.size
    xlo,xhi,zlo,zhi = extent
    xy = [(round(width*(x-xlo)/(xhi-xlo)),round(height*(zhi-z)/(zhi-zlo))) for x,y,z in points]
    taken = []
    for (x,y), tag, color in zip(xy,tags,tones):
        dx = 1 if x >= width*.5 else -1
        opts = [(dx*a,b) for a,b in [(54,0),(58,-25),(58,25),(54,-42),(54,42),(-54,0),(-54,-25),(-54,25)]]
        for ax,ay in opts:
            u,v = int(np.clip(x+ax,33,width-33)),int(np.clip(y+ay,25,height-25))
            if all(abs(u-a)>61 or abs(v-b)>39 for a,b in taken) and all(
                    abs(u-a)>41 or abs(v-b)>32 for a,b in xy):
                break
        taken.append((u,v))
        draw.line((x,y,u,v),fill=color,width=3)
        draw.rounded_rectangle((u-27,v-18,u+27,v+18),9,fill="#0b1720",outline=color,width=2)
        label(draw,(u,v-1),tag,24,color,True,"mm")
    for (x,y),color in zip(xy,tones):
        draw.ellipse((x-11,y-11,x+11,y+11),fill=color,outline="#06101b",width=3)
        draw.ellipse((x-3,y-3,x+3,y+3),fill="#0b1720")
    return img


def axial(ct, spacing, origin, point, text, tone):
    x,y,z = (point-origin)/spacing
    k = int(np.clip(np.rint(z),0,ct.shape[2]-1))
    arr = (ct[:,:,k].T.astype(float)+1000)*255/1450
    im = Image.fromarray(np.uint8(np.clip(arr,0,255))).convert("RGB").resize((640,640))
    draw = ImageDraw.Draw(im)
    u,v = (x+.5)*640/ct.shape[0],(y+.5)*640/ct.shape[1]
    require(0 <= u <= 640 and 0 <= v <= 640, "point outside CT")
    draw.ellipse((u-11,v-11,u+11,v+11),outline="#000",width=5)
    draw.ellipse((u-10,v-10,u+10,v+10),outline=tone,width=3)
    draw.line((u,v-41,u,v-12),tone,3)
    draw.line((u-18,v,u-5,v),tone,2)
    draw.line((u+5,v,u+18,v),tone,2)
    draw.ellipse((u-2,v-2,u+2,v+2),fill=tone)
    label(draw,(15,23),"П",22,SUB,True)
    label(draw,(625,23),"Л",22,SUB,True,"rm")
    label(draw,(320,21),text+"    •    z = "+f"{origin[2]+k*spacing[2]:.2f}".replace(".",",")+" мм",20,tone,True,"mm")
    return im


def board(r, tiles):
    w,h = 680,568
    img = Image.new("RGB",(3*w+100,2*h+246),PAPER)
    d = ImageDraw.Draw(img)
    who = r["subject"]
    label(d,(31,48),ALIAS[who]+"   /   ТЕПС на КТ",40,INK,True)
    sub = ("Координаты из 40.09   •   наличие электрической записи не подтверждено" if who=="nik"
           else "«Скорпион»   •   05.10.2026   •   ручная реконструкция контактов 012–017")
    label(d,(34,102),sub,25,SUB)
    for (x,col,t) in [(1183,AMBER,"I   ток"),(1367,BLUE,"V   напряжение"),(1684,PINK,"сердце"),(1900,LUNG,"лёгкие")]:
        d.ellipse((x-9,43,x+9,61),fill=col)
        label(d,(x+20,50),t,25,INK,True)
    label(d,(1180,102),"Вид спереди. Правая сторона человека слева на экране.",25,SUB)
    for i, orig in enumerate(tiles):
        x,y = 25+(i%3)*(w+25),148+(i//3)*(h+18)
        d.rounded_rectangle((x,y,x+w,y+h),17,fill=CARD)
        label(d,(x+18,y+28),f"ТЕПС-{i+2}",27,INK,True)
        note = ("проверить край КТ" if i==1 and who=="nik" else
                (f"BEI2   ·   {i+12:03d}" if who=="georg" else "схема на модели"))
        label(d,(x+w-18,y+28),note,21,AMBER if i==1 and who=="nik" else SUB,False,"rm")
        t = orig.copy()
        t.thumbnail((w-10,h-64),Image.Resampling.LANCZOS)
        img.paste(t,(x+(w-t.width)//2,y+54+(h-62-t.height)//2))
    label(d,(30,img.height-39),"Исходные центры без смещения. Контуры органов даны в проекции. Размер меток условный.",24,SUB)
    return img


def surf(poly, faces):
    # Decimation is for display only, after the exact closest-surface queries.
    span = np.ptp(poly.points,axis=0)
    h = np.sqrt(2.5 * poly.area / faces)
    reduction = vtkQuadricClustering()
    reduction.SetInputData(poly)
    reduction.SetAutoAdjustNumberOfDivisions(False)
    reduction.SetNumberOfDivisions(*np.maximum(8,np.ceil(span/h)).astype(int))
    reduction.Update()
    dec = pv.wrap(reduction.GetOutput()).triangulate()
    require(dec.n_cells > 1000 and np.isfinite(dec.points).all(), "invalid display surface")
    print("Display triangles",dec.n_cells,flush=True)
    return dict(p=np.round(dec.points,2).tolist(),f=dec.faces.reshape(-1,4)[:,1:].tolist())


def build_one(subject, archive):
    r = load(subject, archive)
    print(subject, "CT verified",flush=True)
    ct, mask, spacing, origin = source_arrays(r)
    lo = origin - .5*spacing
    hi = origin + (np.array(ct.shape)-.5)*spacing
    plane = front(ct,mask,spacing)
    tiles, details = [],[]
    for idx in range(6):
        sl = slice(idx*4,idx*4+4)
        one = annotate(plane.copy(),r["raw"][sl],(lo[0],hi[0],lo[2],hi[2]),LABELS,COLORS)
        tiles.append(one)
        sections = [encode(axial(ct,spacing,origin,xyz,name,color), "JPEG")
                    for xyz,name,color in zip(r["raw"][sl],LABELS,COLORS)]
        item = {key:np.round(r[key][sl],4).tolist() for key in ["raw","skin","model","margin","dm","ds"]}
        item.update(front=encode(one),slices=sections)
        details.append(item)
    board(r,tiles).save(PRIVATE / (subject+".png"))
    (PRIVATE/(subject+".local.json")).write_text(json.dumps(r["audit"],ensure_ascii=False,indent=1),
                                                encoding="utf-8")
    np.testing.assert_allclose(r["audit"]["arm_to_reference_mm"],0,atol=.01,rtol=0)
    print(subject, "rendering surfaces",flush=True)
    components = {"outer":surf(r["boundary"],38000)}
    for name,num in [("body",32000),("heart",9000),("lung",22000),("bone",36000)]:
        components[name]=surf(r["native"][name],num)
    item = dict(name=ALIAS[subject],arms=np.round(r["arm"],3).tolist(),components=components,leads=details)
    (PRIVATE/(subject+".view.json")).write_text(json.dumps(item,ensure_ascii=False,separators=(",",":")),
                                                encoding="utf-8")
    return r["summary"]


def page():
    data = []
    for s in ("nik", "georg"):
        a = read(PRIVATE/(s+".local.json"))
        raw, arms = a["source_lps_mm"], a["arm_lps_mm"]
        require(check_reference(s, raw, arms, a["roles"]) == a["placement_sha256"], "reference")
        content = (PRIVATE/(s+".view.json")).read_text(encoding="utf-8")
        view = json.loads(content)
        require(view["name"] == ALIAS[s] and len(view["leads"]) == 6, "view identity")
        np.testing.assert_array_equal(np.vstack([v["raw"] for v in view["leads"]]), np.round(raw, 4))
        np.testing.assert_array_equal(view["arms"], np.round(arms, 3))
        data.append(content)
    template = (HERE / "viewer.html").read_text(encoding="utf-8")
    html = template.replace("/*DATA*/","["+",".join(data)+"]").replace("/*PLOTLY*/",get_plotlyjs())
    (PRIVATE/"TEPC.html").write_text(html,encoding="utf-8")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nik-archive",type=Path)
    cli.add_argument("--page-only",action="store_true")
    cli.add_argument("--create-summary",action="store_true")
    args=cli.parse_args()
    PRIVATE.mkdir(exist_ok=True,parents=True)
    if not args.page_only:
        require(args.nik_archive is not None, "pass --nik-archive")
        table = []
        for alias in ("nik","georg"):
            table += build_one(alias,args.nik_archive)
        buf=io.StringIO(newline="")
        writer=csv.DictWriter(buf,list(table[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        dest=HERE/"distances.csv"
        if args.create_summary and not dest.exists():
            with dest.open("x",encoding="utf-8",newline="") as out:
                out.write(buf.getvalue())
        require(dest.read_text(encoding="utf-8")==buf.getvalue(),"table changed")
    if (HERE/"viewer.html").exists():
        page()
