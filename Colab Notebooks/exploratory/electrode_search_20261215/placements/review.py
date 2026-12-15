"""ЭС2.2. Fixed U2 point on the right posterior trace, an independent local CT check."""
import csv
import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import loadmat
from scipy.ndimage import map_coordinates
from skimage.measure import find_contours

from sheets import (AMBER, BLUE, HERE, INK, LUNG, OUT, PAPER, PINK, PRIVATE, SAVED, STATUS,
                    SUB, freeze, label, read, read_plans, require, save, sha, view, write_json)
from landmarks import CFG, ROOT, nib, pv
from surface_check import upper

OLD = "7490b0ae66dffa1fbb016cf42d78b613f854ddff375331175f246ae3a513dd1c"


def original_release():
    old = OUT/"manifest.json"
    manifest = read(old)
    if sha(old) != OLD:
        # A fresh build lists the two additional Python files. Verify the exact
        # original descriptor after omitting only those new source entries.
        original = read(old)
        for name in ("review.py","test_review.py"):
            original["source"].pop("placements/"+name,None)
        raw = json.dumps(original,indent=1).replace("\n","\r\n").encode()
        require(hashlib.sha256(raw).hexdigest()==OLD,"wrong initial release")
    for name,digest in manifest["products"].items():
        require(sha(OUT/name)==digest,"initial material changed: "+name)
    return manifest


def inputs():
    original_release()
    ref = read(OUT/"U2_contacts.json")
    a,b = ref["leads"]["R100"][3],ref["leads"]["R200"][2]
    require(a["role"]=="I−" and b["role"]=="V−","polarity")
    for field in ("raw","model","skin"):
        np.testing.assert_allclose(a[field],b[field],rtol=0,atol=1e-10)
    source = read(OUT/"U2_shown.json")["source_lps_mm"]
    for row,code,k in [(a,"R100",3),(b,"R200",2)]:
        np.testing.assert_array_equal(source[code][k],row["raw"])
    name,_,_ = read_plans("U2")
    cfg, = [v for v in read(CFG)["subjects"] if v["subject_alias"]==name]
    record = ROOT/cfg["source_passport"]
    require(sha(record)==cfg["source_passport_sha256"]==ref["contacts_source"]["mask_passport"],"passport")
    passport = read(record)
    ct_path = Path(read(SAVED/name/"configuration.local.json")["inputs"]["ct"])
    require(sha(ct_path)==passport["ct_sha256"]==ref["contacts_source"]["ct"],"CT")
    ct = nib.load(ct_path)
    affine = np.diag([-1,-1,1,1])@ct.affine
    np.testing.assert_allclose(affine,ref["contacts_source"]["affine_lps"],rtol=0,atol=1.e-7)
    raw,mask,step,origin = view.source_arrays(dict(affine=affine,ct=ct,subject=name))
    body = mask("body")
    mask_file, = [Path(p) for p,h in passport["sources"].items()
                  if h==passport["products"]["body"]["mask_sha256"]]
    np.testing.assert_array_equal(np.unique(np.asanyarray(nib.load(mask_file).dataobj)),[0,1])
    hashes = dict(ct=passport["ct_sha256"],mask=passport["products"]["body"]["mask_sha256"],
                  stl=ref["contacts_source"]["body"],mesh=ref["contacts_source"]["mesh.mat"])
    stl = ROOT/cfg["directory"]/"body.stl"
    mesh = SAVED/name/"materials/mesh.mat"
    require(sha(stl)==hashes["stl"] and sha(mesh)==hashes["mesh"],"surfaces")
    xyz = np.array(a["raw"])
    native = pv.read(stl)
    m = loadmat(mesh,variable_names=["nodes_mm","boundary"])
    def crop(x,f):
        # Keep every triangle intersecting the XZ window, including all depths.
        use = np.ones(len(f),bool)
        for axis in (0,2):
            coords = x[f,axis]
            use &= (coords.min(axis=1)<=xyz[axis]+8) & (coords.max(axis=1)>=xyz[axis]-8)
        return x[f[use]].astype(float)
    surfaces = [crop(native.points,native.faces.reshape(-1,4)[:,1:]),
                crop(m["nodes_mm"],m["boundary"]-1)]
    return dict(ct=raw,body=body,step=step,origin=origin,surfaces=surfaces,
                points={k:np.array(a[k]) for k in ("raw","skin","model")}, hashes=hashes)


def level(profile):
    """Last falling crossing of 0.5 in increasing Y, first when approached from the back."""
    active = np.flatnonzero(profile>=.5)
    require(len(active)>0 and active[-1]+1 < len(profile),"no uncensored 0.5 crossing")
    j = active[-1]
    return float(j+(profile[j]-.5)/(profile[j]-profile[j+1]))


def measurement(d,p):
    step,origin,b = d["step"],d["origin"],d["body"]
    x,_,z = (p-origin)/step
    i,k = int(np.floor(x)),int(np.floor(z))
    require(i>=0 and i+1<b.shape[0] and k>=0 and k+1<b.shape[2],"outside local grid")
    fx,fz = x-i,z-k
    line = sum(wx*wz*b[i+ii,:,k+kk] for ii,wx in enumerate((1-fx,fx))
               for kk,wz in enumerate((1-fz,fz)))
    axis = np.arange(b.shape[1])
    other = map_coordinates(b, [axis*0+x,axis,axis*0+z],output=float,order=1,prefilter=False)
    np.testing.assert_allclose(line,other,rtol=0,atol=1e-12)
    hit = level(line)
    value = map_coordinates(b, [[x],[hit],[z]],output=float,order=1,prefilter=False)[0]
    np.testing.assert_allclose(value,.5,atol=1e-12,rtol=0)
    y = float(origin[1]+step[1]*hit)
    native, l0 = [next(upper(f,[p],1)) for f in d["surfaces"]]
    return dict(point=p.tolist(), mask_y_mm=y, native_y_mm=p[1]+native, L0_y_mm=p[1]+l0,
                mask_minus_point_mm=y-p[1], native_minus_point_mm=native,L0_minus_point_mm=l0,
                L0_minus_mask_mm=p[1]+l0-y)


def num(x,n=3):
    return f"{x:.{n}f}".replace(".",",")


def zoom(d,k,origin_ij,scale,shape,show_mask=True):
    w,h = shape
    x,y = origin_ij
    ix = np.floor(x+(np.arange(w)+.5-w/2)/scale+.5).astype(int)
    iy = np.floor(y+(np.arange(h)+.5-h/2)/scale+.5).astype(int)
    pixels = d["ct"][np.ix_(ix,iy,[k])][:,:,0].T
    pix = np.clip((pixels.astype(float)+1024)*255/1824,0,255)
    rgb = np.repeat(pix[:,:,None],3,axis=2)
    if show_mask:
        inside = d["body"][np.ix_(ix,iy,[k])][:,:,0].T
        rgb[inside] = rgb[inside]*.64 + np.array([43,191,169])*.36
    image = Image.fromarray(rgb.astype(np.uint8))
    def pos(q):
        return tuple(np.rint([w/2+scale*(q[0]-x),h/2+scale*(q[1]-y)]).astype(int))
    if show_mask:
        dr = ImageDraw.Draw(image)
        a,b = ix.min()-2,iy.min()-2
        crop = d["body"][a:ix.max()+3,b:iy.max()+3,k]
        for c in find_contours(crop.astype(float),.5):
            dr.line([pos(pt+[a,b]) for pt in c],fill="#8fffe7",width=3)
    return image,pos


def ruler(draw,s,amount,size,y):
    length = round(amount*s/size)
    draw.rounded_rectangle((13,y-48,60+max(length,79),y+17),6,fill=PAPER)
    draw.line((28,y,28+length,y),INK,3)
    for x in (28,28+length):
        draw.line((x,y-7,x,y+7),INK,3)
    label(draw,(26,y-27),num(amount,1 if amount<1 else 0)+" мм",20,INK,True)


def mark(dr,xy,col):
    u,v = xy
    dr.ellipse((u-12,v-12,u+12,v+12),outline="#0b1621",width=6)
    dr.ellipse((u-11,v-11,u+11,v+11),outline=col,width=3)
    dr.ellipse((u-3,v-3,u+3,v+3),fill=col)


def plate(d,lines):
    step,origin = d["step"],d["origin"]
    require(step[0]==step[1] and d["ct"].shape[:2]==(512,512),"unexpected CT scale")
    a = d["points"]["raw"]
    loc = (a-origin)/step
    k0 = int(round(loc[2]))
    img = Image.new("RGB",(2190,2100),PAPER)
    draw = ImageDraw.Draw(img)
    label(draw,(28,43),"У2   /   Проверка заднего контакта справа по исходной КТ",42,INK,True)
    label(draw,(31,100),"I− при 100 мм или V− при 200 мм   ·   Раздельные установки   ·   П и Л — стороны участника. Передняя поверхность вверху, спина внизу.",27,SUB)
    for t,k in enumerate(range(k0-1,k0+2)):
        x=26+716*t
        z=origin[2]+step[2]*k
        title = ["Ниже","Ближайший срез","Выше"][t]
        label(draw,(x,164), title+"   ·   z = "+num(z,2)+" мм",29,INK,True)
        s=700/512
        tile = Image.fromarray(np.uint8(np.clip((d["ct"][:,:,k].T.astype(float)+1024)*255/1824,0,255))).convert("RGB")
        tile = tile.resize((700,700),Image.Resampling.BILINEAR)
        b=ImageDraw.Draw(tile)
        for u,side in ((35,"П"),(665,"Л")):
            b.rounded_rectangle((u-23,10,u+23,58),9,fill=PAPER)
            label(b,(u,33),side,29,INK,True,"mm")
        u,v=np.rint((loc[:2]+.5)*s).astype(int)
        b.rectangle((u-18,v-11,u+18,v+11),outline=AMBER,width=3)
        ruler(b,s,50,step[0],667)
        img.paste(tile,(x,201))
        tile,xy=zoom(d,k,loc[:2],30,(700,410))
        b=ImageDraw.Draw(tile)
        mark(b,xy(loc[:2]),AMBER)
        ruler(b,30,5,step[0],377)
        img.paste(tile,(x,921))
        label(draw,(x,1364),"По маске на этом срезе   ·   ΔY = "+num(lines[t]["mask_minus_point_mm"])+" мм",25,INK,True)
    label(draw,(30,1420),"Бирюзовым показана маска тела с контуром 0,5. Жёлтое кольцо — проекция исходного центра на три среза. Положительное ΔY направлено к спине.",25,SUB)
    label(draw,(30,1490),"Ближайший срез   /   Проекция точек на плоскость XY",32,INK,True)
    for j,key in enumerate(("skin","model")):
        x = 26+716*j
        p = d["points"][key]
        line = lines[4+j]
        gap = line["native_minus_point_mm" if key=="skin" else "L0_minus_point_mm"]
        q = p+[0,gap,0]
        label(draw,(x,1543),("Поверхность по КТ" if j==0 else "Сетка L0")+"   ·   П − Б = "+num(gap,4)+" мм",26,INK,True)
        tile,xy = zoom(d,k0,loc[:2]+[0,.21],230,(700,372),False)
        b=ImageDraw.Draw(tile)
        pos1,pos2 = [xy(((v-origin)/step)[:2]) for v in (p,q)]
        b.line([pos1,pos2],PINK,3)
        for (u,v),txt,col in [(pos1,"Б",PINK),(pos2,"П",BLUE)]:
            mark(b,(u,v),col)
            b.rounded_rectangle((u+25,v-21,u+71,v+22),7,fill=PAPER)
            label(b,(u+48,v),txt,26,col,True,"mm")
        ruler(b,230,.5,step[0],338)
        img.paste(tile,(x,1577))
    x=1470
    label(draw,(x,1543),"На линии через исходный центр",27,INK,True)
    label(draw,(x,1598),"z = "+num(a[2])+" мм   ·   отсчёт вдоль Y",25,SUB)
    for j,(key,title,col) in enumerate([("mask_minus_point_mm","Маска 0,5",LUNG),("native_minus_point_mm","Поверхность КТ",INK),("L0_minus_point_mm","Сетка L0",INK)]):
        y=1662+53*j
        label(draw,(x,y),title,25,col,True)
        val=lines[3][key]
        label(draw,(2120,y),("+" if val>0 else "")+num(val,4)+" мм",26,col,True,"rm")
    label(draw,(x,1845),"Розовая Б — ближайшая точка к центру.",24,PINK,True)
    label(draw,(x,1893),"Голубая П — первая со спины на линии через Б.",24,BLUE,True)
    label(draw,(30,2001),"Размер вокселя 0,879 × 0,879 × 1,25 мм. При увеличении сохранены отдельные воксели. Разности меньше шага сетки не определяют положение на коже.",25,SUB)
    label(draw,(30,2056),"Уровень 0,5 найден по линейной интерполяции маски. На срезах координаты по высоте различаются. Исходный центр сохранён без смещения.",25,SUB)
    save(img,"U2_posterior_CT.png")


def release(info):
    source = original_release()
    buf = io.StringIO(newline="")
    writer = csv.writer(buf,lineterminator="\n")
    keys = ("mask_minus_point_mm","native_minus_point_mm","L0_minus_point_mm","L0_minus_mask_mm")
    writer.writerow(["participant","line",*keys,"status"])
    for name,q in info["profiles"].items():
        writer.writerow(["U2",name,*[f"{q[field]:.8f}" for field in keys],STATUS])
    freeze(HERE/"mask_review.csv",buf.getvalue().encode())
    source["products"].update({f:sha(OUT/f) for f in
                               ("manifest.json","U2_posterior_CT.png","U2_posterior_CT.json")})
    source["source"].update({"placements/"+name:sha(HERE/name) for name in ("review.py","test_review.py")})
    source["software"]["scikit-image"]=version("scikit-image")
    source["mask_review_sha256"]=sha(HERE/"mask_review.csv")
    source["review_inputs"]=info["sources"]
    source["review_platform"]=platform.python_version()
    source["release_bytes"]=sum((OUT/f).stat().st_size for f in source["products"])
    require(len(source["products"])==31,"incomplete release")
    write_json(OUT/"manifest_CT.json",source)
    print("Combined manifest",len(source["products"]),source["release_bytes"],sha(OUT/"manifest_CT.json"))


def main():
    d=inputs()
    a=d["points"]["raw"]
    loc=(a-d["origin"])/d["step"]
    i,j,k=np.rint(loc).astype(int)
    points = [np.array([a[0],a[1],d["origin"][2]+s*d["step"][2]]) for s in (k-1,k,k+1)]
    lines=[measurement(d,p) for p in points+list(d["points"].values())]
    for r in lines:
        print([num(r[key],6) for key in ("mask_minus_point_mm","native_minus_point_mm","L0_minus_point_mm","L0_minus_mask_mm")])
    plate(d,lines)
    info=dict(participant="U2",status=STATUS,sources=d["hashes"],step_mm=d["step"].tolist(),origin_lps_mm=d["origin"].tolist(),
              records=["R100 I−","R200 V−"],profiles=dict(zip(("below","nearest","above","raw","skin","model"),lines)),
              mask=d["body"][i,j-3:j+3,k-1:k+2].astype(int).tolist(),
              hu=d["ct"][i,j-3:j+3,k-1:k+2].tolist())
    write_json(OUT/"U2_posterior_CT.json",info)
    release(info)


if __name__=="__main__":
    main()
