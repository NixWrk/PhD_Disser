"""ЭС2.2а. Выходит ли маска плеча за поле КТ у исходных I+ и I−?"""
import csv
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"placements"))
from sheets import OUT, SAVED, read, require, sha, read_plans, view, label, AMBER, INK, PAPER, LUNG, SUB
from landmarks import CFG, ROOT, nib

ARCHIVE = 'b178ded2c7a3a618748d4adcaf073acea5da4e5cea6a47c5492ccf91e87a0dd1'


def inputs():
    path = OUT/"manifest_CT.json"
    require(sha(path) == ARCHIVE, "version of placement review")
    name = "U1_contacts.json"
    require(sha(OUT/name) == read(path)["products"][name], "contacts changed")
    ref = read(OUT/name)
    source = ref["contacts_source"]
    subject, _, _ = read_plans("U1")
    cfg, = [v for v in read(CFG)["subjects"] if v["subject_alias"] == subject]
    record = ROOT/cfg["source_passport"]
    require(sha(record) == cfg["source_passport_sha256"] == source["mask_passport"], "passport")
    p = Path(read(SAVED/subject/"configuration.local.json")["inputs"]["ct"])
    require(sha(p) == read(record)["ct_sha256"] == source["ct"], "CT")
    ct = nib.load(p)
    affine = np.diag([-1,-1,1,1])@ct.affine
    np.testing.assert_allclose(affine,source["affine_lps"],rtol=0,atol=1.e-7)
    raw,mask,step,origin = view.source_arrays(dict(affine=affine,ct=ct,subject=subject))
    body = mask("body")
    points = ref["leads"]["T3"][::3]
    require([a["role"] for a in points] == ["I+","I−"],"order")
    for idx, a in zip((4,7),points):
        np.testing.assert_array_equal(a["raw"],source["source_lps_mm"][idx])
        np.testing.assert_allclose(a["skin"],a["model"],atol=1.e-7,rtol=0)
        np.testing.assert_allclose(a["skin"][:2],a["raw"][:2],atol=1.e-7,rtol=0)
        v = np.linalg.solve(affine,np.r_[a["raw"],1])[:3]
        ijk = (a["raw"]-origin)/step
        np.testing.assert_allclose(affine@np.r_[v,1],np.r_[a["raw"],1],atol=1.e-7,rtol=0)
        require(ct.dataobj[tuple(np.rint(v).astype(int))] == raw[tuple(np.rint(ijk).astype(int))],"orientation")
    return raw,body,step,origin,points


def check_column(body, step, u, radius=2.5):
    """Cover the entire disk with all voxel footprints touching it, not just centres."""
    x,y,z = u
    require(0 <= z <= body.shape[2]-1,"outside volume")
    x2,y2 = np.ogrid[:body.shape[0],:body.shape[1]]
    dist = np.hypot(np.maximum(abs(x2-x)-.5,0)*step[0],np.maximum(abs(y2-y)-.5,0)*step[1])
    inside = dist <= radius
    require(min((x+.5)*step[0],(body.shape[0]-.5-x)*step[0],
                (y+.5)*step[1],(body.shape[1]-.5-y)*step[1]) > radius,"lateral cut")
    k = int(np.floor(z+.5))
    v = body[:,:,k:][inside]
    last = body[:,:,-1]
    require(np.any(~last),"no background")
    return dict(slices=v.shape[1],columns=len(v),through=int(np.all(v,axis=1).sum()),
                filled_top=int(v[:,-1].sum()),top_gap_mm=float(dist[~last].min()),
                top_distance_mm=float((body.shape[2]-.5-z)*step[2]))


def examine():
    raw,body,step,origin,points = inputs()
    rows=[]
    for a in points:
        u=(a["raw"]-origin)/step
        stats=check_column(body,step,u)
        # Second check via nearest-voxel interpolation on a 0.1 mm physical grid.
        t=np.arange(-25,26)/10
        x,y=np.meshgrid(t,t)
        keep=x*x+y*y<=6.25
        kk=np.arange(int(np.floor(u[2]+.5)),body.shape[2])
        ix=np.broadcast_arrays(u[0]+x[keep,None]/step[0],u[1]+y[keep,None]/step[1],kk)
        vox=map_coordinates(body,ix,order=0)
        if stats["through"] == stats["columns"]:
            require(vox.all(),"independent disk check")
        rows.append(dict(participant="U1",lead="T3",role=a["role"],**stats,
                         projection_mm=a["dm"],covered_samples=int(vox.sum()),samples=vox.size,
                         status="cut" if stats["through"]==stats["columns"] else "review"))
    return rows,(raw,body,step,origin,points)


def save(path,data):
    if path.exists():
        require(path.read_bytes()==data, "changed product "+path.name)
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:f.write(data)


def draw(d,rows):
    raw,body,step,origin,points=d
    image=Image.new("RGB",(1560,1140),PAPER)
    pen=ImageDraw.Draw(image)
    label(pen,(36,49),"У1    /    ТЕПС‑3. Верхняя граница КТ у плечевых контактов",40,INK,True)
    label(pen,(36,105),"Срезы через каждый исходный центр. Спереди слева, спина справа. Масштаб одинаков для обоих плеч.",24,SUB)
    def panel(x,y,u,ax,ay,z,width,height,scale):
        i0,j0=(u[k] for k in (ax,ay))
        i=np.rint(i0+(np.arange(width)+.5-width/2)/scale/step[ax]).astype(int)
        j=np.rint(j0+z*(np.arange(height)+.5-height/2)/scale/step[ay]).astype(int)
        coords=[int(np.rint(q)) for q in u]
        coords[ax],coords[ay]=np.broadcast_arrays(i,j[:,None])
        values=map_coordinates(raw, np.broadcast_arrays(*coords), order=0,mode="constant",cval=-1024)
        mask=map_coordinates(body,np.broadcast_arrays(*coords),order=0)
        gray=np.clip((values.astype(float)+340)*255/860,0,255).astype('uint8')
        rgb=np.repeat(gray[...,None],3,axis=-1)
        rgb[mask]=(rgb[mask]*.78+np.array([44,184,179])*.22).astype("uint8")
        rgb[(j<0)|(j>=raw.shape[ay]),:]=[27,48,66]
        image.paste(Image.fromarray(rgb),(x,y))
        cx,cy=x+width//2,y+height//2
        radius=round(2.5*scale)
        pen.ellipse((cx-radius-2,cy-radius-2,cx+radius+2,cy+radius+2),outline=PAPER,width=6)
        pen.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),outline=AMBER,width=3)
        pen.ellipse((cx-3,cy-3,cx+3,cy+3),fill=AMBER)
        pen.rectangle((x+10,y+height-60,x+148,y+height-9),fill=PAPER)
        label(pen,(x+19,y+height-43),"10 мм",18)
        pen.line((x+20,y+height-23,x+20+10*scale,y+height-23),fill=INK,width=4)
        return cx,cy
    for side,(a,r) in enumerate(zip(points,rows)):
        start=36+side*764
        u=(a["raw"]-origin)/step
        tag="Правое плечо   ·   I+" if not side else "Левое плечо   ·   I−"
        label(pen,(start,172),tag,30,AMBER,True)
        gap=r["top_distance_mm"]
        label(pen,(start,221),f"От центра до края тома {gap:.2f} мм".replace(".",","),24)
        cx,cy=panel(start,254,u,1,2,-1,722,364,8)
        line=round(cy-gap*8)
        pen.line((start,line,start+721,line),fill=view.PINK,width=3)
        label(pen,(start+16,289),"Вне поля КТ",23,SUB,True)
        label(pen,(start+16,line-25),"Верхняя граница тома",21,view.PINK,True)
        label(pen,(start,662),"Последние три поперечных среза   ·   от нижнего к верхнему",22,INK,True)
        for t in range(3):
            loc=u.copy()
            loc[2]=body.shape[2]-3+t
            panel(start+244*t,699,loc,0,1,1,234,198,6)
            name="Ближайший" if t==0 else ("Выше" if t==1 else "Последний")
            label(pen,(start+244*t+117,921),name,19,SUB,False,"mm")
        label(pen,(start,974),f'Во всех {r["through"]} из {r["columns"]} столбцов маска доходит до границы.',23,LUNG,True)
    label(pen,(36,1030),"Жёлтое кольцо диаметром 5 мм показывает масштаб и положение центра. На поперечных срезах передняя сторона вверху.",21,SUB)
    label(pen,(36,1071),"Бирюзовым выделена маска тела. Обе проекции попадают на плоскость обреза. Положение кожи над срезом неизвестно.",22,INK)
    label(pen,(36,1111),"Размер вокселя 0,766 × 0,766 × 1,25 мм. Координаты сохранены. Схема служит для проверки границы поля КТ.",20,SUB)
    out=io.BytesIO()
    image.save(out,format="PNG")
    save(HERE/"private/U1_shoulders.png",out.getvalue())


def main():
    rows,d=examine()
    for r in rows:print(r)
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    w.writeheader()
    for r in rows:w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})
    save(HERE/"shoulders.csv",buf.getvalue().encode())
    draw(d,rows)


if __name__=="__main__":
    main()
