"""Локальный атлас. Показывает одну схему за раз, сохраняет вид при переключении."""
from source3 import OUT, HERE, checked, np, read, sha, save, require
from sheets3 import (pv, view, BOARDS, contacts, records, Image, ImageDraw, PAPER, INK,
                     SUB, CYL, BG, CARD, label, ru)
from plotly.offline import get_plotlyjs
import json
import sys


def rings(meta):
    im=Image.new("RGB",(1970,1430),PAPER)
    d=ImageDraw.Draw(im)
    label(d,(32,49),"У3   /   Площадки на продолжениях рук",44,INK,True)
    label(d,(32,110),"Сечения цилиндров поперёк оси руки. В каждой ячейке показаны площадки одного вывода. Передняя сторона слева, верхняя вверху.",25,SUB)
    for i,code in enumerate(("A","A22","A14","A_rev")):
        y=160+292*i
        d.rounded_rectangle((24,y,1946,y+273),17,CARD)
        label(d,(49,y+48),code,33,INK,True)
        label(d,(49,y+101),meta["groups"][code]["title"],26,INK)
        label(d,(49,y+159),("v4" if i<2 else "предложение"),25,SUB)
        for j,(arm,group) in enumerate(((0,"I"),(0,"U"),(1,"U"),(1,"I"))):
            x=596+366*j
            z=y+146
            join=meta["joins"][arm]
            origin=np.array(join["centre_yz_mm"])
            radius=join["radius_mm"]
            sign=1 if arm else -1
            base=abs(join["x_mm"])+join["inset_mm"]
            pts=[q for q in contacts(meta,code) if q[2].startswith(f"arm{arm}_{group}_")]
            delta=sign*pts[0][3]["raw"][0]-base
            label(d,(x,y+26),("Слева" if arm else "Справа")+"  ·  "+ru(delta,0)+" мм",21,SUB,True,"mm")
            d.ellipse((x-83,z-83,x+83,z+83),fill=BG,outline=CYL,width=3)
            for tag,color,pid,p in pts:
                dy,dz=(np.asarray(p["raw"][1:])-origin)/radius
                a,b=x+83*dy,z-83*dz
                d.ellipse((a-10,b-10,a+10,b+10),fill=color,outline=BG,width=2)
                label(d,(a+(42 if dy>=0 else -42),b),tag,25,color,True,"mm")
            label(d,(x,y+254),f"{len(pts)} площадки" if len(pts)>1 else "1 площадка",19,SUB,False,"mm")
    label(d,(35,1364),"Расстояния отсчитаны от плоскости обрезки плеча по оси цилиндра. Обхват 370 мм задан приближённо. Размер меток условный.",25,INK)
    label(d,(35,1401),"A14 объединяет четыре измерительные площадки на каждой руке. В A_rev те же верхние площадки меняют назначение.",24,SUB)
    im.save(OUT/"rings.png")


def build():
    paths,report=checked()
    meta=read(OUT/"pads.json")
    rings(meta)
    from scipy.io import loadmat
    m=loadmat(paths["mesh"],variable_names=["nodes_mm","boundary"])
    b=m["boundary"]-1
    shell=pv.PolyData(m["nodes_mm"],np.column_stack([np.full(len(b),3),b]))
    # Цвет продолжений определяется по фактической границе поля КТ.
    surfaces=[view.surf(shell,56000)]
    for n,limit in (("body",33000),("heart",12500),("lung",20000)):
        surfaces.append(view.surf(pv.read(paths["stl_"+n]),limit))
    data={}
    for code,g in meta["groups"].items():
        pts=contacts(meta,code)
        data[code]=dict(title=g["title"], status=g["status"], source=records(meta,code),
                        poles=[t[0] for t in pts], colors=[t[1] for t in pts],
                        ids=[t[2] for t in pts], **{k:[t[3][k] for t in pts]
                            for k in ("raw","model","centre","skin","closest","area_mm2","transfer_mm")})
    data=dict(leads=data,surfaces=surfaces,boards={k:[t,c] for k,(t,c,_) in BOARDS.items()})
    html=(HERE/"viewer.html").read_text(encoding="utf-8")
    page=html.replace("__PLOTLY__",get_plotlyjs()).replace("__DATA__",json.dumps(
        data,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    (OUT/"index.html").write_text(page,encoding="utf-8")
    print("Атлас У3",len(data["leads"]),flush=True)


if __name__=="__main__":
    build()
