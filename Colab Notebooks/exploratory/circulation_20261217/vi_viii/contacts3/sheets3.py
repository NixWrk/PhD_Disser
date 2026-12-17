"""Листы У3 на индивидуальной КТ и локальные виды отдельных физических контактов."""
from source3 import OUT, HERE, LPS, ROLES, read, sha, checked, require, nib, np
from PIL import Image, ImageDraw
import prepare_view as view
from prepare_view import PAPER, CARD, INK, AMBER, BLUE, PINK, LUNG, SUB, label
from sheets import legend
import pyvista as pv
import json
import sys

BG = "#08111a"
CYL = "#bb9cee"
NAMES = {"prior":"модель v4", "proposal":"предложение", "review":"требуется проверка"}
BOARDS = {
    "arms":("ТТРКГ на руках · исходные варианты",["A","A22"],1),
    "side":("Сборки справа · исходные варианты",["B60","B100","B140"],1),
    "teps":("ТЕПС · предложения по КТ",["T"+str(i) for i in range(2,8)],3),
    "right":("Спина справа · предложения",["R60","R100","R140","R200"],2),
    "left":("Спина слева · предложения",["L60","L100","L140","L200"],2),
    "extra_side":("Правая сторона · предложения",["B80","B120","BV60","BV140"],2),
    "extra_arms":("Руки · отдельные варианты без записи",["A14","A_rev","AE5"],1)}
PAIRS = [("001","B140","A22"),("005","B100","A22"),("006","B60","A22"),("007","B60","A")]
SIDE = {"top":"сверху","bottom":"снизу","front":"спереди","back":"сзади"}


def ru(x, places=2):
    return f"{x:.{places}f}".replace(".",",")


def records(meta, code):
    trials = [r for r in meta["trials"] if code in [r["BEI1"],r["BEI2"]]]
    if not trials:
        return "записи У3 нет"
    return ("BEI2" if code.startswith("A") else "BEI1")+"¹  ·  "+", ".join(
        t["record"]+("²" if t["switching"] else "") for t in trials)


def contacts(meta, code):
    return [(pole.replace("-","−"), AMBER if pole[0]=="I" else BLUE, pid, meta["pads"][pid])
            for pole, ids in meta["groups"][code]["groups"].items() for pid in ids]


def arrays(paths):
    ct = nib.load(paths["ct"])
    subject = read(paths["passport"])["subject_alias"]
    data, mask, step, origin = view.source_arrays(dict(ct=ct,affine=LPS@ct.affine,subject=subject))
    masks = {k:mask(k) for k in ("body","heart","lung")}
    front = view.front(data, masks.get, step)
    back = view.front(data[::-1,::-1],lambda k:masks[k][::-1,::-1],step)
    right = view.front(data.transpose(1,0,2)[::-1],lambda k:masks[k].transpose(1,0,2)[::-1],
                       step[[1,0,2]])
    return dict(front=front, back=back, right=right, data=data, step=step, origin=origin,
                lo=origin-step/2, hi=origin+step*(np.array(data.shape)-.5))


def plane(a, meta, codes, direction, key="raw", passive=False):
    base = a[direction]
    arms = any(k.startswith("A") for k in codes)
    w = 1780 if arms else (608 if direction=="right" else 940)
    require(not arms or direction=="front","Вид рук")
    im = Image.new("RGB",(w,824), BG)
    im.paste(base,((w-base.width)//2,88))
    lo,hi = a["lo"],a["hi"]
    z0 = hi[2]+44
    left,right = {"front":("П","Л"),"back":("Л","П"),"right":("Спина","Грудь")}[direction]
    axis = 1 if direction=="right" else 0
    centre = (hi[axis]+lo[axis])/2
    sign = 1 if direction=="front" else -1
    xlo,xhi = centre-sign*w/4,centre+sign*w/4
    d = ImageDraw.Draw(im)
    if arms:
        for j,join in enumerate(meta["joins"]):
            side = (-1,1)[j]
            x = (lo[0],hi[0])[j]
            u = round(2*(x-xlo))
            v = round(2*(z0-join["centre_yz_mm"][1]))
            rad = round(2*join["radius_mm"])
            x1,x2 = sorted((u,u+side*360))
            d.rectangle((x1,v-rad,x2,v+rad),fill="#322c49",outline=CYL,width=2)
            for y in range(v-rad-20,v+rad+30,14):
                d.line((u,y,u,y+6),fill=INK,width=2)
            label(d,((x1+x2)//2,v+rad+75),"продолжение руки",24,CYL,True,"mm")
            label(d,((x1+x2)//2,v+rad+108),"за границей КТ",22,SUB,False,"mm")
    xyz,tags,tones = [],[],[]
    for code in codes:
        for pole,color,pid,p in contacts(meta,code):
            # В A14 два центра одной пары V совпадают только во фронтальной проекции.
            if code=="A14" and pid.endswith("_back"):
                continue
            x,y,z = p[key]
            xyz.append([x if axis==0 else y,0,z])
            tags.append(pole)
            tones.append(color)
    view.annotate(im,xyz,(xlo,xhi,z0-im.height/2,z0),tags,tones)
    if passive:
        require("A" in codes and direction=="front","Нижние площадки рук")
        for pid in meta["trials"][-1]["passive_v4_assumption"]:
            x,_,z = meta["pads"][pid][key]
            u,v = round(2*(x-xlo)),round(2*(z0-z))
            d.ellipse((u-11,v-11,u+11,v+11),outline=INK,width=4,fill=BG)
    label(d,(24,31),left,24,SUB,True)
    label(d,(w-24,31),right,24,SUB,True,"rm")
    label(d,(w//2,30),{"front":"Спереди","back":"Сзади","right":"С правого бока"}[direction],
          24,SUB,True,"mm")
    d.line((24,798,124,798),INK,3)
    for u in (24,124):
        d.line((u,789,u,807),INK,3)
    label(d,(140,798),"50 мм",21,INK)
    if "A14" in codes:
        label(d,(w//2,795),"На каждой руке два средних V совпадают в проекции. См. поперечные сечения.",22,CYL,True,"mm")
    return im


def tile(a,meta,code,key="raw"):
    pieces = [plane(a,meta,[code],"front",key)]
    if code[0] in "LRB":
        pieces += [plane(a,meta,[code],"right" if code[0]=="B" else "back",key)]
    w = sum(p.width for p in pieces)+16*(1+len(pieces))
    out = Image.new("RGB",(w,910),CARD)
    d = ImageDraw.Draw(out)
    g = meta["groups"][code]
    label(d,(23,33),code+"  ·  "+g["title"],29,INK,True)
    label(d,(w-22,34),NAMES[g["status"]]+"   /   "+records(meta,code),24,
          AMBER if g["status"]=="review" else SUB,False,"rm")
    x=16
    for p in pieces:
        out.paste(p,(x,70))
        x+=p.width+16
    return out


def board(name,title,codes,cols,thumbnails):
    nx,ny = thumbnails[codes[0]].size
    w = cols*(nx+20)+20
    h = (len(codes)//cols)*(ny+20)+236
    im = Image.new("RGB",(w,h),PAPER)
    d = ImageDraw.Draw(im)
    label(d,(26,46),"У3   /   "+title,35,INK,True)
    legend(d,w-745,46)
    note = ("«Скорпион»   ·   100 кГц   ·   22.10.2026   ·   ¹ Роли каналов восстановлены по записям. ² В пробе 004 каналы отключали поочерёдно."
            if name in ("arms","side") else
            "Для каждого варианта показана отдельная гипотеза. Знаки полюсов заданы для модели. Совместной записи этих вариантов нет.")
    label(d,(26,99),note,24,SUB)
    for j,k in enumerate(codes):
        im.paste(thumbnails[k],(20+j%cols*(nx+20),139+j//cols*(ny+20)))
    label(d,(26,h-66),"Исходные центры на индивидуальной КТ. П и Л — стороны участника. Размер меток условный. Розовый контур — сердце, бирюзовый — лёгкие.",22,INK)
    label(d,(26,h-31),"Размещение на теле не измерено. Перенос, контуры площадок и поперечные срезы приведены отдельно в атласе У3.",22,SUB)
    im.save(OUT/(name+".png"))


def pairs(a,meta):
    im = Image.new("RGB",(2480,2140),PAPER)
    d = ImageDraw.Draw(im)
    label(d,(31,48),"У3   /   ТТРКГ и правое боковое отведение   ·   22.10.2026",42,INK,True)
    legend(d,1702,48)
    label(d,(32,112),"«Скорпион»   ·   100 кГц   ·   Роли BEI1 и BEI2 восстановлены по записям. Каждая строка — отдельная проба. П и Л — стороны участника.",28,SUB)
    for j,(n,b,t) in enumerate(PAIRS):
        y=160+467*j
        d.rounded_rectangle((24,y,2456,y+447),15,CARD)
        label(d,(57,y+59),"Проба "+n,36,INK,True)
        label(d,(57,y+136),"BEI1   ·   "+b,30,INK,True)
        label(d,(57,y+187),"Сбоку "+b[1:]+" мм",27,SUB)
        label(d,(57,y+272),"BEI2   ·   "+t,30,INK,True)
        label(d,(57,y+325),"ТТРКГ "+("1×1" if t=="A" else "2×2"),27,SUB)
        front = plane(a,meta,[t,b],"front")
        side = plane(a,meta,[b],"right")
        im.paste(front.resize((890,412),Image.Resampling.LANCZOS),(480,y+18))
        im.paste(side.resize((304,412),Image.Resampling.LANCZOS),(1440,y+18))
        # Увеличенная боковая проекция для чтения полюсов.
        crop=side.crop((145,222,528,620))
        im.paste(crop,(1915,y+24))
        label(d,(1778,y+213),"×2",26,SUB,True)
    label(d,(32,2058),"Фиолетовым показаны искусственные продолжения рук. В пробе 007 нижние контакты не подключены. Их наличие на модели — допущение.",27,INK)
    label(d,(32,2104),"На боковом виде показана только боковая сборка. Справа приведено её увеличение. Для 002, 003 и попеременной пробы 004 совместный сигнал не предполагается.",25,SUB)
    im.save(OUT/"pairs.png")


def variants(a,meta):
    im=Image.new("RGB",(1892,1990),PAPER)
    d=ImageDraw.Draw(im)
    label(d,(36,45),"У3   /   Проба 007 · два состава площадок",40,INK,True)
    legend(d,1138,45)
    label(d,(36,104),"Правая боковая сборка 60 мм и ТТРКГ 1×1. Пассивные площадки не входят в четыре активных вывода ТТРКГ.",26,SUB)
    for i,passive in enumerate((False,True)):
        y=146+899*i
        title=("Восемь активных площадок" if not passive else
               "Восемь активных и четыре пассивные нижние площадки · допущение v4")
        label(d,(56,y+20),title,30,INK,True)
        im.paste(plane(a,meta,["A","B60"],"front",passive=passive),(56,y+53))
    label(d,(36,1955),"Белые кольца обозначают пассивные площадки. Их физическое присутствие в пробе 007 требует проверки. Вид сбоку см. на листе пар.",24,SUB)
    im.save(OUT/"passive.png")
    im=Image.new("RGB",(3760,2028),PAPER)
    d=ImageDraw.Draw(im)
    label(d,(30,49),"У3   /   ТЕПС-4 и спина справа · предложения без электродов на руках и с ними",41,INK,True)
    legend(d,2100,49)
    label(d,(30,105),"Два отдельных варианта в каждой строке. Записей ТЕПС и задних отведений У3 нет. Фиолетовым показаны искусственные продолжения рук.",27,SUB)
    for j,k in enumerate(("R100","R200")):
        y=145+j*925
        label(d,(30,y+38),"Без электродов на руках · ТЕПС-4",31,INK,True)
        label(d,(998,y+38),"Общий задний вид · "+k+" · "+k[1:]+" мм",30,INK,True)
        label(d,(1945,y+38),"С ТТРКГ 1×1 · спереди",30,INK,True)
        im.paste(plane(a,meta,["T4"],"front"),(28,y+75))
        im.paste(plane(a,meta,[k],"back"),(985,y+75))
        both=plane(a,meta,["A","T4"],"front")
        im.paste(both,(1950,y+75))
    im.save(OUT/"model_pairs.png")


def patch_pic(p,col):
    # Вид по местной нормали, как в paired/show_contacts.py. Частичные грани сохраняются.
    polys = [np.array(q) for q in p["polygons"]]
    v = np.vstack(polys)-p["model"]
    frame = np.linalg.svd(v,full_matrices=False)[2][:2].T
    def xy(x):
        return [tuple(t) for t in (156+38*(np.atleast_2d(x)-p["model"])@frame)]
    pic = Image.new("RGB",(312,312),BG)
    d = ImageDraw.Draw(pic)
    for poly in polys:
        d.polygon(xy(poly),fill=col,outline="#18394f")
    d.line((142,156,170,156),fill="white",width=4)
    d.line((156,142,156,170),fill="white",width=4)
    x,y = xy(p["centre"])[0]
    d.ellipse((x-5,y-5,x+5,y+5),fill=BG,outline=PINK,width=2)
    d.line((18,291,56,291),fill=INK,width=3)
    label(d,(65,291),"1 мм",17,INK)
    return pic


def section(a,pid,p,col):
    pt = np.array(p["raw"])
    if not p["synthetic_arm"]:
        return view.axial(a["data"],a["step"],a["origin"],pt,"КТ",col)
    # Область вне КТ показываем отдельно на расширенном срезе. Без экстраполяции HU.
    k = int(np.clip(round((pt[2]-a["origin"][2])/a["step"][2]),0,a["data"].shape[2]-1))
    arr = (a["data"][:,:,k].T.astype(float)+1000)*255/1450
    ct = Image.fromarray(np.uint8(np.clip(arr,0,255))).convert("RGB").resize((640,640))
    x0 = 360 if pt[0]<0 else 0
    im = Image.new("RGB",(1000,640),BG)
    im.paste(ct,(x0,0))
    u,v = (pt[:2]-a["lo"][:2])*640/(a["hi"][:2]-a["lo"][:2])
    u+=x0
    d=ImageDraw.Draw(im)
    edge=x0 if x0 else 640
    d.line((edge,0,edge,640),fill=CYL,width=3)
    d.ellipse((u-12,v-12,u+12,v+12),outline=col,width=4)
    d.line((u-32,v,u+32,v),fill=col,width=2)
    d.line((u,v-32,u,v+32),fill=col,width=2)
    label(d,(180 if x0 else 820,114),"Вне поля КТ",26,CYL,True,"mm")
    label(d,(17,38),"П",24,INK,True)
    label(d,(982,38),"Л",24,INK,True,"rm")
    label(d,(500,38),"Ближайший срез   ·   z = "+ru(a["origin"][2]+k*a["step"][2])+" мм",24,INK,True,"mm")
    return im


def details(a,meta,code):
    items = contacts(meta,code)
    im = Image.new("RGB",(1860,161+382*len(items)),PAPER)
    d=ImageDraw.Draw(im)
    label(d,(22,41),"У3   /   "+code+"   ·   "+meta["groups"][code]["title"],34,INK,True)
    label(d,(1831,42),records(meta,code),27,SUB,False,"rm")
    label(d,(22,101),"Слева — ближайший срез и исходная метка. На площадке белый крест — центр L0, точка — центр площади. Все расстояния в мм.",25,SUB)
    for j,(tag,col,pid,p) in enumerate(items):
        y = 141+382*j
        d.rounded_rectangle((20,y,1840,y+365),14,CARD)
        img = section(a,pid,p,col)
        img.thumbnail((540,350),Image.Resampling.LANCZOS)
        im.paste(img,(27+(540-img.width)//2,y+(365-img.height)//2))
        im.paste(patch_pic(p,col),(577,y+26))
        side = SIDE.get(pid.split("_")[-1],"")
        kind = "целые грани v4" if p["type"]=="v4_faces" else "части граней"
        label(d,(922,y+39),tag+"  "+side,30,col,True)
        label(d,(1815,y+40),kind+"   ·   "+ru(p["area_mm2"],4)+" мм²",25,INK,True,"rm")
        for i,(name,key) in enumerate([("Исходный","raw"),("На сетке L0","model"),("Центр площади","centre")]):
            label(d,(922,y+93+i*46),name,23,SUB)
            for k,value in enumerate(p[key]):
                label(d,(1340+208*k,y+93+i*46),ru(value,3),23,INK,False,"rm")
        label(d,(922,y+255),"До поверхности КТ   "+ru(p["ds_mm"],3)+"      ·      до L0   "+ru(p["dm_mm"],3),24,SUB)
        label(d,(922,y+312),"Смещение до центра площади   "+ru(p["transfer_mm"],3)+"      ·      размах   "+ru(p["span_mm"],3),24,INK)
    im.save(OUT/"details"/(code+".png"))


def render():
    paths,report = checked()
    meta = read(OUT/"pads.json")
    require(report["mesh_sha"]==meta["mesh_sha"] and sha(OUT/"contacts.csv")==meta["contacts_sha256"],"Версия")
    a=arrays(paths)
    (OUT/"details").mkdir(exist_ok=True)
    (OUT/"view").mkdir(exist_ok=True)
    tiles={}
    for code in meta["groups"]:
        tiles[code]=tile(a,meta,code)
        tiles[code].save(OUT/"view"/(code+".png"))
        tile(a,meta,code,"model").save(OUT/"view"/(code+"_L0.png"))
        details(a,meta,code)
    for key,args in BOARDS.items():
        board(key,*args,tiles)
    pairs(a,meta)
    variants(a,meta)
    print("Семь листов, четыре пары и 26 комплектов срезов",flush=True)


if __name__=="__main__":
    render()
