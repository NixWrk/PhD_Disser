"""Срезы КТ, смещения у стыка и сечения элементов L2. Только геометрия."""
import argparse
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes
from inputs_iii import (OUT, PADS, SUBJECTS, FIXED, SIDES, ad, np, require, sha,
                        write, encode, digest, anatomy, load_archive, room)
from refined import read_grid, read_shape, original_plan
from sheets_iii import (label, INK, AMBER, BLUE, PAPER, CARD, SUB, LIGHT, BASE,
                        LABELS, decimal, save, audit_inputs)

WINDOW = 416
SCALE = 2.6
SIDENAME = {"R": "Правая рука", "L": "Левая рука"}
OFFSET = dict(reference=70, oval=70, radius=70, taper=165, longer=190, junction=10)
COLUMNS = dict(soft="Мягкие ткани", mixed10="Смесь с 10 % жира", core="Костный стержень",
               layer10="Слой жира", both="Стержень и слой")
COLORS = np.array([[88,126,150], [184,224,255], [255,163,74]], float)
CT = ("Край тома", "Плоскость у стыка", "Первый полный круг")
W, H = 2500, 2370
TW, TH = 2530, 5630


def crops(row):
    """Fixed coordinates in the two earlier PNGs, no resampling or new CT window."""
    y = 206 + row*634
    for i, key in enumerate(("edge","join","full_disk")):
        left, top = 50+i*468, 312+row*632
        yield key, (left,top,left+416,top+416), (46+i*442,y+91)
    # Right arm I+, V+; left arm I-, V-.
    for i,k in enumerate(SIDES[row][2]):
        top = 2275+k*238
        yield "A"+str(k+1), (28,top,761,top+227), (40+780*i,1552+row*244)


def paste_or_check(image, s, verify=False):
    with Image.open(ad.ROOT/s/"sections.png") as ct, Image.open(PADS/f"{s}_L1_L2.png") as pads:
        require(ct.size==(1920,1630), "section dimensions")
        for row in range(2):
            for name,box,xy in crops(row):
                panel = (pads if name.startswith("A") else ct).crop(box).convert("RGB")
                if verify:
                    x,y = xy
                    require(image.crop((x,y,x+panel.width,y+panel.height)).tobytes()==panel.tobytes(),
                            "modified CT or electrode panel")
                else:
                    image.paste(panel,xy)


def scatter(d,y,g,raw,m,side,sign,surface):
    r = m.ref[side]
    u = sign*(g["x"][surface,0]-r["cut_x_mm"])
    movement = np.linalg.norm(raw["x"][surface]-g["x"][surface],axis=1)
    moved = (movement>0)&(sign*g["x"][surface,0]>0)
    position, shift = u[moved],movement[moved]
    join = sign*(r["join_x_mm"]-r["cut_x_mm"])
    i,v = sign*(r["raw"][:,0]-r["cut_x_mm"])
    ad.near([i,v],[120,20],"fixed poles")
    require(-35<join<position.min()<0<position.max()<v and 0<shift.max()<=.08,"joint extent")
    x0,x1,y0,y1 = 1484,2396,y+117,y+486
    px = lambda t: int(round(x0+(t+35)*(x1-x0)/60))
    py = lambda t: int(round(y1-t*(y1-y0)/.080))
    label(d,(1398,y+30),"Модуль перемещения узлов поверхности L2, мкм",27,INK,True)
    label(d,(2447,y+30),str(len(position))+" узл.",22,SUB,False,"rm")
    for a in range(0,81,20):
        h = py(a/1000)
        d.line((x0,h,x1,h),"#345066",2)
        label(d,(x0-20,h),str(a),22,SUB,False,"rm")
    for a in range(-30,21,10):
        w = px(a)
        d.line((w,y0,w,y1),"#345066",1)
        label(d,(w,y1+23),str(a).replace("-","−"),22,SUB,False,"mm")
    for t,text,col in [(join,"Стык",LIGHT),(0,"Срез модели",INK),(v,"V+" if side=="R" else "V−",BLUE)]:
        w = px(t)
        d.line((w,y0,w,y1),col,2)
        label(d,(w,y0-26),text,23,col,True,"mm")
    for a,h in zip(position,shift):
        w,t = px(a),py(h)
        d.ellipse((w-2,t-2,w+2,t+2),fill="#d7bbff")
    label(d,(x0,y+555),"Расстояние вдоль оси от среза модели, мм    ·    К торцу вправо",24,INK)
    label(d,(x0,y+597),"Стык на "+decimal(-join,1)+" мм внутрь. Максимум смещения "+decimal(shift.max()*1e3,3)+" мкм.",23,LIGHT)
    return dict(count=int(moved.sum()),peak_mm=float(shift.max()),inset_mm=float(-join))


def joint(s,g,m):
    raw,_,marker = read_shape(s,2,"junction",g)
    surface = np.unique(g["b"])
    sections = {(v["side"],v["section"]):v for v in ad.table(ad.ROOT/"tables/sections.csv")
                if v["code"]==s}
    sheet = Image.new("RGB",(W,H),PAPER)
    d = ImageDraw.Draw(sheet)
    label(d,(38,49),f"У{s[1]}   /   Стык продолжения с плечом и площадки ТТРКГ",43,INK,True)
    label(d,(W-40,49),"Серия III   ·   Изменение стыка",29,LIGHT,True,"rm")
    label(d,(40,116),"КТ на глубоком вдохе   ·   Сагиттальные сечения 160 × 160 мм   ·   Передняя поверхность слева, голова вверху",28,SUB)
    label(d,(40,163),"Штриховка — КТ недоступна. Фиолетовый круг — сечение модели. На цветных срезах голубым отмечена плечевая кость, оранжевым — подкожный жир.",25,SUB)
    result = {}
    for j,(side,sign,_) in enumerate(SIDES):
        y = 206+j*634
        d.rounded_rectangle((24,y,W-24,y+624),14,CARD)
        label(d,(46,y+30),SIDENAME[side]+"   /   Глубина от среза модели внутрь",26,INK,True)
        for k,key in enumerate(("edge","join","full_disk")):
            q = sections[side,key]
            l = 46+k*442
            label(d,(l,y+67),CT[k],23,SUB,True)
            label(d,(l,y+542),"Глубина   "+decimal(float(q["inward_cut_mm"]),2)+" мм",23,INK)
            label(d,(l,y+586),"Тело в круге   "+decimal(float(q["disk_in_body_pct"]),1)+" %",23,SUB)
        result[side] = scatter(d,y,g,raw,m,side,sign,surface)
        ad.near(result[side]["inset_mm"],float(sections[side,"join"]["inset_mm"]),"CT plane")
    require(sum(v["count"] for v in result.values())==int(np.sum((g["x"][surface]!=raw["x"][surface]).any(1))),
            "joint nodes not covered")
    label(d,(42,1510),"Площадки сверху на руках   /   Для всех шести форм",30,INK,True)
    label(d,(W-48,1510),"Касательная плоскость L0   ·   27 пикселей на мм",24,SUB,False,"rm")
    paste_or_check(sheet,s)
    for j,(side,sign,poles) in enumerate(SIDES):
        y = 1552+j*244
        label(d,(1630,y+31),SIDENAME[side],29,INK,True)
        label(d,(1630,y+86),("I+" if j==0 else "I−")+"     120 мм от среза к торцу",25,AMBER,True)
        label(d,(1630,y+133),("V+" if j==0 else "V−")+"     20 мм от среза к торцу",25,BLUE,True)
        label(d,(1630,y+186),"Расстояние между исходными метками   100 мм",24,INK)
        d.line((2250,y+80,2385,y+80),INK,4)
        for t in (2250,2385):
            d.line((t,y+72,t,y+88),INK,3)
        label(d,(2318,y+51),"5 мм",22,INK,True,"mm")
    for k,line in enumerate([
        "Белый крест обозначает проекцию метки на сетку, тёмная точка — центр площади. Все узлы и площади площадок сохранены.",
        "Смещение на карточке отсчитано от проекции до центра площади, перенос — от исходной метки на реконструкции до центра площади.",
        "На графике показаны только смещённые узлы. Ноль по горизонтали соответствует срезу модели. Граница тома КТ и срез модели различаются.",
        "Полное покрытие круга маской тела не означает, что плечо целиком попало в поле зрения. Продолжение руки за границей КТ задано условно."
    ]):
        label(d,(42,2082+69*k),line,27,INK if k in (0,2) else SUB)
    return sheet,dict(npz=marker["sha"],sides=result,ct=sha(ad.ROOT/s/"sections.png"),
                      approved=sha(PADS/f"{s}_L1_L2.png"))


def pixel_ids(points, width=WINDOW, scale=SCALE):
    """Sample x=0 on the actual tetrahedra. One cell per pixel, deterministic face ties."""
    require(points.ndim==3 and points.shape[1:]==(4,3), "tetrahedra")
    inv = np.linalg.inv(np.concatenate((points,np.ones((*points.shape[:2],1))),axis=2))
    bounds = points[:,:,1:]*np.array([scale,-scale]) + (width-1)/2
    lo = np.ceil(bounds.min(1)-1e-8).astype(int).clip(0,width)
    hi = np.floor(bounds.max(1)+1e-8).astype(int).clip(-1,width-1)
    nx,ny = np.maximum(hi-lo+1,0).T
    count = nx*ny
    image = np.full((width,width),-1,dtype=np.int32)
    for first in range(0,len(points),256):
        block = np.arange(first,min(len(points),first+256))
        n = count[block]
        cell = np.repeat(block,n)
        t = np.arange(len(cell))-np.repeat(np.cumsum(n)-n,n)
        u = lo[cell,0]+t%nx[cell]
        v = lo[cell,1]+t//nx[cell]
        y = (u-(width-1)/2)/scale
        z = ((width-1)/2-v)/scale
        w = y[:,None]*inv[cell,1]+z[:,None]*inv[cell,2]+inv[cell,3]
        inside = (w>=-1e-9).all(1)
        np.maximum.at(image,(v[inside],u[inside]),cell[inside])
    return image


def section(g,raw,r,sign,offset,outside):
    x = raw["x"]
    chosen = np.flatnonzero(np.isin(raw["zones"],(1,2,3)))
    e = g["e"][raw["ids"][chosen]]
    along = sign*(x[:,0]-r["cut_x_mm"])-offset
    require(along[outside].max()<0,"non-distal cells in section")
    dist = along[e]
    take = (dist.min(1)<=0)&(dist.max(1)>0)
    t = e[take]
    ids = chosen[take]
    points = x[t].copy()
    points[:,:,0] = along[t]
    points[:,:,1:] -= r["centre_yz_mm"]
    require(len(t)>0 and abs(points[:,:,1:]).max()<80, "cropped section")
    lookup = pixel_ids(points)
    filled = lookup>=0
    require(50000<filled.sum()<80000 and np.array_equal(filled,binary_fill_holes(filled))
            and filled[WINDOW//2,WINDOW//2],"section missing or incomplete")
    b,f = raw["bone"][ids],raw["fat"][ids]
    index = lookup[filled]
    require(b[index].max()>.95 and f[index].max()>.60,"missing material")
    panels = []
    for name in ad.MATERIALS:
        coefficients = ad.variant(name,b,f)
        palette = (coefficients@COLORS).round().astype(np.uint8)
        pixels = np.full((WINDOW,WINDOW,3),BASE,np.uint8)
        pixels[filled] = palette[index]
        panels.append(Image.fromarray(pixels))
    return panels,dict(tetrahedra=len(ids),occupied=int(filled.sum()),outside_mm=float(offset+along[outside].max()),
                       mask=digest(filled.tobytes()),offset=offset,
                       pixels=[digest(q.tobytes()) for q in panels])


def tissues(s,g,m):
    require(tuple(COLUMNS)==ad.MATERIALS and tuple(OFFSET)==FIXED,"order")
    sheet = Image.new("RGB",(TW,TH),PAPER)
    d = ImageDraw.Draw(sheet)
    label(d,(38,51),f"У{s[1]}   /   Сечения искусственных продолжений рук",44,INK,True)
    label(d,(TW-39,51),"Серия III   ·   Сетка L2",30,LIGHT,True,"rm")
    label(d,(40,111),"Сагиттальные сечения 160 × 160 мм   ·   Передняя поверхность слева, голова вверху   ·   Все варианты заданы на модели",27,SUB)
    for l,col,txt in zip((40,1240,1770),COLORS,("Мягкие ткани без отдельно выделенной жировой ткани","Костный стержень","Жировая ткань")):
        d.rectangle((l,146,l+48,174),tuple(col.astype(int)))
        label(d,(l+64,161),txt,26,INK)
    for k,txt in enumerate(COLUMNS.values()):
        label(d,(555+k*437,225),txt,27,INK,True,"mm")
    results = []
    outside = np.zeros(len(g["x"]),bool)
    other = ~np.isin(m.z[g["root"]],(1,2,3))
    for i in range(0,len(other),100000):
        sl = slice(i,i+100000)
        outside[g["e"][sl][other[sl]]] = True
    for i,shape in enumerate(FIXED):
        room(1)
        raw,_,marker = read_shape(s,2,shape,g)
        offset = OFFSET[shape]
        for j,(side,sign,_) in enumerate(SIDES):
            y = 260+854*i+422*j
            if j==0:
                d.rounded_rectangle((23,y-3,TW-23,y+842),13,CARD)
            panels,record = section(g,raw,m.ref[side],sign,offset,outside)
            label(d,(40,y+100),f"{i+1:02d}   /   "+SIDENAME[side],26,INK,True)
            label(d,(40,y+159),LABELS[shape],24,LIGHT,True)
            label(d,(40,y+215),f"{offset} мм от среза",23,SUB)
            label(d,(40,y+252),"модели к торцу",23,SUB)
            d.line((43,y+323,173,y+323),INK,4)
            for u in (43,173):
                d.line((u,y+315,u,y+331),INK,3)
            label(d,(190,y+323),"50 мм",21,INK,True)
            for k,im in enumerate(panels):
                sheet.paste(im,(347+k*437,y))
            results.append(dict(shape=shape,side=side,npz=marker["sha"],**record))
    label(d,(40,5435),"В каждой строке показана одна плоскость. Цвет передаёт объёмные доли в тетраэдре, который пересекает плоскость сечения.",26,INK)
    label(d,(40,5503),"В смеси доля жира составляет 10 % в каждом элементе. Для слоя те же 10 % заданы по объёму всего продолжения с каждой стороны.",26,INK)
    label(d,(40,5571),"Доля площади на отдельном срезе может отличаться. Границы стержня и слоя за пределами КТ — допущения модели.",26,SUB)
    return sheet,dict(sections=results)


def check_sections(sheet,data):
    require(sheet.size==(TW,TH) and len(data["sections"])==12,"sections")
    for j,item in enumerate(data["sections"]):
        y = 260+854*(j//2)+422*(j%2)
        require(item["shape"]==FIXED[j//2] and item["side"]==SIDES[j%2][0]
                and item["offset"]==OFFSET[item["shape"]],"section order")
        for k in range(5):
            l = 347+k*437
            tile = sheet.crop((l,y,l+416,y+416))
            require(digest(tile.tobytes())==item["pixels"][k],"changed section")
            occupied = (np.asarray(tile)!=BASE).any(2)
            require(int(occupied.sum())==item["occupied"] and digest(occupied.tobytes())==item["mask"],
                    "section masks must agree")


def build(s,archive,preview):
    room()
    m = anatomy(s,archive)
    g = read_grid(s,2,original_plan(),m)
    for label_,method in (("joint",joint),("tissues",tissues)):
        image,detail = method(s,g,m)
        name = s+"_"+label_
        if method==joint:
            paste_or_check(image,s,True)
        else:
            check_sections(image,detail)
        stamp = save(image,name,preview)
        if not preview:
            with Image.open(OUT/(name+".png")) as saved:
                if method==joint:
                    paste_or_check(saved,s,True)
                else:
                    check_sections(saved,detail)
            write(OUT/(name+".json"),encode(dict(sheet=stamp,**detail)))
        print(name,stamp or "preview",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--subject",choices=SUBJECTS)
    cli.add_argument("--preview",action="store_true")
    args = cli.parse_args()
    room()
    audit_inputs()
    inputs = load_archive()
    for subject in ([args.subject] if args.subject else SUBJECTS):
        build(subject,inputs,args.preview)
