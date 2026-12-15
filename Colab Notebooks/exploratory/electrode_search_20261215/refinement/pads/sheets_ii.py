"""Reuse exact pixels of the accepted CT views. Plot new, verified polygons separately."""
import argparse
import io
from inputs import (ex, np, codes, OUT, SAVED, MESH, require, read, encode, digest, write, sha, pinned, STATUS)
from PIL import Image, ImageDraw
from sheets import legend
from prepare_view import label, INK, AMBER, PAPER, CARD, SUB, COLORS, SCALE

W, H = 3800, 3470
NAMES = {"A":"ТТРКГ 1×1", "T3":"ТЕПС-3", "T4":"ТЕПС-4",
         "R100":"Справа на спине, 100 мм", "R200":"Справа на спине, 200 мм"}


def views(s):
    # Pixel boxes of placements/plates.py. No interpolation or rescaling of the original images.
    manifest = pinned(ex.DATA/"manifest_CT.json",ex.ARCHIVE)
    require(SCALE == 2, "CT scale")
    boxes = {}
    for stem,dims,crops in [
        ("TEPS",(2876,1812),[("T3",977,187,912,714),("T4",1919,187,912,714)]),
        ("right",(1934,1812),[("R100",977,187,912,714),("R200",977,977,912,714)]),
        ("arms",(1760,2320),[("front",30,184,1700,960),("above",30,1214,1700,960)])]:
        src = ex.DATA/f"{s}_{stem}.png"
        require(sha(src)==manifest["products"][src.name], "CT plate SHA")
        with Image.open(src) as img:
            require(img.mode=="RGB" and img.size==dims,"CT plate size")
            for tag,x,y,w,h in crops:
                boxes[tag] = img.crop((x,y,x+w,y+h))
    return boxes


def load_level(s, level):
    tag = f"{s}_L{level}"
    d = OUT/tag
    info = read(d/"ready.json")
    require(info["level"]==level and info["subject"]==s and info["leads"]==codes(s)
            and info["manifest_sha"]==ex.ARCHIVE and info["roles"]==ex.ROLES
            and info["reference_support_sha"]==SAVED[s], "level identity")
    for stem in ("pads","support"):
        require(sha(d/(stem+".mat"))==info[stem+"_sha"], "MAT changed")
    if level:
        require(info["mesh_sha"]==sha(MESH/tag/"mesh.mat")
                and info["mesh_marker_sha"]==sha(MESH/tag/"ready.json"), "mesh changed")
    data = pinned(d/"geometry.json",info["geometry_sha"])
    lookup = {(r["lead"],r["role"]):r for r in data["rows"]}
    require(len(lookup)==len(data["contacts"])==len(codes(s))*4, "incomplete level")
    return data["contacts"],lookup,sha(d/"ready.json")


def plot_disk(d, xy, patch, anchor, color):
    # As in paired/show_contacts.py, use a tangent view. Freeze its two axes to L0 across levels.
    origin = np.asarray(anchor["model"])
    q = np.vstack(anchor["polygons"])-origin
    _,_,axes = np.linalg.svd(q,full_matrices=False)
    for row in axes[:2]:
        if row[np.argmax(abs(row))]<0:
            row *= -1
    def screen(points):
        return np.rint((np.asarray(points)-origin)@axes[:2].T*27+xy).astype(int)
    for polygon in patch["polygons"]:
        points = screen(polygon)
        require(np.max(np.abs(points-xy))<95,"disk crop")
        d.polygon(list(map(tuple,points)),fill=color,outline="#436175")
    x,y = xy
    d.line((x-11,y,x+11,y),INK,3)
    d.line((x,y-11,x,y+11),INK,3)
    u,v = screen(patch["centre"])
    d.ellipse((u-4,v-4,u+4,v+4),fill="#0b1722",outline=INK,width=1)


def draw(s, levels, preview=False):
    tiles = views(s)
    data = {n:load_level(s,n) for n in {0,*levels}}
    base = data[0][0]
    sheet = Image.new("RGB",(W,H),PAPER)
    d = ImageDraw.Draw(sheet)
    title = " и ".join("L"+str(n) for n in levels)
    label(d,(37,48),f"У{s[1]}   /   Размещение электродных сборок   ·   Серия II   /   {title}",47,INK,True)
    legend(d,2984,49)
    label(d,(39,114),"КТ на глубоком вдохе   ·   П и Л — стороны участника   ·   Каждый вариант показан отдельно   ·   Метки исходных центров увеличены",31,SUB)
    label(d,(3754,114),"«Скорпион»   /   100 кГц",30,INK,True,"rm")
    places = {}
    for j,key in enumerate(("T3","T4","R100","R200")):
        x = 25+j*942
        back = key.startswith("R")
        d.rounded_rectangle((x,160,x+931,990),12,CARD)
        label(d,(x+16,195),NAMES[key],32,INK,True)
        note = ("Сзади   ·   19.11   /   BEI1" if back else "Спереди   ·   " +
                (f"05.10   /   01{key[1]}   /   BEI2" if s=="U2" else "Разметка 40.09"))
        label(d,(x+913,196),note,25,SUB,False,"rm")
        places[key] = (x+10,222)
        caution = False
        if back:
            warn = "I−" if key=="R100" else "V−"
            caution = s=="U2"
            desc = (f"{warn}   ·   Спорный контур   /   posterior_contour" if caution
                    else "Центры заданы по дуге на спине")
        elif s=="U1":
            caution = key=="T3"
            desc = "Исключена. Оба токовых контакта на срезе КТ" if caution else "Запись «Скорпиона» для этой схемы не установлена"
        else:
            desc = "Ручная реконструкция   ·   Вторая сборка в пробе — ТТРКГ"
        label(d,(x+15,961),desc,24,AMBER if caution else SUB,caution)
    label(d,(39,1041),"ТТРКГ 1×1   /   Сверху на руках, 100 мм   ·   Спереди",33,INK,True)
    label(d,(1930,1041),"ТТРКГ 1×1   /   Сверху   ·   Спина вверху, грудь внизу",33,INK,True)
    places.update(front=(110,1086),above=(1990,1086))
    for key,xy in places.items():
        sheet.paste(tiles[key],xy)
    label(d,(40,2089),"Пунктир — границы КТ. Фиолетовым показаны искусственные продолжения рук. На них отмечены центры после реконструкции.",29,"#cfbaf8")
    tickets = "19.11   /   BEI2 с правой задней сборкой" + ("     ·     05.10   /   BEI1 с ТЕПС" if s=="U2" else "")
    label(d,(3755,2089),tickets,28,SUB,False,"rm")
    label(d,(40,2162),"Площадки на поверхности сетки",38,INK,True)
    label(d,(830,2162),"Белый крест — проекция на сетку. Тёмная точка — центр площади. В каждой паре сохранены плоскость и масштаб L0.",29,SUB)
    d.line((3595,2162,3730,2162),INK,4)
    for x in (3595,3730):
        d.line((x,2153,x,2171),INK,3)
    label(d,(3663,2129),"5 мм",22,INK,True,"mm")
    for j,code in enumerate(ex.CODES):
        x = 28+j*750
        label(d,(x+7,2231),NAMES[code],31,INK,True)
        if code not in codes(s):
            label(d,(x+7,2390),"ТЕПС-3 исключена",35,AMBER,True)
            for i,t in enumerate(("I+ и I− лежат у верхней границы КТ.",
                                  "Над срезом поверхность кожи неизвестна.",
                                  "Исходные центры видны на верхнем листе.",
                                  "Площадки на срезе не создавались.")):
                label(d,(x+7,2470+56*i),t,27,SUB)
            continue
        for k,role in enumerate(ex.ROLES,1):
            y = 2275+(k-1)*238
            d.rounded_rectangle((x,y,x+732,y+226),12,CARD)
            key = f"{code}_{k}"
            color = COLORS[k-1]
            label(d,(x+16,y+33),role,29,color,True)
            comparison = [0,*levels] if len(levels)==1 and levels[0] else levels
            for side,n in enumerate(comparison):
                contacts,lookup,_ = data[n]
                row = lookup[code,role]
                cx = x+132+side*191
                label(d,(cx,y+24),f"L{n}   ·   {row['nodes']} узл.",20,SUB,False,"mm")
                plot_disk(d,(cx,y+128),contacts[key],base[key],color)
            warn = abs(row["gap_mm"] or 0.)>1e-5
            for line,(name,field,units) in enumerate((
                    ("Площадь","area_mm2","мм²"),("До проекции","raw_projection_mm","мм"),
                    ("Смещение","offset_mm","мм"),("Перенос","transfer_mm","мм"))):
                yy = y+36+51*line
                label(d,(x+419,yy),name,21,AMBER if warn else SUB)
                txt = f"{row[field]:.3f} {units}".replace(".",",")
                require(all(round(data[n][1][code,role][field],3)==round(row[field],3) for n in comparison),
                        "different displayed metrics")
                label(d,(x+717,yy),txt,23,INK,True,"rm")
    label(d,(40,3268),"До проекции — расстояние от метки до сетки. Смещение — от проекции до центра площади. Перенос — от метки до центра площади. Для рук отсчёт ведётся после реконструкции.",28,INK)
    note = ("У2   /   Спорный участок I− у 100 мм и V− у 200 мм. Первое пересечение со спины на 0,456 мм кзади от ближайшей точки. Проекция сохранена."
            if s=="U2" else "У1   /   ТЕПС-4 воспроизведена по разметке. Контакты ТЕПС-3 не входят в расчётный набор.")
    label(d,(40,3335),note,28,AMBER,True)
    label(d,(40,3403),"Масштаб исходной КТ — 2 пикселя на мм. Грудь и спину одновременно не записывали. Отклонение от положения на коже при записи неизвестно.",28,SUB)
    buf = io.BytesIO()
    sheet.save(buf,format="PNG")
    content = buf.getvalue()
    tag = s+"".join(f"_L{n}" for n in levels)
    path = OUT/(tag+".png")
    with Image.open(io.BytesIO(content)) as back:
        for key,(x,y) in places.items():
            w,h = tiles[key].size
            require(back.crop((x,y,x+w,y+h)).tobytes()==tiles[key].tobytes(), "CT pixel change")
        if preview:
            back.thumbnail((1580,1500))
            back.save(OUT/(tag+"_preview.png"))
            return
    write(path,content)
    write(path.with_suffix(".json"),encode(dict(subject=s,levels=levels,status=STATUS,
          ct_manifest=ex.ARCHIVE,png=digest(content),source={f"L{k}":data[k][2] for k in sorted(data)},
          boxes=places,scale_px_per_mm=SCALE)))
    print(path.name,digest(content),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject",choices=tuple(SAVED))
    parser.add_argument("--level",type=int,choices=(0,1,2))
    parser.add_argument("--preview",action="store_true")
    args = parser.parse_args()
    for subject in ([args.subject] if args.subject else SAVED):
        draw(subject, [args.level] if args.level is not None else [1,2], args.preview)
