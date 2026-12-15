"""Individual CT sheets and orthogonal arm views. Does not export clinical data."""
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from sheets import (AMBER, BLUE, COLORS, INK, LABELS, LUNG, OUT, PAPER, PINK, PRIVATE,
                    SIZES, SUB, label, legend, require, save, tile, view)
import show_contacts


def series(r, prefix):
    chest = prefix == "T"
    right = prefix == "R"
    codes = [prefix + str(i) for i in (range(2, 8) if chest else SIZES)]
    columns = len(codes)//2
    who = r["who"]
    img = Image.new("RGB", (50 + columns*942, 1812), PAPER)
    d = ImageDraw.Draw(img)
    title = ("Исходные ТЕПС-2…7" if chest else
             "Задние сборки " + ("справа" if right else "слева"))
    label(d, (30, 42), f"У{who[1]}   /   {title}", 40, INK, True)
    legend(d, img.width - 788, 46)
    note = ("Спереди, правая сторона слева" if chest else "Сзади, правая сторона справа")
    label(d, (32, 99), f"КТ на глубоком вдохе   ·   {note}   ·   В каждом поле отдельный вариант   ·   Метки центров увеличены", 25, SUB)
    for i, code in enumerate(codes):
        x, y = 25 + i%columns*942, 135 + i//columns*790
        d.rounded_rectangle((x, y, x+932, y+775), 14, view.CARD)
        tag = ("ТЕПС-" + code[1:]) if chest else code[1:] + " мм"
        label(d, (x+16, y+26), tag, 27, INK, True)
        if chest:
            desc = (f"05.10   ·   BEI2, проба 0{int(code[1:])+10}" if who == "U2"
                    else "I+ и I− на срезе КТ. Схема исключена" if code == "T3" else "Разметка 40.09")
        else:
            desc = ("19.11   ·   BEI1" if right else "19.11   ·   BEI2 в двусторонней пробе")
            if code[1:] == "60":
                desc += "   ·   пульсовая пара непригодна"
        warn = code[1:] == "60" or (code == "T3" and who == "U1")
        label(d, (x+913, y+26), desc, 23, AMBER if warn else SUB, False, "rm")
        img.paste(tile(r, code, not chest), (x+10, y+52))
    if chest:
        text = ("У1   ·   Запись ТЕПС на «Скорпионе» не установлена. Кольцами отмечены две спорные точки ТЕПС-3."
                if who == "U1" else "У2   ·   Ручная реконструкция. В каждой из шести проб одновременно записывали ТТРКГ 1×1 на BEI1.")
    elif right:
        text = "BEI1 справа. Одновременно на BEI2 записывали ТТРКГ либо левое заднее отведение. Сидя и лёжа проводили отдельные пробы."
    else:
        text = "BEI2 слева. Одновременно на BEI1 записывали правое заднее отведение. Сидя при всех размерах" + (
            ", также лёжа при 100 мм." if who == "U2" else ".")
    label(d, (30, 1736), text, 24, INK)
    note = ("Исходные центры без смещения. Направление нумерации полюсов сохранено." if chest else
            "Центры заданы по линии КТ. Номинал в модели равен длине дуги между I+ и I−. Привязка к коже при записи неизвестна.")
    label(d, (30, 1780), note, 24, SUB)
    save(img, who + "_" + {"T":"TEPS", "R":"right", "L":"left"}[prefix] + ".png")


def arm_panel(r, above):
    axis = 1 if above else 2
    lo, hi = r["lo"], r["hi"]
    if above:
        # Positive Y (back) up and positive X (anatomical left) to screen right.
        def orient(a):
            return a.transpose(0, 2, 1)[:, ::-1, :]
        plane = view.front(orient(r["ct_data"]), lambda k:orient(r["mask"](k)), r["step"][[0, 2, 1]])
    else:
        plane = r["planes"][0]
    upper = hi[axis] + (480-plane.height/2)/2
    def screen(points):
        return np.rint(np.c_[850+2*points[:, 0], 2*(upper-points[:, axis])]).astype(np.int32)
    img = Image.new("RGB", (1700, 960), "#08111a")
    x0 = round(850+lo[0]*2)
    x1 = x0+plane.width
    img.paste(plane, (x0, (960-plane.height)//2))
    # Rasterise triangles of the actual boundary only outside the CT field.
    boundary = r["boundary"]
    q = screen(boundary.points)[boundary.faces.reshape(-1,4)[:,1:]]
    outside = (q[:,:,0].min(axis=1)<x0) | (q[:,:,0].max(axis=1)>=x1)
    fill = np.zeros((960, 1700), dtype=np.uint8)
    for tri in q[outside]:
        cv2.fillConvexPoly(fill, tri, 255)
    fill[:, x0:x1] = 0
    img.paste("#655482", (0,0,img.width,img.height), Image.fromarray(fill))
    d = ImageDraw.Draw(img)
    for x in (x0, x1):
        for v in range(10,955,22):
            d.line((x,v,x,v+12), SUB, 2)
    for x, side in ((36,"П"),(1664,"Л")):
        label(d, (x, 43), side, 32, INK, True, "mm")
    centre = r["points"]["A"].copy()
    centre[:, 2] = centre[:, axis]
    view.annotate(img, centre, (-425,425,upper-480,upper), LABELS, COLORS)
    for a,b in (centre[:2],centre[2:]):
        left,right = [round(850+2*p[0]) for p in (a,b)]
        yy = round(2*(upper-a[2]))+48
        d.line((left,yy,right,yy),INK,2)
        for u in (left,right):
            d.line((u,yy-7,u,yy+7),INK,2)
        label(d, ((left+right)//2, yy+23), "100 мм", 23, INK, True, "mm")
    y = 913
    label(d, (34, y), "Модель руки", 23, "#cfbaf8", True)
    label(d, (1664, y), "Модель руки", 23, "#cfbaf8", True, "rm")
    return img


def arms(r):
    who = r["who"]
    img = Image.new("RGB", (1760, 2320), PAPER)
    d = ImageDraw.Draw(img)
    label(d,(30,43), f"У{who[1]}   /   ТТРКГ 1×1 сверху на руках", 39, INK, True)
    legend(d, 988, 46)
    label(d,(32,100), "Глубокий вдох   ·   П и Л обозначают стороны участника. Пунктиром показаны боковые границы поля КТ.", 25, SUB)
    for i, title in enumerate(("Спереди", "Сверху   ·   спина вверху, грудь внизу")):
        y = 132+1030*i
        label(d, (31,y+23), title, 26, INK, True)
        img.paste(arm_panel(r, bool(i)), (30,y+52))
    label(d, (33,2223), "Фиолетовым показана проекция поверхности за полем КТ. Обе руки продолжены искусственно. Все четыре точки заданы на модели.", 24, INK)
    label(d, (33,2269), "Запись между руками   ·   19.11, BEI2 с правой задней сборкой" +
          ("   ·   05.10, BEI1 с ТЕПС, пробы 012–017" if who == "U2" else ""), 24, SUB)
    save(img, who+"_arms.png")


def tt_slice(r, item):
    a = np.array(item["raw"])
    step, origin, ct = r["step"], r["origin"], r["ct_data"]
    k = int(round((a[2]-origin[2])/step[2]))
    require(0 <= k < ct.shape[2], "no CT level for arm")
    z = origin[2]+k*step[2]
    arr = np.clip((ct[:,:,k].T.astype(float)+1000)*255/1450, 0, 255)
    w, h = np.rint(np.array(ct.shape[:2])*step[:2]*2).astype(int)
    img = Image.new("RGB", (1700,1040), "#08111a")
    x0, y0 = round(850+r["lo"][0]*2), (1040-h)//2
    img.paste(Image.fromarray(arr.astype(np.uint8)).resize((w,h)), (x0,y0))
    d = ImageDraw.Draw(img)
    cut = r["boundary"].slice(normal="z", origin=[0,0,z])
    pts = np.rint((cut.points[:,:2]-r["lo"][:2])*2+[x0,y0]).astype(int)
    lines = cut.lines.reshape(-1,3)
    require(np.all(lines[:,0]==2), "unexpected cross-section")
    for p,q in pts[lines[:,1:]]:
        if min(p[0],q[0]) < x0 or max(p[0],q[0]) >= x0+w:
            d.line([tuple(p),tuple(q)], "#cfbaf8", 4)
    for u in (x0,x0+w):
        d.line((u,y0,u,y0+h),SUB,2)
    u,v = np.rint((a[:2]-r["lo"][:2])*2+[x0,y0]).astype(int)
    tone = AMBER if item["role"][0]=="I" else BLUE
    d.ellipse((u-13,v-13,u+13,v+13),outline=tone,width=4)
    d.ellipse((u-4,v-4,u+4,v+4),fill=tone)
    label(d,(u,v-48),item["role"],37,tone,True,"mm")
    label(d,(38,40),"П",32,INK,True)
    label(d,(1660,40),"Л",32,INK,True,"rm")
    label(d,(850,39),f"Ближайший уровень КТ   ·   z = {z:.2f} мм".replace(".",","),30,INK,True,"mm")
    label(d,(850,992),"Метка вне поля КТ. Фиолетовый контур соответствует сечению добавленной руки.",31,"#cfbaf8",True,"mm")
    return img


def teps_patches(r):
    # Reuse the original drawing routine with an isolated output directory.
    who = r["who"]
    folder = who+"_L0"
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        dest = Path(work)/folder
        dest.mkdir()
        for filename in ("pads.json", "outlines.local.json"):
            shutil.copyfile(PRIVATE/"paired"/folder/filename, dest/filename)
        with patch.object(show_contacts, "WORK", Path(work)):
            show_contacts.draw(who, r["subject"])
        with Image.open(Path(work)/(who+"_contacts.png")) as tmp:
            img = tmp.crop((0, tmp.height-845, tmp.width, tmp.height))
        # The lower panel is a separate detail, not the previously shown CT image.
        save(img, who+"_TEPS_patches.png")
