"""Private CT projections, source sections, archived pads and geometry scenarios."""
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import numpy as np

from sources import require
from prepare_view import (front, label, COLORS, LABELS, INK, PAPER, CARD, SUB,
                          BLUE, PINK, LUNG, AMBER)
from scenarios import BONE_MM

FAT, BONE, JOIN, EDGE, SYN = "#ffb27b", "#bbd7ff", "#d4adff", "#ecf4ff", "#42566e"
BLACK = "#08111a"
SIDE = {"R": "Правая рука", "L": "Левая рука"}


def dec(v, digits=1):
    return "—" if v is None else f"{v:.{digits}f}".replace(".", ",")


def mm(n):
    return dec(n, 2)+" мм"


def header(d, title, note, h):
    img = Image.new("RGB", (1920, h), PAPER)
    draw = ImageDraw.Draw(img)
    label(draw, (42, 48), "У"+d.code[-1]+"    /    "+title, 39, INK, True)
    label(draw, (44, 104), note, 24, SUB)
    label(draw, (1874, 48), "ЭС2.1    ·    15.12.2026", 25, SUB, True, "rm")
    return img, draw


def legend(draw, y, items):
    for x, color, text in items:
        draw.ellipse((x-8, y-8, x+8, y+8), fill=color)
        label(draw, (x+17, y-1), text, 23, INK)


def dot(draw, u, v, j):
    color = COLORS[j]
    dx = -41 if j in (0, 1) else 41
    draw.line((u, v, u+dx, v-41), color, 3)
    draw.rounded_rectangle((u+dx-28, v-61, u+dx+28, v-21), 9, BLACK, color, 2)
    label(draw, (u+dx, v-43), LABELS[j], 24, color, True, "mm")
    draw.ellipse((u-11, v-11, u+11, v+11), color, BLACK, 3)
    draw.ellipse((u-3, v-3, u+3, v+3), BLACK)


def projection(d, top):
    if not top:
        def masks(k):
            return d.mask(k) & d.valid[:, :, None]
        return front(d.ct, masks, d.spacing)
    area = d.body & d.valid[:, :, None]
    grey = np.where(area, np.clip(d.ct, 0, 900), 0).max(2).astype(float)
    white = 48+138*(grey/900)**.68
    rgb = white[:, :, None]*np.array([.92, 1., 1.05])
    rgb[~area.any(2)] = [8, 17, 26]
    for part, color in (("lung", [41, 179, 164]), ("heart", [245, 98, 105])):
        organ = d.mask(part).any(2)
        rgb[organ] = .7*rgb[organ]+.3*np.array(color)
        rgb[organ & ~ndi.binary_erosion(organ)] = np.array(color)+10
    rgb[d.valid & ~ndi.binary_erosion(d.valid)] = [243, 246, 254]
    out = Image.fromarray(rgb.transpose(1, 0, 2)[::-1].clip(0, 255).astype("uint8"))
    return out.resize(tuple(np.rint(2*(d.hi-d.lo)[:2]).astype(int)))


def overview(d, folder):
    img, draw = header(d, "Граница КТ и продолжения рук",
        "Глубокий вдох    ·    ТТРКГ 1×1 сверху, 100 мм    ·    Расчётное размещение электродных сборок", 2150)
    legend(draw, 162, [(52, AMBER, "I  ток"), (215, BLUE, "V  напряжение"),
            (460, PINK, "сердце"), (635, LUNG, "лёгкие"), (798, EDGE, "поле КТ"),
            (981, JOIN, "стык цилиндра"), (1250, SYN, "продолжения рук вне КТ — допущение")])
    for top, y0, height, caption in [(False, 206, 794, "Вид спереди"),
                                     (True, 1018, 990, "Вид сверху  ·  спина вверху, грудь внизу")]:
        draw.rounded_rectangle((29, y0, 1891, y0+height), 20, BLACK)
        label(draw, (56, y0+34), "П   правая", 23, SUB, True)
        label(draw, (1864, y0+34), "Л   левая", 23, SUB, True, "rm")
        label(draw, (960, y0+33), caption, 25, INK, True, "mm")
        proj = projection(d, top)
        x0 = round(960+2*d.lo[0])
        y1 = y0+78 if not top else y0+round(70+(900-proj.height)/2)
        img.paste(proj, (x0, y1))
        axis = 1 if top else 2
        mapping = lambda v: round(y1+2*(d.hi[axis]-v))
        require(y1-y0 >= 65 and mapping(d.hi[axis]) < mapping(d.lo[axis]), "projection orientation")
        fx = lambda x: round(960+x*2)
        for a in d.arms:
            coord = a.yz[0 if top else 1]
            middle = mapping(coord)
            v1, v2 = sorted((mapping(coord+a.r), mapping(coord-a.r)))
            cut, join, end = fx(a.cut), fx(a.join), fx(a.cut+a.sign*180)
            lo, hi = sorted((cut, end))
            draw.rectangle((lo, v1, hi, v2), fill="#26394c", outline=SYN, width=3)
            for x in range(lo, hi-30, 18):
                draw.line((x, v2-4, x+25, v1+4), "#354d63", 1)
            for v in (v1, v2):
                draw.line((cut, v, join, v), JOIN, 2)
            draw.line((join, v1-8, join, v2+8), JOIN, 4)
            draw.line((cut, v1-8, cut, v2+8), EDGE, 3)
            for p in a.pads:
                dot(draw, fx(p.p[0]), mapping(p.p[1 if top else 2]), p.pos)
            if not top:
                label(draw, ((lo+hi)//2, middle-8), "Искусственная часть", 21, INK, True, "mm")
                label(draw, ((lo+hi)//2, middle+25), "длина от среза 180 мм", 20, SUB, False, "mm")
            anchor = "lm" if a.side == "R" else "rm"
            corner = 60 if a.side == "R" else 1860
            note = ("Стык на "+mm(abs(a.cut-a.join))+" внутрь" if not top
                    else "Площадь I / V    "+" / ".join(dec(p.qc["actual_area_mm2"], 3)
                         for p in a.pads)+" мм²")
            label(draw, (corner, y0+height-78), note, 22, INK, True, anchor)
            pair = np.linalg.norm(a.pads[0].p-a.pads[1].p)
            label(draw, (corner, y0+height-41), "Расстояние I–V    "+dec(pair, 4)+" мм", 21, SUB, False, anchor)
        draw.line((92, y0+height-147, 292, y0+height-147), EDGE, 4)
        label(draw, (192, y0+height-170), "100 мм", 20, SUB, False, "mm")
    label(draw, (44, 2050), "На виде сверху дуга показывает край реконструкции. Белые прямые у рук обозначают срез модели.", 24, INK)
    label(draw, (44, 2095), "Метки показывают центры на поверхности. Размер меток условный. Координаты на человеке не измерены.", 23, SUB)
    img.save(folder/"arms_top.png")


def section_img(d, a, i, unmarked=False):
    # 160 mm field centred on the fitted cylinder axis; source CT in grayscale.
    t = (np.arange(416)+.5)/2.6-80
    y, z = [np.rint((offset-axis[0])/(axis[1]-axis[0])).astype(int)
            for offset, axis in zip((t, -t), a.yz_axes)]
    inside = ((0 <= y)[None, :] & (y < d.ct.shape[1])[None, :] &
              (0 <= z)[:, None] & (z < d.ct.shape[2])[:, None])
    y = y.clip(0, d.ct.shape[1]-1)
    z = z.clip(0, d.ct.shape[2]-1)
    valid = inside & d.valid[i, y][None, :]
    def plane(mask):
        return mask[i, y[None, :], z[:, None]]
    val = ((plane(d.ct).astype(float)+380)/1220).clip(0, 1)
    rgb = (18+197*val[:, :, None])*np.ones(3)
    for m, c in (() if unmarked else ((d.subcut, [255, 171, 100]), (a.humerus, [141, 196, 255]))):
        area = plane(m) & plane(d.initial)
        rgb[area] = .44*rgb[area]+.56*np.array(c)
        rgb[area & ~ndi.binary_erosion(area)] = c
    rgb[~valid] = [14, 23, 35]
    rgb[~valid & ((np.indices(valid.shape).sum(0) % 17) < 2)] = [42, 56, 70]
    rgb[valid & ~ndi.binary_erosion(valid)] = [228, 238, 253]
    img = Image.fromarray(rgb.clip(0, 255).astype("uint8"))
    if unmarked:
        return img
    draw = ImageDraw.Draw(img)
    r = a.r*2.6
    draw.ellipse((208-r, 208-r, 208+r, 208+r), outline=JOIN, width=3)
    draw.line((200, 208, 216, 208), INK, 2)
    draw.line((208, 200, 208, 216), INK, 2)
    return img


def detail(d, folder):
    img, draw = header(d, "Сечения плеч по исходной КТ",
            "Сагиттальная плоскость    ·    передняя поверхность слева, голова вверху    ·    каждое окно 160 × 160 мм", 1630)
    legend(draw, 162, [(56, BONE, "плечевая кость"), (353, FAT, "подкожный жир"),
                 (681, JOIN, "сечение цилиндра модели"), (1133, SUB, "штриховка — КТ недоступна")])
    cols = (("edge", "Край тома"), ("join", "Стык на исходной КТ"), ("full_disk", "Первый полный круг"),
            ("first_free_bone", "Плечевая кость"))
    for j, a in enumerate(d.arms):
        top = 208+j*632
        label(draw, (48, top+15), SIDE[a.side]+"    /    расстояния от среза модели вдоль оси руки", 25, INK, True)
        for k, (tag, name) in enumerate(cols):
            x, y = 34+k*468, top+50
            draw.rounded_rectangle((x, y, x+448, y+560), 16, CARD)
            label(draw, (x+16, y+26), name, 23, INK, True)
            if tag not in a.chosen:
                label(draw, (x+16, y+230), "Критерий не выполнен", 22, SUB)
                continue
            row, = [v for v in a.slices if v["section"] == tag]
            img.paste(section_img(d, a, a.chosen[tag], tag == "join"), (x+16, y+54))
            label(draw, (x+15, y+495), "Внутрь от среза    "+mm(row["inward_cut_mm"]), 21, SUB)
            label(draw, (x+15, y+532), "Тело в круге    "+dec(row["disk_in_body_pct"])+" %", 22, INK)
    label(draw, (42, 1510), "Круг полностью внутри маски тела не гарантирует, что в поле зрения попало всё плечо.", 24, INK)
    label(draw, (42, 1554), "В последнем столбце показано первое сечение, где маска плечевой кости не касается границы поля.", 23, SUB)
    img.save(folder/"sections.png")


def transfer(d, folder):
    img, draw = header(d, "ТТРКГ 1×1    /    перенос центров и площадок",
        "Вид сверху    ·    спина вверху, грудь внизу    ·    координаты LPS, мм    ·    условные точки на продолжении рук", 1460)
    legend(draw, 162, [(56, SUB, "исходный каталог"), (434, JOIN, "реконструкция"), (755, AMBER, "I  на поверхности"),
                (1122, BLUE, "V  на поверхности"), (1492, INK, "контур площадки")])
    pts = sorted((p for a in d.arms for p in a.pads), key=lambda p:p.pos)
    for k, p in enumerate(pts):
        x, y = 32+(k%2)*938, 205+(k//2)*455
        col = COLORS[k]
        draw.rounded_rectangle((x, y, x+918, y+438), 18, CARD)
        label(draw, (x+22, y+36), LABELS[k]+"    ·    "+SIDE["R" if k<2 else "L"], 27, col, True)
        chart = Image.new("RGB", (340, 340), BLACK)
        dc = ImageDraw.Draw(chart)
        def xy(pt):
            return tuple(np.rint(170+(pt[:2]-p.p[:2])*[30, -30]).astype(int))
        for tri in d.xyz[p.faces]:
            dc.polygon([xy(t) for t in tri], fill="#39556c", outline="#698393")
        edges = np.sort(np.concatenate([p.faces[:, [0, 1]], p.faces[:, [1, 2]], p.faces[:, [2, 0]]]), 1)
        edges, counts = np.unique(edges, axis=0, return_counts=True)
        for ids in edges[counts == 1]:
            dc.line([xy(t) for t in d.xyz[ids]], INK, 2)
        dc.line([xy(p.first), xy(p.raw)], SUB, 2)
        for point, tint, rad in [(p.first, SUB, 7), (p.raw, JOIN, 11), (p.p, col, 5)]:
            u, v = xy(point)
            dc.ellipse((u-rad, v-rad, u+rad, v+rad), fill=tint if rad != 11 else None,
                       outline=tint, width=3)
        dc.line((18, 308, 78, 308), INK, 3)
        label(dc, (90, 306), "2 мм", 18, SUB)
        img.paste(chart, (x+22, y+72))
        for j, (name, p0, tint) in enumerate([("Каталог", p.first, SUB),
                    ("Реконструкция", p.raw, JOIN), ("Поверхность", p.p, col)]):
            label(draw, (x+386, y+75+45*j), name, 19, tint)
            label(draw, (x+894, y+75+45*j), "    ".join(dec(z, 3) for z in p0), 20, tint, False, "rm")
        for j, (name, v) in enumerate([("Каталог → реконструкция", dec(np.linalg.norm(p.first-p.raw), 3)+" мм"),
                ("Реконструкция → поверхность", dec(np.linalg.norm(p.raw-p.p), 3)+" мм"),
                ("Центр → центр площади", dec(p.qc["centroid_offset_mm"], 3)+" мм"),
                ("Площадь на поверхности", dec(p.qc["actual_area_mm2"], 3)+" мм²")]):
            label(draw, (x+386, y+227+j*49), name, 21, INK)
            label(draw, (x+894, y+227+j*49), v, 21, INK, True, "rm")
    label(draw, (42, 1151), "Отдельный опыт    /    перенос с поверхностью на 0,25 мм вниз", 28, INK, True)
    label(draw, (42, 1206), "Здесь изменяется только координата Z. Проекции сверху совпадают. Числа ниже относятся к разным вариантам.", 23, SUB)
    for p in pts:
        x = round(960+2*p.p[0])
        col = COLORS[p.pos]
        label(draw, (x, 1264), LABELS[p.pos], 25, col, True, "mm")
        label(draw, (x, 1316), dec(p.p[2], 3)+" → "+dec(p.p[2]-.25, 3)+" мм", 18, INK, False, "mm")
    label(draw, (42, 1395), "Перенос и площадь относятся к модели. Положение и площадь контакта на человеке неизвестны.", 23, SUB)
    img.save(folder/"contacts.png")


def scenarios(d, folder):
    img, draw = header(d, "Состав продолжений рук    /    расчётные допущения",
            "Поперечный разрез в 70 мм от среза модели    ·    альтернативы показаны раздельно    ·    одна опорная форма", 1720)
    legend(draw, 161, [(56, BONE, "кость"), (220, FAT, "слой жира"),
            (488, "#8296a8", "мягкие ткани без отдельно выделенной жировой ткани"),
            (1280, JOIN, "однородная смесь")])
    for row, a in enumerate(d.arms):
        y = 212+row*430
        label(draw, (50, y+13), SIDE[a.side], 25, INK, True)
        with np.load(folder/a.side/"reference.npz") as f:
            e = d.elements[f["ids"]]
            r = np.zeros(len(d.xyz))
            r[f["vertices"]] = f["r_mm"]
        with np.load(folder/a.side/"reference_change.npz") as f:
            level = float(f["threshold_mm"])
            vol = f["volume_ml"]
            bv, fv = vol @ f["bone"], vol @ f["fat"]
        # Intersect the actual tetrahedra and interpolate the same material
        # coordinate as in volume integration. No synthetic CT intensities.
        u = a.sign*(d.xyz[:, 0]-a.cut)-70
        cells = e[(u[e].min(1) < 0) & (u[e].max(1) >= 0)]
        pos = d.xyz[cells, 1:]-a.yz
        coords = np.swapaxes(np.concatenate([pos, np.ones((*pos.shape[:2], 1))], 2), 1, 2)
        m = np.concatenate([coords, u[cells, None].transpose(0, 2, 1)], 1)
        inv = np.linalg.inv(m)
        size = 300
        scalar = np.full((size, size), np.nan)
        for i, t in enumerate(pos):
            low, high = (t.min(0)*2.4+150).astype(int), (t.max(0)*2.4+151).astype(int)
            lo, hi = np.maximum(0, low), np.minimum(300, high)
            ix, iz = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]].reshape(2, -1)
            weights = inv[i] @ np.stack([(ix-150)/2.4, (iz-150)/2.4, np.ones(len(ix)), np.zeros(len(ix))])
            keep = (weights >= -1e-8).all(0)
            scalar[iz[keep], ix[keep]] = r[cells[i]] @ weights[:, keep]
        require(np.isfinite(scalar).sum() > 61000, "empty material section")
        for k, name in enumerate(("Однородный", "Смесь 10 %", "Кость", "Слой жира 10 %", "Кость и слой")):
            x = 30+k*374
            draw.rounded_rectangle((x, y+47, x+360, y+422), 15, CARD)
            label(draw, (x+180, y+73), name, 23, INK, True, "mm")
            rgb = np.zeros((*scalar.shape, 3), dtype=np.uint8)
            rgb[:] = [19, 36, 51]
            rgb[np.isfinite(scalar)] = [212, 173, 255] if k == 1 else [130, 150, 168]
            if k in (2, 4):
                rgb[scalar < BONE_MM] = [187, 215, 255]
            if k in (3, 4):
                rgb[scalar >= level] = [255, 178, 123]
            img.paste(Image.fromarray(rgb[::-1]), (x+30, y+90))
            value = (f"Всего {dec(vol.sum())} мл" if k == 0 else
                     f"Кость {dec(bv)} мл" if k == 2 else
                     f"Жир {dec(fv)} мл" if k in (1, 3) else f"Кость и жир {dec(bv+fv)} мл")
            label(draw, (x+180, y+399), value, 20, SUB, False, "mm")
    label(draw, (48, 1111), "Варианты формы    /    отклонение от наружного контура, мм", 26, INK, True)
    for row, a in enumerate(d.arms):
        base = 1250+row*245
        label(draw, (48, base-49), SIDE[a.side], 23, INK, True)
        with np.load(folder/a.side/"reference.npz") as f:
            ids = f["vertices"]
        support = np.intersect1d(ids, np.unique(d.boundary))
        u = a.sign*(d.xyz[support, 0]-a.cut)
        r0 = np.linalg.norm(d.xyz[support, 1:]-a.yz, axis=1)
        for k, (tag, name) in enumerate([("oval", "Овал"), ("radius", "Радиус"), ("taper", "Сужение"),
                                        ("longer", "Длина"), ("junction", "Стык"), ("shift", "Перенос")]):
            x = 270+k*269
            draw.rounded_rectangle((x, base-94, x+254, base+122), 14, CARD)
            label(draw, (x+127, base-69), name, 22, INK, True, "mm")
            with np.load(folder/a.side/(tag+"_change.npz")) as f:
                pts = d.xyz.copy()
                pts[f["nodes"]] = f["xyz_mm"]
            diff = (np.abs(pts[support, 0]-d.xyz[support, 0]) if tag == "longer"
                    else np.linalg.norm(pts[support, 1:]-a.yz, axis=1)-r0)
            amp = np.abs(diff).max()
            require(amp > 0, "missing contour change")
            for boundary, tint in ((20, BLUE), (120, AMBER)):
                ix = x+14+boundary*1.25
                draw.line((ix, base-44, ix, base+68), tint, 1)
            draw.line((x+14, base+12, x+239, base+12), SUB, 1)
            for i, v in zip(u, diff):
                draw.point((x+14+i*1.25, base+12-55*v/amp), INK)
            label(draw, (x+127, base+94), "до "+dec(amp, 3)+" мм", 20, SUB, False, "mm")
    label(draw, (45, 1651), "По горизонтали 0–180 мм от среза. Показаны радиальные отклонения, для длины — осевые. У каждого графика свой масштаб.", 22, SUB)
    label(draw, (45, 1688), "Вертикальные линии соответствуют уровням V и I. Объёмы относятся к продолжению целиком. Полного сечения руки на КТ нет.", 22, SUB)
    img.save(folder/"scenarios.png")


def axial(d, folder):
    img, draw = header(d, "Ближайшие аксиальные срезы к центрам ТТРКГ",
                       "Правая сторона участника слева    ·    передняя поверхность вверху    ·    четыре среза одной схемы", 1370)
    legend(draw, 161, [(50, AMBER, "I  ток"), (220, BLUE, "V  напряжение"), (512, EDGE, "граница поля КТ"),
                      (875, SYN, "модельный срез руки — допущение")])
    for k, pad in enumerate(sorted((p for a in d.arms for p in a.pads), key=lambda p:p.pos)):
        x, y = 31+k%2*936, 202+k//2*521
        draw.rounded_rectangle((x, y, x+922, y+508), 15, BLACK)
        i = int(np.argmin(np.abs(d.axes[2]-pad.p[2])))
        z = d.axes[2][i]
        grey = np.clip((d.ct[:, :, i].astype(float)+950)*.162, 0, 255)
        rgb = np.repeat(grey[:, :, None], 3, 2).astype("uint8")
        rgb[~d.valid] = [8, 17, 26]
        rgb[d.valid & ~ndi.binary_erosion(d.valid)] = [235, 243, 254]
        origin = np.array([x+461, y+278])
        image = Image.fromarray(rgb.transpose(1, 0, 2))
        img.paste(image.resize(tuple(np.rint(d.hi[:2]-d.lo[:2]).astype(int))),
                  tuple(np.rint(origin+d.lo[:2]).astype(int)))
        for a in d.arms:
            half = np.sqrt(max(0., a.r**2-(pad.p[2]-a.yz[1])**2))
            u, v = origin+[a.cut, a.yz[0]]
            if half > 0:
                l, h = sorted([u, u+a.sign*180])
                draw.rectangle((l, v-half, h, v+half), fill=SYN)
        dot(draw, *np.rint(origin+pad.p[:2]).astype(int), k)
        label(draw, (x+21, y+27), LABELS[k]+"   ·   Z центра "+dec(pad.p[2], 3)+" мм", 21, COLORS[k], True)
        label(draw, (x+897, y+27), "Z среза "+dec(z, 3)+" мм", 21, SUB, False, "rm")
        label(draw, (x+22, y+475), "П", 22, SUB, True)
        label(draw, (x+900, y+475), "Л", 22, SUB, True, "rm")
    label(draw, (42, 1285), "Центр спроецирован на плоскость ближайшего среза. Все четыре точки находятся за границей поля КТ.", 23, INK)
    label(draw, (42, 1328), "У верхнего края контакт может оказаться выше плоскости последнего среза цилиндра.", 22, SUB)
    img.save(folder/"axial.png")


def sheet(d, folder):
    overview(d, folder)
    detail(d, folder)
    transfer(d, folder)
    scenarios(d, folder)
    axial(d, folder)
