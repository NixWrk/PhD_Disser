"""Проекции исходной КТ У2 и номинальной схемы из 20.20. Только для локального просмотра."""
import io
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from evidence import HERE, PRIVATE, ROOT, X, archived_scene, array, book, check, obj, plot, sha, single

sys.path.insert(0, str(HERE.parent / "geometry"))
from prepare_view import source_arrays, front, nib, label, COLORS, LABELS, INK, PAPER, CARD, SUB, LUNG, PINK

SCALE = 2
GREY = "#a9bace"
EDGE = "#b5abdd"


def make():
    old = archived_scene()
    check(old["centres_sha256"] == "286052b33383a9e49d2d0343147aa4fe0848d803d5000eadf5c9ebfca26ff151",
          "Изменились координаты или порядок контактов 20.20")
    pts = np.array(old["centres_mm"])
    t = plot(obj(book("20.20")), 7)[0]
    xyz = np.column_stack([array(t[k]) for k in "xyz"])
    faces = np.column_stack([array(t[k]) for k in "ijk"])
    cfg = single(r for r in obj(ROOT / "configs/scorpion_canonical_stl.json")["subjects"]
                 if r["subject_alias"] == "georg")
    passport = ROOT / cfg["source_passport"]
    ct = X / "scorpion_georg_fem_20261008/segmentation/static_ct.nii.gz"
    check(sha(passport) == cfg["source_passport_sha256"] and sha(ct) == obj(passport)["ct_sha256"],
          "КТ У2 и паспорт")
    im = nib.load(ct)
    aff = np.diag([-1., -1., 1., 1.]) @ im.affine
    vox, mask, step, origin = source_arrays(dict(ct=im, affine=aff, subject="georg"))
    lo = origin - step / 2
    hi = lo + step * vox.shape
    check((pts[4:8] > lo).all() and (pts[4:8] < hi).all(), "Боковые точки вне поля КТ")
    sheet = Image.new("RGB", (2740, 1210), PAPER)
    draw = ImageDraw.Draw(sheet)
    label(draw, (60, 59), "У2   /   002      ТТРКГ 1×1 и боковая сборка 140 мм", 46, INK, True)
    label(draw, (2680, 58), "«Скорпион»   ·   100 кГц   ·   05.10.2026", 30, SUB, False, "rm")
    label(draw, (60, 122), "Индивидуальная КТ на глубоком вдохе. Центры из сцены 20.20. Фактическое положение при записи неизвестно.", 31)
    top = 260
    for axis, cx, width, title, left, right in [
        (0, 900, 1720, "Спереди", "Право У2", "Лево У2"),
        (1, 2240, 920, "Справа", "Перед", "Спина")
    ]:
        draw.rounded_rectangle((cx-width//2, 175, cx+width//2, 990), 18, fill=CARD)
        label(draw, (cx, 215), title, 30, INK, True, "mm")
        label(draw, (cx-width//2+34, 215), left, 25, SUB)
        label(draw, (cx+width//2-34, 215), right, 25, SUB, False, "rm")
        def xy(p):
            return (round(cx+SCALE*p[axis]), round(top+SCALE*(hi[2]-p[2])))
        if axis == 0:
            plane = front(vox, mask, step)
        else:
            plane = front(vox.swapaxes(0, 1), lambda name: mask(name).swapaxes(0, 1), step[[1, 0, 2]])
        check(plane.width == round((hi[axis]-lo[axis])*SCALE) and plane.height == round((hi[2]-lo[2])*SCALE),
              "Масштаб")
        sheet.paste(plane, (round(cx+lo[axis]*SCALE), top))
        if axis == 0:
            # Силуэт с продолжениями вычислен по всем треугольникам сохранённой сцены.
            canvas = Image.new("1", sheet.size)
            dc = ImageDraw.Draw(canvas)
            projected = [xy(p) for p in xyz]
            for i, j, k in faces:
                dc.polygon([projected[i], projected[j], projected[k]], fill=1)
            raw = np.asarray(canvas, bool)
            x = np.arange(sheet.width)[None, :]
            outer = (x < cx + lo[0]*SCALE) | (x > cx + hi[0]*SCALE)
            edge = (ndi.binary_dilation(raw, iterations=2) & ~ndi.binary_erosion(raw)) & outer
            sheet.paste(EDGE, mask=Image.fromarray(edge), box=(0, 0, *sheet.size))
            for sign in (-1, 1):
                label(draw, (cx+sign*636, 635), "Продолжение руки", 24, EDGE, False, "mm")
                label(draw, (cx+sign*636, 676), "вне поля КТ", 23, EDGE, False, "mm")
            for x0, y0 in {xy(p) for p in pts[8:]}:
                draw.ellipse((x0-10, y0-10, x0+10, y0+10), outline=GREY, width=4)
            for x0, y0 in {xy(p) for p in pts[8:] if sum(xy(q)==xy(p) for q in pts[8:]) > 1}:
                label(draw, (x0 + (22 if x0>cx else -22), y0), "×2", 22, GREY, True, "lm" if x0>cx else "rm")
        for i in range(0 if axis == 0 else 4, 8):
            x0, y0 = xy(pts[i])
            tone = COLORS[i%4]
            dx, dy = (66 if axis else -79, 0)
            if i < 4:
                dx, dy = (50 if i<2 else -50, 62)
            elif i == 7 and axis == 0:
                dx, dy = -119, -49
            x1, y1 = x0+dx, y0+dy
            draw.line((x0,y0,x1,y1), fill=tone, width=3)
            draw.ellipse((x0-11,y0-11,x0+11,y0+11), fill=tone, outline=PAPER, width=3)
            draw.rounded_rectangle((x1-35,y1-22,x1+35,y1+22), 9, fill=PAPER)
            label(draw, (x1,y1), LABELS[i%4], 29, tone, True, "mm")
        draw.line((cx+width//2-175,925,cx+width//2-75,925), fill=INK, width=4)
        label(draw, (cx+width//2-125,953), "50 мм", 21, INK, False, "mm")
    for x, text, color in [(60,"I+, I−   токовые",COLORS[0]),(370,"V+, V−   измерительные",COLORS[1]),
                           (840,"Лёгкие",LUNG),(1020,"Сердце",PINK),(1230,"○   8 неподключённых площадок рук, ×2 при совпадении проекций",GREY)]:
        label(draw, (x,1037), text, 28, color, True)
    label(draw, (60,1100), "BEI1 — руки. BEI2 — правая сторона грудной клетки. На виде справа показаны только контакты BEI2. Диаметр маркеров условный.", 28)
    label(draw, (60,1153), "Координаты не перемещены. Для повтора 33.25 нужна сверка всех 16 точек с исходным планом пары и проверка граней на каждой сетке.", 28, SUB)
    return sheet


if __name__ == "__main__":
    result = make()
    out = PRIVATE / "002.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = io.BytesIO()
    result.save(data, format="PNG")
    if not out.exists():
        with out.open("xb") as file:
            file.write(data.getvalue())
    check(data.getvalue() == out.read_bytes(), "Расхождение с сохранённым листом")
    print(out, sha(out))
