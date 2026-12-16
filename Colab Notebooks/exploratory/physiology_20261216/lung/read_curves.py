"""Извлечение опубликованных ломаных из векторных PDF, рис. 3. Сырые МР-данные не требуются."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import fitz
import numpy as np
from volume import scale_check
from wieslander import extract as extract_w19

HERE = Path(__file__).resolve().parent
# Сверены индекс линии в PDF, число делений оси, нижняя отметка и шаг по вертикали.
PAPERS = {
    "U09": ("PMC2773236", 5, "8aee2841eba8356cf74c1f4515eab683a81e247783e939358bb578736ac2f2d8",
            ((14, 9, -100, 100), (176, 9, -100, 100), (408, 9, -200, 100), (499, 8, -10, 10))),
    "K13": ("PMC3850930", 4, "318a2aa61f2ddab0059892b0760084b7b25ef8ce1419190db5561240db4d5ec4",
            ((159, 6, -100, 100), (115, 7, -300, 100), (70, 7, -300, 100), (16, 7, -10, 10))),
}


def check(good, label):
    if not good:
        raise ValueError(label)


def trace(paths, index, nticks, bottom, step):
    ticks = [p["rect"] for p in paths[index-nticks:index]]
    y = np.array([t.y0 for t in ticks])
    check(all(t.width > 1 and t.height < 0.02 for t in ticks) and
          np.all(np.diff(y) < 0) and np.ptp(np.diff(y)) < 0.12, "Деления шкалы")
    segments = paths[index]["items"]
    check(len(segments) == 34 and all(a[0] == "l" for a in segments), "Структура линии")
    check(all(x[2] == z[1] for x, z in zip(segments, segments[1:])), "Разрыв линии")
    pts = [segments[0][1]] + [line[2] for line in segments]
    check(np.all(np.diff([p.x for p in pts]) > 0), "Порядок точек")
    return bottom + (np.array([p.y for p in pts])-y[0]) * (nticks-1)*step / (y[-1]-y[0])


def extract(key):
    pmc, page, digest, markers = PAPERS[key]
    file = HERE / "private" / (pmc + "-oa.pdf")
    check(hashlib.sha256(file.read_bytes()).hexdigest() == digest, "Не совпала редакция PDF")
    with fitz.open(file) as doc:
        p = doc[page-1]
        check("Figure 3" in " ".join(p.get_text().split()), "Не та страница")
        paths = p.get_drawings()
    return np.array([trace(paths, *axis) for axis in markers])


def metrics(key, data):
    check(data.shape == (4, 35) and np.isfinite(data).all(), "Неполная кривая")
    a, v, c, d = data
    error = np.max(np.abs(a-v-c))
    check(error < 1., "Приток минус отток не воспроизводит панель C")
    return dict(source=key, n=len(c), max_abs_ABC_ml_s=error,
                max_arterial_frame=int(np.argmax(a))+1, max_difference_frame=int(np.argmax(c))+1,
                min_volume_frame=int(np.argmin(d))+1, max_volume_frame=int(np.argmax(d))+1,
                min_ml=d.min(), max_ml=d.max(), range_ml=np.ptp(d), end_ml=d[-1])


def render(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for k,v in r.items()})
    return out.getvalue()


def outputs():
    values, summaries, checks = [], [], []
    for key in PAPERS:
        data = extract(key)
        summaries.append(metrics(key, data))
        for i, (a,v,c,d) in enumerate(data.T, start=1):
            values.append(dict(source=key, frame=i, A_ml_s=a, B_ml_s=v, C_ml_s=c, D_ml=d))
        for row in scale_check(data[0], data[1], data[3]):
            checks.append(dict(source=key, **row))
    example, bounds = extract_w19()
    return {"curves.csv": render(values), "balance.csv": render(summaries), "scale.csv": render(checks),
            "curve_ms.csv": render(example), "balance_ms.csv": render([bounds])}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    files = outputs()
    for name, data in files.items():
        dest = HERE / name
        if args.create and not dest.exists():
            with dest.open("x", encoding="utf-8", newline="") as out:
                out.write(data)
        check(dest.read_text(encoding="utf-8") == data, name)
    print("Сверены 3 рисунка, 12 кривых, 105 строк.")
