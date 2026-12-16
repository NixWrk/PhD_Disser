"""Рисунок 1 Wieslander et al., с. 4. Чтение центров растровых меток обоих лёгких."""
import hashlib
from pathlib import Path
import fitz
import numpy as np
from scipy import ndimage

from volume import balance

DIGEST = "fa0b700d049ccc52af2af33914846a4a7611e27b5635f756082887bf2015b445"
# Верхняя и нижняя строки поля, центры двух крайних меток оси в пикселях,
# значения на них в мл/с для A, C, E и в мл для G.
PANELS = [(0, 470, 5.5, 381.5, 500, -100),
          (470, 930, 508.5, 900.5, 500, -100),
          (930, 1440, 1037.5, 1391.5, 500, -300),
          (1440, 1920, 1534.5, 1918., 70, -10)]


def raster():
    source = Path(__file__).resolve().parent / "private/PMC6844066-oa.pdf"
    if hashlib.sha256(source.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Редакция W19")
    with fitz.open(source) as doc:
        page = doc[3]
        image, = page.get_images()
        pix = fitz.Pixmap(fitz.csGRAY, fitz.Pixmap(doc, image[0]))
        if (pix.width, pix.height, pix.n) != (1330, 1920, 1):
            raise ValueError("Изменён размер рисунка")
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape((1920, 1330))
    return ndimage.distance_transform_edt(gray[:, :625] < 130)


def points(distance, radius):
    values = []
    for low, high, upper_y, lower_y, top, bottom in PANELS:
        region = distance[low:high]
        labels, n = ndimage.label(region >= radius)
        if n != 35:
            raise ValueError("Число точек")
        centers = ndimage.center_of_mass(region, labels, np.arange(1, n+1))
        x, y = np.array(sorted((x, y) for y, x in centers)).T
        if not np.all((np.diff(x) > 13) & (np.diff(x) < 18)):
            raise ValueError("Нарушена последовательность точек")
        values.append(top + (y + low - upper_y) * (bottom-top) / (lower_y-upper_y))
    # Время только по явно подписанной оси G. Метки 0 и 1200 мс.
    g_ms = (x - 8.5) * 1200 / (532.5-8.5)
    return np.array([*values, g_ms])


def extract():
    distance = raster()
    data = points(distance, 5.5)
    a, v, net, volume, t = data
    spread = np.max([abs(points(distance, r)-data) for r in (5., 6., 6.5)], axis=(0, 2))
    t = t - t[0]
    # Диагностическое соответствие по порядку точек. Шкалы времени A и C не отождествляются.
    cumulative = balance(t / 1000, net, np.zeros(len(net)), convention="nodes")
    both = balance(t / 1000, a, v, convention="nodes")
    difference = volume - volume[0]
    rows = [dict(frame=j+1, G_time_ms=t[j], A_ml_s=a[j], C_ml_s=v[j], E_ml_s=net[j],
                 G_ml=volume[j], integral_E_ml=cumulative[j], integral_A_C_ml=both[j])
            for j in range(len(t))]
    report = dict(source="W19", n=len(t), t_peak_plot_ms=t[volume.argmax()], t_last_plot_ms=t[-1],
                  max_abs_ACE_ml_s=max(abs(a-v-net)), range_ml=np.ptp(volume),
                  residual_G_ml=difference[-1], residual_integral_E_ml=cumulative[-1],
                  worst_E_ml=max(abs(cumulative-difference)), worst_A_C_ml=max(abs(both-difference)),
                  radius_variation_ml=spread[3], radius_variation_ml_s=max(spread[:3]),
                  radius_variation_ms=spread[4])
    return rows, report
