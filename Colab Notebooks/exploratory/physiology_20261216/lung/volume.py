"""Баланс крови на заданных сечениях. Единицы времени, потока и объёма — с, мл/с и мл."""
import numpy as np


def vector(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Нужен конечный одномерный ряд")
    return x


def balance(edges_s, inflow, outflow, *, convention, other=None, initial_ml=None):
    """Положительный добавочный поток входит в область. Ноль объёма по умолчанию относительный."""
    t, a, v = map(vector, (edges_s, inflow, outflow))
    duration = np.diff(t)
    if (duration <= 0).any() or a.shape != v.shape:
        raise ValueError("Несовместимые временные шкалы")
    net = a - v
    if other is not None:
        extra = vector(other)
        if extra.shape != net.shape:
            raise ValueError("Число значений дополнительного потока")
        net += extra
    if convention == "nodes" and t.shape == a.shape:
        avg = (net[:-1] + net[1:]) / 2
    elif convention == "bins" and len(t) == len(a) + 1:
        avg = net
    else:
        raise ValueError("Проверить положение отсчётов относительно границ интервалов")
    delta = np.r_[0., np.cumsum(avg * duration)]
    if not np.isfinite(delta).all():
        raise ValueError("Переполнение")
    if initial_ml is not None:
        if not np.isfinite(initial_ml) or (delta + initial_ml < 0).any():
            raise ValueError("Недопустимый абсолютный объём")
        return delta + initial_ml
    return delta


def scale_check(artery, veins, published, split=17):
    """Диагностика масштаба по приращениям. Коэффициенты не являются измерениями времени."""
    a, v, d = map(vector, (artery, veins, published))
    if a.shape != v.shape or a.shape != d.shape or not 2 <= split < len(a):
        raise ValueError("Несогласованные панели или граница проверки")
    observed = np.diff(d, prepend=0.)
    out = []
    for name, design in (("common", (a-v)[:, None]), ("separate", np.column_stack((a, -v)))):
        coeff, _, rank, _ = np.linalg.lstsq(design[:split], observed[:split], rcond=None)
        if rank != design.shape[1] or np.any(coeff <= 0):
            raise ValueError("Масштаб не определён или неположителен")
        if name == "common":
            z = balance(np.arange(len(a)+1) * coeff[0], a, v, convention="bins")[1:]
        else:
            z = np.cumsum(design @ coeff)
        err = z - d
        out.append(dict(model=name, train=split, held=len(a)-split,
                        scale_A=coeff[0], scale_V=coeff[-1],
                        max_abs_error_held_ml=np.max(np.abs(err[split:])),
                        max_abs_error_train_ml=np.max(np.abs(err[:split])),
                        residual_cycle_ml=z[-1]))
    return out
