"""VIII, КО3.1–2. Синтетическая гидравлика. Время в с, объёмы в мл, давление в мм рт. ст."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

STATUS = "exploratory_hypothesis_not_validated"
NODES = ("LV", "RV", "LA", "RA", "aorta", "sys_art", "sys_vein",
         "pul_art", "pul_vein", "soft", "fat", "arm", "rest")
BRANCHES = NODES[9:]
EDGES = (
    ("MV", "LA", "LV"), ("AV", "LV", "aorta"),
    ("TV", "RA", "RV"), ("PV", "RV", "pul_art"),
    ("systemic", "aorta", "sys_art"), ("pulmonary", "pul_art", "pul_vein"),
    ("venous", "sys_vein", "RA"), ("lung_out", "pul_vein", "LA"),
    *((k + "_in", "sys_art", k) for k in BRANCHES),
    *((k + "_out", k, "sys_vein") for k in BRANCHES),
)
FLOWS = tuple(k for k, _, _ in EDGES)
N = len(NODES)
SRC = [NODES.index(a) for _, a, _ in EDGES]
DST = [NODES.index(b) for _, _, b in EDGES]
INCIDENCE = np.eye(N)[:, DST] - np.eye(N)[:, SRC]
EXPORT = ("lung", "soft", "fat", "arm", "aorta", "LV", "RV", "LA", "RA",
          "sys_art", "sys_vein", "rest")


@dataclass(frozen=True)
class Parameters:
    """Все величины условные. Порядок значений определяют NODES и FLOWS."""
    rr_s: float = 0.8
    pr_s: float = 0.16
    lv_delay_s: float = 0.030
    rv_delay_s: float = 0.020
    atrial_delay_s: float = 0.020
    rise_s: tuple = (0.18, 0.18, 0.06, 0.06)
    fall_s: tuple = (0.15, 0.15, 0.08, 0.08)
    passive: tuple = (0.06, 0.045, 0.16, 0.12)
    active: tuple = (2.0, 0.50, 0.22, 0.16)
    unstressed_ml: tuple = (10, 15, 10, 10, 60, 300, 1800, 100, 200, 40, 30, 120, 700)
    initial_excess_ml: tuple = (115, 115, 40, 40, 70, 80, 330, 75, 120, 30, 15, 60, 350)
    # Технические пределы абсолютного запаса для этого теста.
    ceiling_ml: tuple = (350, 350, 250, 250, 400, 900, 3500, 500, 650, 200, 160, 400, 2000)
    compliance: tuple = (0.8, 1, 50, 5, 12, 1, 0.35, 2, 14)
    resistance: tuple = (0.015, 0.025, 0.015, 0.025, 0.06, 0.09, 0.02, 0.025,
                         8, 16, 9, 1.3, 2, 4, 2, 0.35)
    inertance: tuple = (0.002, 0.001)

    def __post_init__(self):
        for name, length in (("rise_s", 4), ("fall_s", 4), ("passive", 4),
                             ("active", 4), ("unstressed_ml", N), ("initial_excess_ml", N),
                             ("ceiling_ml", N), ("compliance", N - 4),
                             ("resistance", len(EDGES)), ("inertance", 2)):
            x = np.asarray(getattr(self, name), dtype=float)
            zero_ok = name in ("active", "unstressed_ml", "initial_excess_ml", "inertance")
            if (x.shape != (length,) or not np.isfinite(x).all()
                    or np.any(x < 0 if zero_ok else x <= 0)):
                raise ValueError(f"Недопустимый параметр {name}")
            object.__setattr__(self, name, tuple(x.tolist()))
        times = (self.rr_s, self.pr_s, self.lv_delay_s, self.rv_delay_s, self.atrial_delay_s)
        if not all(isfinite(x) for x in times) or not 0 < self.pr_s < self.rr_s:
            raise ValueError("Требуются конечные времена и 0 < PR < RR")
        if not (0 <= self.atrial_delay_s < self.pr_s
                and 0 <= self.lv_delay_s < self.rr_s and 0 <= self.rv_delay_s < self.rr_s):
            raise ValueError("Задержка вне интервала")
        if any(a + b >= self.rr_s for a, b in zip(self.rise_s, self.fall_s)):
            raise ValueError("Активация должна быть короче R–R")
        initial = np.add(self.unstressed_ml, self.initial_excess_ml)
        if np.any(initial <= 0) or np.any(initial > self.ceiling_ml):
            raise ValueError("Недопустимый начальный запас")


def activation(t, p):
    """Периодические импульсы четырёх камер. Фаза P равна −PR относительно R."""
    atrial = p.atrial_delay_s - p.pr_s
    u = (np.asarray(t)[..., None] - [p.lv_delay_s, p.rv_delay_s, atrial, atrial]) % p.rr_s
    rise, fall = np.asarray(p.rise_s), np.asarray(p.fall_s)
    phase = np.where(u < rise, u / rise, np.maximum(0, 1 - (u - rise) / fall))
    return 0.5 * (1 - np.cos(np.pi * phase))


def stiffness(t, p):
    a = activation(t, p)
    e = np.empty(a.shape[:-1] + (N,))
    e[..., :4] = p.passive + a * p.active
    e[..., 4:] = 1 / np.asarray(p.compliance)
    return e


@dataclass(frozen=True)
class Cycle:
    params: Parameters
    periods: int
    time_s: np.ndarray
    blood_ml: np.ndarray
    pressure_mmhg: np.ndarray
    flow_ml_s: np.ndarray
    transfer_ml: np.ndarray  # Интеграл на интервале [t_i, t_{i+1}], без строки при t = T.
    drift_ml: float

    def stock(self, name):
        if name == "lung":
            return self.stock("pul_art") + self.stock("pul_vein")
        return self.blood_ml[:, NODES.index(name)]

    def flow(self, name):
        return self.flow_ml_s[:, FLOWS.index(name)]

    def columns(self):
        return {"time_s": self.time_s, **{f"B_{k}_ml": self.stock(k) for k in EXPORT}}


def simulate(p=Parameters(), *, steps=1600, max_periods=120):
    """Целые R–R до периодичности. Включает оба конца. Без корректировки запаса."""
    if type(steps) is not int or steps < 80 or type(max_periods) is not int or max_periods < 1:
        raise ValueError("Нужно от 80 шагов и хотя бы один период")
    h = p.rr_s / steps
    if h > min(*p.rise_s, *p.fall_s) / 10:
        raise ValueError("Недостаточно отсчётов для импульса")
    t = np.linspace(0, p.rr_s, 2 * steps + 1)
    e = stiffness(t, p)
    base = np.asarray(p.unstressed_ml)
    limits = np.asarray(p.ceiling_ml)
    r = np.asarray(p.resistance)
    # При L = 0 эта связь остаётся алгебраической, без фиктивного состояния.
    inertia = np.asarray(p.inertance)
    dynamic = np.flatnonzero(inertia) + 4
    L = inertia[inertia > 0]
    if L.size and np.any(h * r[dynamic] > L):
        raise ValueError("Слишком крупный шаг для L/R")
    d = -INCIDENCE.T
    z = np.r_[base + p.initial_excess_ml, np.zeros(len(L))]
    total = z[:N].sum()
    b = np.empty((steps + 1, N))
    q = np.empty((steps + 1, len(EDGES)))
    transferred = np.empty((steps, len(EDGES)))

    def rates(y, elastic):
        pressure = (y[:N] - base) * elastic
        drop = d @ pressure
        flow = drop / r
        flow[:4] = np.maximum(0, flow[:4])
        dy = np.empty_like(y)
        if L.size:
            flow[dynamic] = y[N:]
            dy[N:] = (drop[dynamic] - r[dynamic] * y[N:]) / L
        dy[:N] = INCIDENCE @ flow
        return dy, flow

    # Одинаковые веса RK4 для переноса по граням и для состояния.
    trial = np.empty((3, steps, N))
    drift = 0.0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for period in range(1, max_periods + 1):
            b[0] = z[:N]
            for i in range(steps):
                f1, q[i] = rates(z, e[2*i])
                y2 = z + h/2 * f1
                f2, q2 = rates(y2, e[2*i+1])
                y3 = z + h/2 * f2
                f3, q3 = rates(y3, e[2*i+1])
                y4 = z + h * f3
                f4, q4 = rates(y4, e[2*i+2])
                trial[:, i] = y2[:N], y3[:N], y4[:N]
                z += h/6 * (f1 + 2*f2 + 2*f3 + f4)
                transferred[i] = h/6 * (q[i] + 2*q2 + 2*q3 + q4)
                b[i+1] = z[:N]
            q[-1] = rates(z, e[-1])[1]
            for values in (trial, b):
                if not np.all((values > 0) & (values <= limits)):
                    raise ValueError("Выход запаса за допустимые границы")
            if not (np.isfinite(q).all() and np.isfinite(transferred).all()):
                raise FloatingPointError("Неконечный расход")
            drift = max(drift, float(np.max(np.abs(b.sum(axis=1) - total))))
            error = np.max(np.abs(np.diff(b, axis=0) - transferred @ INCIDENCE.T))
            if max(drift, error) > 1e-7:
                raise ArithmeticError("Нарушен баланс")
            if (np.max(np.abs(b[-1] - b[0])) <= 1e-7
                    and np.max(np.abs(q[-1] - q[0])) <= 1e-5):
                if np.ptp(transferred[:, :4].sum(axis=0)) > 1e-6:
                    raise ArithmeticError("Не совпадают интегралы расходов через клапаны")
                return Cycle(p, period, t[::2], b, (b - base) * e[::2], q, transferred, drift)
    raise RuntimeError("Периодичность не достигнута")


def demo_csv(cycle):
    """Один отсчёт на строку. Лёгкие объединены, дублирующих запасов нет."""
    data = cycle.columns()
    return ",".join(data) + "\n" + "".join(
        ",".join(format(x, ".14g") for x in row) + "\n"
        for row in zip(*data.values(), strict=True)
    )


if __name__ == "__main__":
    example = simulate()
    Path(__file__).with_name("demo.csv").write_text(demo_csv(example), encoding="utf-8", newline="")
    print(STATUS, example.periods, "R–R,", len(example.time_s), "отсчётов")
