"""VIII · перенос крови между узлами flow с явным временем в пути."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
try:
    from pulse8 import prepare
finally:
    sys.path.pop(0)
flow = prepare.flow
peak = prepare.peak
require = prepare.require
# В этих связях можно однозначно указать сторону учёта при экспорте.
OWNER = {**{k + "_in": "sys_art" for k in flow.BRANCHES},
         **{k + "_out": "sys_vein" for k in flow.BRANCHES},
         "pulmonary": "lung"}
WEIGHTS = np.array([1., 2., 2., 1.]) / 6


def _lags(delay_ms, h, steps):
    require(isinstance(delay_ms, dict) and delay_ms.keys() <= OWNER.keys(),
            "Укажите задержки регионарных ветвей или pulmonary в мс")
    lags = {}
    for key, ms in delay_ms.items():
        require(type(ms) in (float, int) and isfinite(ms) and 0 <= ms <= 1000*h*steps,
                "Задержка вне диапазона от нуля до R–R")
        k = ms / (1000*h)
        require(ms == 0 or (round(k) > 0 and abs(k-round(k)) < 1e-9),
                "Задержка должна быть кратна шагу")
        if ms:
            lags[key] = round(k)
    return lags


def _line(history, k, h):
    """history содержит k предшествующих шагов и текущие стадии RK4 одной связи.

    Два направления разделяются до квадратуры. Объём в пути на границе шага
    вычисляется независимо от запасов узлов, по последним k отправкам.
    """
    sent = h * (np.maximum(history, 0) @ WEIGHTS)
    back = h * (np.maximum(-history, 0) @ WEIGHTS)
    volume = np.r_[0., np.cumsum(sent + back)]
    return (sent[k:], back[k:], sent[:-k], back[:-k], volume[k:]-volume[:-k])


@dataclass(frozen=True)
class Result:
    params: flow.Parameters
    periods: int
    steady: bool
    time_s: np.ndarray
    lag_steps: dict
    nodes_ml: np.ndarray          # flow.NODES, без крови в пути
    transit_ml: np.ndarray        # по ключам lag_steps
    departure_ml_s: np.ndarray    # расход до задержки, со знаком
    arrival_ml_s: np.ndarray      # тот же ряд после прохождения пути
    source_ml: np.ndarray         # чистая потеря исходного узла за шаг
    target_ml: np.ndarray         # чистый прирост конечного узла за шаг
    B_ml: np.ndarray              # flow.EXPORT, включая путь однократно
    Q_ml_s: np.ndarray            # расходы на границах областей экспорта
    errors: dict

    def interval(self, start, stop):
        """Индексы обеих меток в одном R–R, без повтора или достройки."""
        require(type(start) is int and type(stop) is int
                and 0 <= start < stop < len(self.time_s), "Нужны две метки одного R–R")
        d = self.B_ml[stop] - self.B_ml[start]
        return dict(start_s=float(self.time_s[start]), stop_s=float(self.time_s[stop]),
                    complete_rr=self.steady and start == 0 and stop == len(self.time_s)-1,
                    delta_ml=dict(zip(flow.EXPORT, d.tolist(), strict=True)),
                    delta_transit_ml=float((self.transit_ml[stop]-self.transit_ml[start]).sum()))


def _balance(b, q, sent, history, lags, h, total):
    """Сверка интегралов на двух концах связей и проекция на границы pulse8."""
    n = len(sent)
    start, end = sent.copy(), sent.copy()
    arrived, boundary = q.copy(), q.copy()
    transit = np.empty((n+1, len(lags)))
    stocks = {k: b[:, j].copy() for j, k in enumerate(flow.NODES)}
    stocks["lung"] = stocks["pul_art"] + stocks["pul_vein"]
    line_error = 0.
    for i, (name, k) in enumerate(lags.items()):
        j = flow.FLOWS.index(name)
        stages = history[-n-k:, :, i]
        f, r, fa, ra, path = _line(stages, k, h)
        start[:, j], end[:, j] = f-ra, fa-r
        transit[:, i] = path
        line_error = max(line_error, peak(np.diff(path)-(f+r-fa-ra)), peak(sent[:, j]-(f-r)))
        arrived[:-1, j], arrived[-1, j] = stages[:n, 0], stages[n, 0]
        stocks[OWNER[name]] += path
        if name.endswith("_in"):
            boundary[:, j] = np.maximum(arrived[:, j], 0) + np.minimum(q[:, j], 0)
        elif name.endswith("_out"):
            boundary[:, j] = np.maximum(q[:, j], 0) + np.minimum(arrived[:, j], 0)
    B = np.column_stack([stocks[k] for k in flow.EXPORT])
    net = np.zeros_like(b[1:])
    for j, (src, dst) in enumerate(zip(flow.SRC, flow.DST, strict=True)):
        net[:, src] -= start[:, j]
        net[:, dst] += end[:, j]
    names = ("LV", "RV", "LA", "RA", "aorta", "lung", "soft", "fat")
    chest = B[:, [flow.EXPORT.index(k) for k in names]].sum(axis=1)
    incoming = sum(end[:, flow.FLOWS.index(k)] for k in ("venous", "soft_in", "fat_in"))
    outgoing = sum(start[:, flow.FLOWS.index(k)] for k in ("systemic", "soft_out", "fat_out"))
    errors = dict(line_ml=line_error, nodes_ml=peak(b[1:]-b[0]-np.cumsum(net, axis=0)),
                  total_ml=peak(b.sum(axis=1)+transit.sum(axis=1)-total),
                  export_ml=peak(B.sum(axis=1)-total),
                  chest_ml=peak(chest[1:]-chest[0]-np.cumsum(incoming-outgoing)))
    if not (np.isfinite(list(errors.values())).all() and max(errors.values()) <= 1e-7
            and np.all(transit >= 0)):
        raise ArithmeticError("Нарушен баланс узлов, пути или грудной области")
    return transit, arrived, start, end, B, boundary, errors


def simulate(delay_ms, p=flow.Parameters(), *, steps=1600, max_periods=120, startup_steps=None):
    """Замкнутая система. При startup_steps рассчитывается только начало первого R–R.

    В начальном состоянии вся кровь в узлах. Синтетическая предыстория
    отправок пуста. Последующие периоды наследуют все незавершённые переносы.
    """
    require(type(steps) is int and steps >= 80 and type(max_periods) is int and max_periods > 0,
            "Неверная сетка или число периодов")
    h = p.rr_s/steps
    require(h <= min(*p.rise_s, *p.fall_s)/10, "Крупный шаг для активации")
    lags = _lags(delay_ms, h, steps)
    partial = startup_steps is not None
    n = startup_steps if partial else steps
    require(type(n) is int and 0 < n <= steps, "Неверная длина начального фрагмента")
    t = np.linspace(0, p.rr_s, 2*steps+1)[:2*n+1]
    elastic = flow.stiffness(t, p)
    base, R = np.asarray(p.unstressed_ml), np.asarray(p.resistance)
    L = np.asarray(p.inertance)
    dynamic = 4 + np.flatnonzero(L)
    L = L[L > 0]
    require(np.all(h*R[dynamic] <= L), "Крупный шаг для L/R")
    N = flow.N
    z = np.r_[base + p.initial_excess_ml, np.zeros(len(L))]
    total = z.sum()
    b = np.empty((n+1, N))
    q = np.empty((n+1, len(R)))
    sent = np.empty((n, len(R)))
    trial = np.empty((n, 3, N))
    depth = max(lags.values(), default=0)
    indices = np.array([flow.FLOWS.index(k) for k in lags], dtype=int)
    cols = np.arange(len(indices))
    offset = depth - np.array(list(lags.values()), dtype=int)
    # Отдельные вклады для двух направлений, включая общий узел нескольких ветвей.
    dst = np.eye(N)[:, np.array(flow.DST)[indices]]
    src = np.eye(N)[:, np.array(flow.SRC)[indices]]
    history = np.zeros((depth+n, 4, len(indices)))
    worst = {}

    def rates(y, stiffness, previous):
        pressure = (y[:N]-base)*stiffness
        drop = -flow.INCIDENCE.T @ pressure
        out = drop/R
        out[:4] = np.maximum(out[:4], 0)
        dy = np.empty_like(y)
        out[dynamic] = y[N:]
        dy[N:] = (drop[dynamic]-R[dynamic]*y[N:])/L
        dy[:N] = flow.INCIDENCE @ out
        if depth:
            now = out[indices]
            dy[:N] += dst @ (np.maximum(previous, 0)-np.maximum(now, 0))
            dy[:N] += src @ (np.minimum(now, 0)-np.minimum(previous, 0))
        return dy, out

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for period in range(1, max_periods+1):
            b[0] = z[:N]
            for i in range(n):
                # Только полностью завершённые шаги. При τ=0 связь остаётся в INCIDENCE.
                old = history[i+offset, :, cols].T if depth else (None,)*4
                k1, q[i] = rates(z, elastic[2*i], old[0])
                y2 = z + h/2*k1
                k2, q2 = rates(y2, elastic[2*i+1], old[1])
                y3 = z + h/2*k2
                k3, q3 = rates(y3, elastic[2*i+1], old[2])
                y4 = z + h*k3
                k4, q4 = rates(y4, elastic[2*i+2], old[3])
                trial[i] = y2[:N], y3[:N], y4[:N]
                if depth:
                    history[depth+i] = q[i, indices], q2[indices], q3[indices], q4[indices]
                z += h/6*(k1+2*k2+2*k3+k4)
                sent[i] = h/6*(q[i]+2*q2+2*q3+q4)
                b[i+1] = z[:N]
            q[-1] = rates(z, elastic[-1], history[n+offset, 0, cols])[1]
            for x in (b, trial):
                require(np.all((x > 0) & (x <= p.ceiling_ml)), "Недопустимый запас")
            require(np.isfinite(q).all() and np.isfinite(sent).all(), "Неконечный расход")
            transit, arrival, source, target, B, Q, errors = _balance(
                b, q, sent, history, lags, h, total)
            for name, value in errors.items():
                worst[name] = max(worst.get(name, 0.), value)
            memory = peak(history[:depth]-history[n:]) if depth else 0.
            end_b = max(peak(b[-1]-b[0]), peak(B[-1]-B[0]),
                        peak(transit[-1]-transit[0]) if depth else 0.)
            end_q = max(peak(q[-1]-q[0]), peak(Q[-1]-Q[0]), memory)
            if partial or (end_b <= 1e-7 and end_q <= 1e-5):
                if not partial:
                    spread = float(np.ptp(sent[:, :4].sum(axis=0)))
                    if spread > 1e-6:
                        raise ArithmeticError("Расхождение интегралов через клапаны")
                    worst.update(end_B_ml=end_b, end_Q_ml_s=end_q, valves_ml=spread)
                return Result(p, period, not partial, t[::2], lags, b, transit,
                              q, arrival, source, target, B, Q, worst)
            if depth:
                history[:depth] = history[n:]
    raise RuntimeError("Периодичность запасов, расходов и очередей переноса не достигнута")


def pulse(result, reference, law="fricke"):
    """Входы pulse8 с неизменными свойствами матриц из контрольного цикла."""
    require(result.steady and reference.steady and not reference.lag_steps
            and result.params == reference.params, "Нужны полный цикл и его нулевой контроль")
    require(law in prepare.LAWS, "Неизвестный закон смеси")
    for cycle in (reference, result):
        prepare.audit_cycle(cycle.time_s, cycle.B_ml, cycle.Q_ml_s)
    tissues = prepare.TISSUES
    columns = [flow.EXPORT.index(k) for k in tissues]
    B = result.B_ml[:-1].copy()
    f = B[:, columns]/prepare.W
    require(np.all((f >= 0) & (f < 1)), "Недопустимая доля крови")
    rho = np.empty_like(f)
    hosts = {}
    for i, (k, j) in enumerate(zip(tissues, columns, strict=True)):
        _, info = prepare.mixture(reference.B_ml[:-1, j], k, law)
        require(not info["outside"], "Непригодная опора смеси")
        hosts[k] = info["host_rho"]
        rho[:, i] = [prepare.coupling.effective(hosts[k], prepare.coupling.BLOOD, v, law)
                     for v in f[:, i]]
    edges = prepare.validate_rho(rho, device="Scorpion", frequency_hz=100000)
    delay = {k: v*prepare.DT_MS for k, v in result.lag_steps.items()}
    meta = dict(case="delay8", scenario=law, active=list(tissues), tissues=tissues,
                stocks=flow.EXPORT, step_ms=prepare.DT_MS, shift_ms=0, hypothesis="native",
                device="Scorpion", frequency_hz=100000, edges=edges, status=prepare.STATUS,
                source="synthetic_only", measured=False, static_mapping=False,
                isolated_or_modified=False, delay_ms=delay, host_ohm_m=hosts,
                transfer_approved=False)
    return prepare.Pulse(result.time_s[:-1].copy(), B, f, rho, rho-rho[0],
                         np.log(rho/rho[0]), meta)
