"""Независимые проверки уравнений, баланса и временных меток КО3.1–2."""
import numpy as np
from scipy.integrate import solve_ivp

from flow import EDGES, FLOWS, NODES


def magnitude(x):
    return float(np.max(np.abs(x)))


def net(q):
    """Баланс в порядке NODES, выписанный без матрицы инцидентности."""
    mv, av, tv, pv, sys, pul, ven, lung, si, fi, ai, ri, so, fo, ao, ro = q.T
    return np.stack((mv - av, tv - pv, lung - mv, ven - tv, av - sys,
                     sys - si - fi - ai - ri, so + fo + ao + ro - ven,
                     pv - pul, pul - lung, si - so, fi - fo, ai - ao, ri - ro), axis=-1)


def independent(c):
    """За один R–R интегрируем давления и накопленные расходы методом DOP853."""
    p = c.params
    ris, fall = np.asarray(p.rise_s), np.asarray(p.fall_s)
    atrial = p.atrial_delay_s - p.pr_s
    onset = np.array([p.lv_delay_s, p.rv_delay_s, atrial, atrial])
    r = np.asarray(p.resistance)
    L = np.asarray(p.inertance)
    idx = np.nonzero(L)[0]
    n = len(NODES)

    def e_and_rate(t):
        u = (t - onset) % p.rr_s
        x = np.where(u <= ris, u / ris, np.clip(1 - (u - ris) / fall, 0, 1))
        speed = np.where(u <= ris, 1 / ris, np.where(u < ris + fall, -1 / fall, 0))
        e = p.passive + np.sin(np.pi * x / 2)**2 * p.active
        de = np.pi/2 * np.sin(np.pi * x) * speed * p.active
        return np.r_[e, 1 / np.array(p.compliance)], de

    def rates(y):
        lv, rv, la, ra, aor, art, vein, pa, pv, soft, fat, arm, rest = y[:n]
        drop = np.array([max(la-lv, 0), max(lv-aor, 0), max(ra-rv, 0), max(rv-pa, 0),
                         aor-art, pa-pv, vein-ra, pv-la, art-soft, art-fat, art-arm,
                         art-rest, soft-vein, fat-vein, arm-vein, rest-vein])
        q = drop / r
        q[4+idx] = y[n:n+len(idx)]
        dq = (drop[4+idx] - q[4+idx] * r[4+idx]) / L[idx]
        return q, dq

    def rhs(t, y):
        e, de = e_and_rate(t)
        q, dq = rates(y)
        dp = e * net(q)
        dp[:4] += de * y[:4] / e[:4]
        return np.concatenate([dp, dq, q])

    p0 = (c.blood_ml[0] - p.unstressed_ml) * e_and_rate(0)[0]
    y0 = np.r_[p0, c.flow_ml_s[0, 4+idx], np.zeros(len(FLOWS))]
    solution = solve_ivp(rhs, (0, p.rr_s), y0, method="DOP853", rtol=1e-13, atol=2e-14,
                         max_step=p.rr_s/400, t_eval=c.time_s)
    if not solution.success or len(solution.t) != len(c.time_s):
        raise ArithmeticError(solution.message)
    pressure = solution.y[:n].T
    blood = p.unstressed_ml + pressure / np.array([e_and_rate(t)[0] for t in solution.t])
    flow = np.array([rates(y)[0] for y in solution.y.T])
    cumulative = solution.y[-len(FLOWS):].T
    return dict(max_B_ml=magnitude(blood - c.blood_ml),
                max_p_mmhg=magnitude(pressure - c.pressure_mmhg),
                max_Q_ml_s=magnitude(flow - c.flow_ml_s),
                max_integral_ml=magnitude(cumulative[1:] - np.cumsum(c.transfer_ml, axis=0)),
                reference_balance_ml=magnitude(blood - blood[0] - net(cumulative)))


def audit(c):
    """В замкнутой системе, в открытой части, на каждой границе и по каждому шагу."""
    q, v, b, t = c.flow_ml_s, c.transfer_ml, c.blood_ml, c.time_s
    if not all(np.isfinite(a).all() for a in (q, v, b, t, c.pressure_mmhg)):
        raise ValueError("Неконечное значение")
    if (t[0] != 0 or t[-1] != c.params.rr_s or np.any(np.diff(t) <= 0)
            or not np.allclose(np.diff(t), c.params.rr_s / (len(t)-1), atol=1e-14, rtol=0)):
        raise ValueError("Нарушена шкала времени")
    if np.any(b <= 0) or np.any(b > c.params.ceiling_ml):
        raise ValueError("Запас вне пределов")
    if np.any(q[:, :4] < 0) or np.any(v[:, :4] < 0):
        raise ValueError("Обратный ток через клапан")
    dp = c.pressure_mmhg[:, [2, 0, 3, 1]] - c.pressure_mmhg[:, [0, 4, 1, 7]]
    valve_error = magnitude(q[:, :4] * c.params.resistance[:4] - np.maximum(0, dp))
    drop_error = momentum_error = 0.0
    for i, (name, a, dst) in enumerate(EDGES[4:], 4):
        diff = c.pressure_mmhg[:, NODES.index(a)] - c.pressure_mmhg[:, NODES.index(dst)]
        if i < 6 and c.params.inertance[i-4] > 0:
            # Инерция допускает расход против градиента. За цикл проверяем интеграл.
            loss = c.params.resistance[i] * v[:, i].sum()
            delta = c.params.inertance[i-4] * (q[-1, i] - q[0, i])
            momentum_error = max(momentum_error, abs(np.trapezoid(diff, t) - loss - delta))
            if momentum_error > 1e-3:
                raise ArithmeticError("Интеграл перепада давления " + name)
        else:
            drop_error = max(drop_error, magnitude(diff - c.params.resistance[i]*q[:, i]))
            if drop_error > 1e-10:
                raise ArithmeticError("Нарушена связь расхода с перепадом " + name)
    # Открытая часть — сердце, оба лёгких, аорта и две ветви грудной стенки.
    chest = b[:, [0, 1, 2, 3, 4, 7, 8, 9, 10]].sum(axis=1)
    boundary = v[:, 6] - v[:, 4] + v[:, 8] + v[:, 9] - v[:, 12] - v[:, 13]
    tr = np.cumsum((q[:-1] + q[1:]) * np.diff(t)[:, None] / 2, axis=0)
    integrated = np.cumsum(v, axis=0)
    expected_total = np.add(c.params.initial_excess_ml, c.params.unstressed_ml).sum()
    m = dict(periods=c.periods, total_ml=expected_total,
             drift_ml=max(c.drift_ml, magnitude(b.sum(axis=1) - expected_total)),
             endpoint_B_ml=magnitude(b[-1] - b[0]), endpoint_Q_ml_s=magnitude(q[-1] - q[0]),
             step_ml=magnitude(np.diff(b, axis=0) - net(v)),
             integral_ml=magnitude(b[1:] - b[0] - net(integrated)),
             trapezoid_ml=magnitude(b[1:] - b[0] - net(tr)),
             chest_balance_ml=magnitude(chest[1:] - chest[0] - np.cumsum(boundary)),
             chest_range_ml=np.ptp(chest), valve_error_mmhg=valve_error,
             resistor_error_mmhg=drop_error, inertia_error_mmhg_s=momentum_error,
             valve_spread_ml=np.ptp(integrated[-1, :4]), min_stock_ml=b.min(),
             min_nonvalve_Q_ml_s=q[:, 4:].min())
    for k in ("drift_ml", "endpoint_B_ml", "step_ml", "integral_ml", "chest_balance_ml"):
        if m[k] > 1e-7:
            raise ArithmeticError(k)
    if valve_error > 1e-10 or m["valve_spread_ml"] > 1e-6 or m["endpoint_Q_ml_s"] > 1e-5:
        raise ArithmeticError("Нарушен клапанный закон или периодический баланс")
    return m


def ejection(c, valve):
    """Событие по мгновенному расходу. Возвращаем номера первых узлов после перехода."""
    if valve not in ("AV", "PV"):
        raise ValueError("Ожидается выходной клапан")
    opened = c.flow(valve) > 0
    switches = np.flatnonzero(np.diff(opened)) + 1
    if opened[0] or opened[-1] or len(switches) != 2:
        raise ValueError("Нет одного полного эпизода выброса после R")
    return tuple(switches)


def peak_s(c, name):
    """Время максимума запаса на [0,T). Возврата к R в выборке нет."""
    x = c.stock(name)[:-1]
    if np.ptp(x) <= 1e-7 or np.sum(x == x.max()) != 1:
        raise ValueError("Максимум не определён однозначно")
    return c.time_s[x.argmax()]


def constant_inflow(delta_b, ts, rr, pr):
    """Условный расчёт по Тихомирову, (4.4). Проверка границ предшествует делению."""
    if not np.isfinite([delta_b, ts, rr, pr]).all() or not (0 < pr < rr and 0 < ts < rr-pr):
        raise ValueError("Вне области применимости временного приближения")
    return delta_b / (2 * (1 - ts / (rr - pr)))


def delay_interval(total, observation=(0, None)):
    """Границы общей добавки к активации при неотрицательных слагаемых, в с."""
    lo, hi = observation
    hi = total if hi is None else hi
    if not np.isfinite([total, lo, hi]).all() or not (0 <= lo <= hi and lo <= total):
        raise ValueError("Несовместимые задержки")
    return max(0, total-hi), total-lo


def exchange(c):
    """Интервал от R до конца обоих выбросов и отдельная частичная потеря."""
    av, pv = ejection(c, "AV"), ejection(c, "PV")
    end = max(av[1], pv[1])
    v = c.transfer_ml
    if np.any(v[:end, [0, 2]]) or np.any(v[end:, [1, 3]]):
        raise ValueError("Нет полного общего интервала с закрытыми входными клапанами")
    if max(av[0], pv[0]) >= min(av[1], pv[1]):
        raise ValueError("Выбросы не перекрываются")
    mid = (max(av[0], pv[0]) + min(av[1], pv[1])) // 2
    b = c.blood_ml
    lv, rv, la, ra = b[end, :4] - b[0, :4]
    loss, gain = -lv-rv, la+ra
    ts, p = c.time_s[end], c.params
    total_change = b[end, :4].sum() - b[0, :4].sum()
    predicted = constant_inflow(total_change, ts, p.rr_s, p.pr_s)
    venous = v[:end, 6:8].sum(axis=1)
    difference = np.cumsum(venous) - loss * c.time_s[1:end+1] / (p.rr_s-p.pr_s)
    return dict(start_s=0, end_s=ts, dLV_ml=lv, dRV_ml=rv, dLA_ml=la, dRA_ml=ra,
                loss_ml=loss, gain_ml=gain, dB_ml=total_change,
                k_time=ts/(p.rr_s-p.pr_s), k_flow=gain/loss,
                predicted_gain_ml=loss*ts/(p.rr_s-p.pr_s), predicted_dLV_ml=predicted,
                error_dLV_ml=predicted-lv, max_gain_error_ml=magnitude(difference),
                gain_balance_ml=abs(gain-venous.sum()), four_balance_ml=abs(total_change-gain+loss),
                partial_end_s=c.time_s[mid], partial_dLV_ml=b[mid, 0]-b[0, 0],
                partial_dRV_ml=b[mid, 1]-b[0, 1])
