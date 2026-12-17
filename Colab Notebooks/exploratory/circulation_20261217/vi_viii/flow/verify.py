"""Воспроизведение синтетических сравнений VIII. Только расчёт гидравлики."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import csv
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from checks import audit, delay_interval, ejection, exchange, independent, magnitude, net, peak_s
from flow import EXPORT, FLOWS, NODES, STATUS, Parameters, demo_csv, simulate

HERE = Path(__file__).resolve().parent


def cases():
    p = Parameters()
    edits = {"base": {}, "coarse": {}, "fine": {}, "no_L": {"inertance": (0, 0)},
             "equal_RC": {"compliance": (*p.compliance[:6], 0.5, *p.compliance[7:])},
             "LV_late": {"lv_delay_s": 0.05}, "RV_late": {"rv_delay_s": 0.04},
             "both_late": {"lv_delay_s": 0.05, "rv_delay_s": 0.04},
             "all_late": {"lv_delay_s": 0.05, "rv_delay_s": 0.04, "atrial_delay_s": 0.04},
             "swap": {"lv_delay_s": 0.02, "rv_delay_s": 0.03},
             "fixed_s": {"rr_s": 1.0},
             "fixed_fraction": {"rr_s": 1.0, "lv_delay_s": 0.0375, "rv_delay_s": 0.025}}
    for name, which in (("soft", (8,)), ("fat", (9,)), ("both", (8, 9))):
        r = list(p.resistance)
        for i in which:
            r[i] *= 1.25
        edits[name] = dict(resistance=r)
    for name, changes in edits.items():
        yield name, replace(p, **changes), {"coarse": 800, "fine": 3200}.get(name, 1600)


def solve(case):
    name, p, steps = case
    c = simulate(p, steps=steps)
    audit(c)
    return name, c


def save(name, rows):
    with (HERE/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(c, finer):
    stride = (len(finer.time_s)-1) // (len(c.time_s)-1)
    if not np.array_equal(c.time_s, finer.time_s[::stride]):
        raise ValueError("Разные узлы времени")
    return dict(max_B_ml=magnitude(c.blood_ml - finer.blood_ml[::stride]),
                max_Q_ml_s=magnitude(c.flow_ml_s - finer.flow_ml_s[::stride]))


def diagnostics(cycles):
    c = cycles["base"]
    coarse, fine = cycles["coarse"], cycles["fine"]
    ref = independent(c)
    if ref["reference_balance_ml"] > 1e-7:
        raise ArithmeticError(f"Контроль независимого решения {ref}")
    for d in (ref, compare(c, fine)):
        if d["max_B_ml"] > 0.01 or d["max_Q_ml_s"] > 1:
            raise ArithmeticError(f"Ошибка при сравнении сеток или интеграторов {d}")
    # При общей задержке съёмки запись сдвигается, гидравлика не меняется.
    delayed = cycles["all_late"]
    shift = round(0.020/c.time_s[1])
    shifted_b = np.roll(c.blood_ml[:-1], shift, axis=0)
    shifted_q = np.roll(c.flow_ml_s[:-1], shift, axis=0)
    equal = cycles["equal_RC"]
    pairs = {}
    for key, a, b, joint in (("branch_R", "soft", "fat", "both"),
                             ("ventricular_delay", "LV_late", "RV_late", "both_late")):
        pairs[key] = {}
        for region in EXPORT:
            zero = c.stock(region)
            da, db, both = [cycles[k].stock(region)-zero for k in (a, b, joint)]
            residual = both-da-db
            pairs[key][region] = dict(max_A_ml=magnitude(da), max_B_ml=magnitude(db),
                                      max_joint_ml=magnitude(both),
                                      max_interaction_ml=magnitude(residual))
    return dict(coarse_vs_base=compare(coarse, c), base_vs_fine=compare(c, fine),
                base_vs_pressure=ref, shift_samples=shift,
                activation_delay_bounds_s=dict(known=delay_interval(0.020, (0.006, 0.006)),
                                               bounded=delay_interval(0.020, (0.004, 0.008)),
                                               free=delay_interval(0.020)),
                delay_exchange_B_ml=magnitude(delayed.blood_ml[:-1]-shifted_b),
                delay_exchange_Q_ml_s=magnitude(delayed.flow_ml_s[:-1]-shifted_q),
                equal_RC_ml=magnitude(equal.stock("soft") - 2*equal.stock("fat") + 20),
                max_swap_ml=magnitude(c.blood_ml-cycles["swap"].blood_ml),
                max_remove_L_ml=magnitude(c.blood_ml-cycles["no_L"].blood_ml),
                interactions=pairs)


def scenario(name, c):
    m = dict(case=name, steps=len(c.time_s)-1, rr_s=c.params.rr_s,
             LV_delay_s=c.params.lv_delay_s, RV_delay_s=c.params.rv_delay_s,
             atrial_delay_s=c.params.atrial_delay_s, **audit(c))
    for k in ("AV", "PV"):
        start, stop = ejection(c, k)
        m[k+"_open_s"], m[k+"_closed_s"] = c.time_s[start], c.time_s[stop]
    for k in EXPORT[:5]:
        m[k+"_range_ml"] = np.ptp(c.stock(k))
        m[k+"_peak_s"] = peak_s(c, k)
    return m


def write_results(cycles):
    c = cycles["base"]
    summary = diagnostics(cycles)
    summary.update(status=STATUS, python=platform.python_version(), numpy=np.__version__,
                   scipy=scipy.__version__, synthetic_parameters=asdict(c.params))
    results = [scenario(k, v) for k, v in cycles.items()]
    exchange_rows = [dict(case=k, **exchange(cycles[k])) for k in ("coarse", "base", "fine")]
    cumulative = np.cumsum(c.transfer_ml, axis=0)
    trap = np.cumsum((c.flow_ml_s[1:]+c.flow_ml_s[:-1]) * np.diff(c.time_s)[:, None]/2, axis=0)
    stocks = []
    for i, key in enumerate(NODES):
        x = c.stock(key)
        stocks.append(dict(node=key, start_ml=x[0], min_ml=x.min(), max_ml=x.max(),
                           change_ml=x[-1]-x[0], net_ml=net(cumulative[-1])[i],
                           max_balance_ml=magnitude(x[1:]-x[0]-net(cumulative)[:, i]),
                           max_trapezoid_ml=magnitude(x[1:]-x[0]-net(trap)[:, i])))
    flows = []
    for i, key in enumerate(FLOWS):
        q = c.flow(key)
        flows.append(dict(edge=key, min_ml_s=q.min(), max_ml_s=q.max(),
                          integral_ml=cumulative[-1, i], trap_ml=trap[-1, i],
                          positive_s=c.time_s[1]*np.count_nonzero(q[:-1] > 0),
                          negative_s=c.time_s[1]*np.count_nonzero(q[:-1] < 0)))
    (HERE/"demo.csv").write_text(demo_csv(c), encoding="utf-8", newline="")
    save("scenarios.csv", results)
    save("exchange.csv", exchange_rows)
    save("stocks.csv", stocks)
    save("flows.csv", flows)
    files = ("flow.py", "checks.py", "verify.py", "test_flow.py", "PROTOCOL.md", "demo.csv",
             "scenarios.csv", "exchange.csv", "stocks.csv", "flows.csv")
    summary["sha256_lf"] = {name: sha256((HERE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                            for name in files}
    (HERE/"results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8", newline="")


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        cycles = dict(pool.map(solve, cases()))
    write_results(cycles)
    print(STATUS, len(cycles), "вариантов")
