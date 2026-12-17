"""КР5.1. Проверка различимости на опубликованных производных V. Решения поля нет."""
from itertools import combinations
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "sensitivity.csv"
SHA = "a54dce71c5579239f604d63408ace150963f7fda94e6e953493c299e2f74f600"
DML = 6.
DMM = .5
EPS = 1.


def gap(s, b):
    """min ||s + b @ d||_inf при |d_j| <= 1. В столбцы b уже включён масштаб."""
    s, b = np.asarray(s, float), np.asarray(b, float)
    if (s.ndim != 1 or b.ndim != 2 or not (1 <= len(s) <= 3)
            or len(s) != len(b) or not np.isfinite(s).all() or not np.isfinite(b).all()):
        raise ValueError("signals")
    m, n = b.shape
    if n == 0:
        return np.max(np.abs(s)), np.empty(0)
    A = np.c_[np.vstack([b, -b]), -np.ones(2*m)]
    sol = linprog(np.r_[np.zeros(n), 1.], A_ub=A, b_ub=np.r_[-s, s],
                  bounds=[(-1., 1.)]*n + [(0., None)], method="highs")
    if not sol.success:
        raise ArithmeticError(sol.message)
    d = sol.x[:-1]
    direct = np.max(np.abs(s+b@d))
    # Независимая нижняя граница. Для ||u||_1=1 разрыв >= u·s - ||u @ b||_1.
    # Опорные направления перпендикулярны m-1 столбцам из [I,b].
    dirs = np.column_stack([np.eye(m), b]).T
    dual = 0.
    for q in combinations(dirs, m-1):
        if m == 1:
            u = np.ones(1)
        elif m == 2:
            u = np.array([q[0][1], -q[0][0]])
        else:
            u = np.cross(*q)
        if abs(u).sum() == 0:
            continue
        u /= abs(u).sum()
        dual = max(dual, abs(u@s)-abs(u@b).sum())
    if max(abs(direct-sol.fun), abs(direct-dual), max(abs(d))-1.) > 1.e-8:
        raise ArithmeticError("dual certificate")
    return direct, d


def first_shift(s, z, tolerance):
    """Меньший модуль разности по z для пересечения двух интервалов ±tolerance."""
    left, right = -DMM, DMM
    for target, slope in zip(s, z, strict=True):
        if slope == 0:
            if abs(target) > 2*tolerance:
                return np.nan
            continue
        lo, hi = sorted(((-2*tolerance-target)/slope, (2*tolerance-target)/slope))
        left, right = max(left, lo), min(right, hi)
    if left > right:
        return np.nan
    shift = float(np.clip(0., left, right))
    if max(abs(s+z*shift)) > 2*tolerance+1.e-9:
        raise ArithmeticError("overlap")
    return abs(shift)


def table():
    if hashlib.sha256(OLD.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != SHA:
        raise ValueError("published coefficients changed")
    df = pd.read_csv(OLD)
    keys = ["setup", "rr", "grid", "policy"]
    if len(df) != 2240 or df.duplicated(keys+["lead", "term"]).any():
        raise ValueError("row coverage")
    out = []
    for key, block in df.groupby(keys):
        leads = key[0].split("_")[1:]
        if set(leads) != set(block.lead):
            raise ValueError("lead assignment")
        for diff, field in [(1, "slope"), (2, "slope_x2")]:
            p = block.pivot(index="lead", columns="term", values=field).loc[leads]
            s = DML * p["V"].to_numpy()
            previous = np.inf
            for label, axes in (("fixed", []), ("z", ["z"]), ("xyz", list("xyz"))):
                b = DMM * p[axes].to_numpy()
                delta, shifts = gap(s, b)
                if delta > previous+1.e-8:
                    raise ArithmeticError("inclusion")
                previous = delta
                mat = np.c_[s, b]
                singular = np.linalg.svd(mat, compute_uv=False)
                rank = np.linalg.matrix_rank(mat)
                row = dict(zip(keys, key))
                row.update(derivative_step=diff, axes=label, channels=len(leads),
                           rank=rank, unknowns=mat.shape[1], max_fixed_mohm=max(abs(s)),
                           min_gap_mohm=delta, exact_alt=int(delta <= EPS),
                           separated=int(delta > 2*EPS), sigma_min_mohm=(
                               singular[-1] if rank == mat.shape[1] else 0.),
                           kappa=singular[0]/singular[-1] if rank == mat.shape[1] else np.nan)
                row["first_overlap_mm"] = (first_shift(s, p["z"].to_numpy(), EPS)
                                           if label == "z" else np.nan)
                for axis in "xyz":
                    row[axis+"_mm"] = DMM*shifts[axes.index(axis)] if axis in axes else 0.
                out.append(row)
    result = pd.DataFrame(out)
    if len(result) != 528:
        raise ValueError("incomplete")
    return result


def examples():
    # Только объёмные кривые. КДО и УО в мл, ФВ в процентах.
    q = np.array([0., .3, 1., .6, .1])
    curves = []
    for label, edv, sv in (("base", 140., 70.), ("offset", 175., 70.),
                           ("scaled", 140.*.8**3, 70.*.8**3)):
        v = edv-sv*q
        trace = (v[0]-v)/(v[0]-v[2])
        np.testing.assert_allclose(trace, q, atol=1.e-14)
        curves.append(dict(case=label, EDV_ml=edv, ESV_ml=edv-sv, SV_ml=sv,
                           EF_percent=100*sv/edv, max_diff_vs_base_ml=max(abs(v-v[0]+70*q))))
    return pd.DataFrame(curves)


def main():
    data = table()
    sub = data[data.derivative_step == 1]
    group = sub.groupby(["setup", "axes"], sort=True)
    robust = group.agg(conditions=("rr","size"), separated=("separated","sum"),
                       min_mohm=("min_gap_mohm","min"), max_mohm=("min_gap_mohm","max")).reset_index()
    if not (robust.conditions == 8).all():
        raise ValueError("conditions")
    for f, df in (("resolution",data), ("robustness",robust), ("volumes",examples())):
        df.to_csv(HERE/(f+".csv"), index=False, lineterminator="\n", float_format="%.11g")
    print(robust.pivot(index="setup", columns="axes", values="separated"))
    print(data.groupby(["derivative_step","axes"]).separated.sum())


if __name__ == "__main__":
    main()
