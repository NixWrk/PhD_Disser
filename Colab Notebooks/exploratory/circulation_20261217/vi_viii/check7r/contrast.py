"""Разности в мОм, знаки и чувствительность к сетке и квадратуре."""
import math
from itertools import combinations

if __package__:
    from .catalog import GRID, close, controls, number, require
else:
    from catalog import GRID, close, controls, number, require

# Защита сравнения с границей при вычитании почти равных Z в Ом.
ROUND_MOHM = 1e-9


def dependencies(pairs):
    """Каждая дальняя пара равна сумме последовательных приращений."""
    for p in pairs.values():
        group = [q for q in pairs.values() if q["anchor"] == p["anchor"]]
        basis = [q for q in group if q["steps"] == 1 and
                 p["start"] <= q["start"] and q["stop"] <= p["stop"]]
        require(len(basis) == p["steps"] and all(x["b"] == y["a"]
                for x, y in zip(basis, basis[1:])), "pair_basis")
        close(math.fsum(q["dH_ml"] for q in basis), p["dH_ml"], "sum_volume")
        close(math.fsum(q["dt_ms"] for q in basis), p["dt_ms"], "sum_time")
        shared = [q["pair"] for q in group if q != p and {p["a"], p["b"]} & {q["a"], q["b"]}]
        yield dict(pair=p["pair"], basis="|".join(q["pair"] for q in basis),
                   shared_frames="|".join(shared), n_shared=len(shared))


def delta(a, b):
    dz = number(1000 * (b["z_ohm"] - a["z_ohm"]))
    close(dz, b["dz_mohm"] - a["dz_mohm"], "delta_closure", 3e-8)
    return dz


def sign(x):
    return int(x > 0) - int(x < 0)


def error_metrics(real, model):
    error = number(model - real)
    return dict(model_mohm=model, error_mohm=error, abs_error_mohm=abs(error),
                model_sign=sign(model), opposite=int(sign(model)*sign(real) < 0),
                overlap=int(abs(error) <= 2 + ROUND_MOHM),
                boundary=int(abs(abs(error)-2) <= ROUND_MOHM))


def contrasts(pairs, real, approx, lead):
    """Отсутствующее состояние не заменяется нулём или откликом другой формы."""
    for p in pairs:
        if p["a"] not in real or p["b"] not in real:
            continue
        a, b = real[p["a"]][lead], real[p["b"]][lead]
        ref = delta(a, b)
        actual = b["actual_ml"] - a["actual_ml"]
        row = dict(pair=p["pair"], lead=lead, real_mohm=ref, real_sign=sign(ref),
                   real_dh_ml=actual, real_dh_error_ml=actual-p["dH_ml"])
        yield dict(row, variant="real", kind="real")
        if p["steps"] != 1 or not approx:
            continue
        prefix = p["pair"] + "__"
        for c in controls(p):
            first, last = prefix + c["base"], prefix + c["variant"]
            if not c["scheduled"] or first not in approx or last not in approx:
                continue
            x, y = approx[first][lead], approx[last][lead]
            model = delta(x, y)
            dv = y["actual_ml"] - x["actual_ml"]
            yield dict(row, variant=c["variant"], kind=c["kind"],
                       model_dh_ml=dv, model_dh_error_ml=dv-(y["target_ml"]-x["target_ml"]),
                       **error_metrics(ref, model))


def check_duplicates(pairs, real, approx, leads):
    """Одинаковая исходная и конечная маски должны дать те же Z во всех отведениях."""
    worst = 0.
    for p in pairs:
        if p["steps"] != 1:
            continue
        for variant, phase in (("native_0", p["a"]), ("native_VTRD", p["b"])):
            key = p["pair"] + "__" + variant
            if phase in real and key in approx:
                for lead in leads:
                    x, y = real[phase][lead], approx[key][lead]
                    close(x["actual_ml"], y["actual_ml"], "native_volume")
                    worst = max(worst, abs(x["z_ohm"]-y["z_ohm"]))
    require(worst < 1e-7, "native_identity")
    return worst


def spreads(values):
    def max_diff(axis):
        return max(abs(values[i] - values[j]) for i, j in combinations(GRID, 2)
                   if i[axis] == j[axis])
    return max(values.values()) - min(values.values()), max_diff(1), max_diff(0)


def numerical(rows):
    """Одна пара, одно отведение, одно правило замещения и одна форма."""
    main = rows.get((2, 4096))
    result = dict(n=len(rows), missing="|".join(f"L{level}Q{q}" for level, q in GRID
                                               if (level, q) not in rows))
    if main is not None:
        for field in ("real_mohm", "model_mohm", "error_mohm", "overlap"):
            if field in main:
                result["main_"+field] = main[field]
    if set(rows) != set(GRID):
        return dict(result, decision="incomplete")
    fields = ("real",) if main["kind"] == "real" else ("real", "model", "error")
    for x in fields:
        values = {k: row[x+"_mohm"] for k, row in rows.items()}
        for name, value in zip(("range", "mesh", "quad"), spreads(values), strict=True):
            result[x+"_"+name+"_mohm"] = value
        result[x+"_sign_stable"] = int(len(set(map(sign, values.values()))) == 1)
    if main["kind"] == "real":
        return dict(result, decision="reference")
    result["overlap_stable"] = int(len({r["overlap"] for r in rows.values()}) == 1)
    spread = result["real_range_mohm"] + result["model_range_mohm"]
    result["spread_mohm"] = spread
    result["above_spread"] = int(min(r["abs_error_mohm"] for r in rows.values())
                                 > spread + ROUND_MOHM and result["error_sign_stable"])
    result["threshold_clear"] = int(result["overlap_stable"] and
                                    min(abs(r["abs_error_mohm"]-2) for r in rows.values())
                                    > spread + ROUND_MOHM)
    if main["kind"] == "identity":
        return dict(result, decision="identity")
    return dict(result, decision="above_spread" if result["above_spread"] else "unresolved")
