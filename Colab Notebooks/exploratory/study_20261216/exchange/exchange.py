"""Balances in ml over one interval. No calibration or electrical solver."""

from dataclasses import dataclass
from math import isclose, isfinite


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, context="balance"):
    require(isclose(x, y, rel_tol=0, abs_tol=1e-7), context)


def finite(*xs):
    require(all(isfinite(x) for x in xs), "non-finite input")


@dataclass(frozen=True)
class Flow:
    cava: float
    tricuspid: float
    pulmonary: float
    veins: float
    mitral: float
    aorta: float

    @property
    def small(self):
        return self.pulmonary - self.veins

    @property
    def large(self):
        return self.aorta - self.cava

    @property
    def chambers(self):
        return (
            self.cava - self.tricuspid,
            self.tricuspid - self.pulmonary,
            self.veins - self.mitral,
            self.mitral - self.aorta,
        )


def circulation(delta, extra_t=0.0, extra_m=0.0):
    """Minimum forward AV volumes plus arbitrary nonnegative increments."""
    ra, rv, la, lv = delta
    finite(*delta, extra_t, extra_m)
    require(min(extra_t, extra_m) >= 0, "negative increment")
    t = max(0.0, -ra, rv) + extra_t
    m = max(0.0, -la, lv) + extra_m
    q = Flow(ra + t, t, t - rv, la + m, m, m - lv)
    finite(*vars(q).values())
    for observed, implied in zip(delta, q.chambers, strict=True):
        close(observed, implied)
    close(q.large + q.small, -sum(delta))
    return q


def full_systole(ejected, ts, rr, pr, *, complete, uniform, closed, replenished):
    """Tikhomirov (4.4) interpreted in magnitudes. No half-volume shortcut."""
    finite(ejected, ts, rr, pr)
    require(
        all(x is True for x in (complete, uniform, closed, replenished)),
        "full-systole assumptions missing",
    )
    require(ejected > 0 and pr > 0 and 0 < ts < rr - pr, "invalid timing or volume")
    fraction = ts / (rr - pr)
    return fraction * ejected, (fraction - 1) * ejected


def storage(w0, w1, b0, net_low, net_high, *, lost=0.0, gained=0.0):
    """Tight endpoint limits on Δb and Δf under bounded net transfer and relabelling."""
    finite(w0, w1, b0, net_low, net_high, lost, gained)
    require(min(w0, w1) > 0 and 0 <= b0 <= w0, "invalid initial filling")
    require(0 <= lost <= w0 and 0 <= gained <= w1 and net_low <= net_high, "invalid bounds")
    # Optional relabelling amounts are independent bounds on the additive
    # transfer, not additional inflow if already included in the net flux.
    lo, hi = max(-b0, net_low - lost), min(w1 - b0, net_high + gained)
    require(lo <= hi, "infeasible storage")
    return (lo, hi), tuple((b0 + v) / w1 - b0 / w0 for v in (lo, hi))


def allocation(total, lows, highs):
    """Exact marginal intervals under one sum constraint. Not a Cartesian product."""
    finite(total, *lows, *highs)
    pairs = list(zip(lows, highs, strict=True))
    require(pairs and all(lo <= hi for lo, hi in pairs), "invalid regional limits")
    a, b = sum(lows), sum(highs)
    require(a <= total <= b, "infeasible total")
    return [(max(lo, total - (b - hi)), min(hi, total - (a - lo))) for lo, hi in pairs]


def relabel(supply, released, occupied):
    """Outer limits on W1 Δf for unknown f0. Also the distance for Δb=ΔW."""
    finite(supply, released, occupied)
    require(min(released, occupied) >= 0, "negative swept volume")
    dw = released - occupied
    low = supply - occupied - max(dw, 0)
    high = supply + released - min(dw, 0)
    # ΔW must equal supply + S, S in [-occupied, released].
    missing = max(0.0, supply - released, -occupied - supply)
    return low, high, missing


def rho_direction(df_low, df_high, *, blood_more_conductive=None):
    """Only for a time-invariant strictly monotone mixing law."""
    finite(df_low, df_high)
    require(df_low <= df_high, "reversed limits")
    if blood_more_conductive is None:
        return "unknown"
    require(type(blood_more_conductive) is bool, "undefined contrast")
    lo, hi = (-df_high, -df_low) if blood_more_conductive else (df_low, df_high)
    if lo > 0:
        return "+"
    if hi < 0:
        return "-"
    if lo == hi:
        return "0"
    if lo == 0:
        return ">=0"
    if hi == 0:
        return "<=0"
    return "both"


def relative_limit(f0, f1, *, more_conductive):
    """Signed open limit of Δρ/ρ0 for the parallel law with unknown contrast.

    The other limit is zero. No conductivities are assigned to either constituent.
    """
    finite(f0, f1)
    require(
        0 <= f0 <= 1 and 0 <= f1 <= 1 and type(more_conductive) is bool,
        "unknown phase fractions or contrast sign",
    )
    if f0 == f1:
        return 0.0
    numerator, denominator = (f0 - f1, f1) if more_conductive else (f1 - f0, 1 - f1)
    return numerator / denominator if denominator else float("inf")


def direct_bounds(q0, q1, x0, x2, room):
    """X is a parallel branch with no intermediate external store.

    Intersect forward reachability from x0 and backward reachability from x2.
    Preserve inconsistent bounds so that the discrepancy can be audited.
    """
    finite(x0, x2, room, *vars(q0).values(), *vars(q1).values())
    require(
        min(x0, x2, room) >= 0
        and all(q.mitral == q.tricuspid == 0 and min(q.aorta, q.cava) >= 0 for q in (q0, q1)),
        "invalid direct path",
    )
    forward = max(0.0, x0 - q0.cava), min(room, x0 + q0.aorta)
    both = max(forward[0], x2 - q1.aorta), min(forward[1], x2 + q1.cava)
    return forward, both


def common_pulse(flows):
    """Largest common opposite step of three systemic branches and one pulmonary."""
    require(len(flows) == 2, "two successive intervals required")
    limits = []
    for q in flows:
        finite(*vars(q).values())
        require(q.tricuspid == q.mitral == 0, "AV closure required")
        limits += [q.aorta / 3, q.cava / 3, q.pulmonary, q.veins]
    step = min(limits)
    require(step > 0, "missing two-sided capacity")
    return step


def route(q, step, dx):
    """Feasible witness. 'other' contains the rest of the respective circuit."""
    finite(step, dx, *vars(q).values())
    i, o = max(step, 0.0), max(-step, 0.0)
    branches = {j: (i, o) for j in ("soft", "fat", "arms", "lung")}
    branches["other_large"] = q.aorta - 3 * i, q.cava - 3 * o
    branches["other_small"] = q.pulmonary - i, q.veins - o
    require(all(min(a, b) >= -1e-12 for a, b in branches.values()), "flow budget")
    delta = {j: a - b for j, (a, b) in branches.items()}
    # A separate, unlabelled pool X inside H communicates with the large reservoir.
    delta["other_large"] -= dx
    close(sum(delta.values()) + dx + sum(q.chambers), 0.0)
    return branches, delta


def capacity(changes, increments):
    """Smallest initial blood volume and corresponding minimum initial capacity."""
    b, w, lower, spare = 0.0, 0.0, 0.0, 0.0
    for db, dw in zip(changes, increments, strict=True):
        finite(db, dw)
        b += db
        w += dw
        lower = max(lower, -b)
        spare = max(spare, b - w)
    return lower, lower + spare
