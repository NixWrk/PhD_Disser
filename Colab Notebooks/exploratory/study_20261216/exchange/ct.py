"""Independent arithmetic checks of masks, circulation and moving supports."""

from collections import defaultdict
from itertools import pairwise
from math import fsum

from exchange import (
    capacity,
    circulation,
    close,
    common_pulse,
    direct_bounds,
    finite,
    relabel,
    relative_limit,
    require,
    rho_direction,
    route,
)
from inputs import table, unique

PHASES = {"1": [14, 23, 33, 43, 53, 62, 72, 82, 92], "2": [1, 11, 21]}
POLICIES = ("soft", "nearest")
REGIONS = ("soft", "fat", "arms", "lung")


def phase(r):
    require(
        r["H_version"] == "v2" and r["labels_status"].endswith("pending_manual_review"),
        "mask status",
    )
    for key in ("chambers_overlap_ml", "BM_overlap_in_ml"):
        close(float(r[key]), 0, "overlap")
    p = {s: float(r[s + "_in_ml"]) for s in ("RA", "RV", "LA", "LV", "M", "B")}
    p.update(H=float(r["H_ml"]), U=float(r["residual_ml"]), t=float(r["t_ms"]), pct=int(r["pct"]))
    finite(*p.values())
    require(min(p.values()) >= 0 and p["H"] > 0, "invalid compartment")
    close(fsum(p[c] for c in ("RA", "RV", "LA", "LV")), p["B"])
    close(p["H"], p["B"] + p["M"] + p["U"])
    return p


def check_x(p, x):
    require(-1e-7 <= x <= p["U"] + 1e-7, "unlabelled pool outside residual")


def alternatives(phases):
    n_min = max(p["M"] for p in phases)
    n = min(p["H"] - p["B"] for p in phases)
    f_min = max(p["B"] / p["H"] for p in phases)
    f_max = min(1 - p["M"] / p["H"] for p in phases)
    f0 = 1 - n / phases[0]["H"]
    require(n_min <= n and f_min <= f0 <= f_max, "incompatible constant paths")
    for p in phases:
        # X inside the residual is additional blood, not a second copy of B.
        p["X"] = p["H"] - n - p["B"]
        p["flat"] = f0 * p["H"] - p["B"]
        check_x(p, p["X"])
        check_x(p, p["flat"])
    a, b = phases[:2]
    close(a["flat"], a["X"])
    df_n = (b["B"] + b["X"]) / b["H"] - f0
    df_alt = (b["B"] + b["U"]) / b["H"] - f0
    require(df_n < 0 < df_alt, "opposite paths not supported")
    return dict(
        N_min=n_min,
        N_max=n,
        f_min=f_min,
        f_max=f_max,
        f0=f0,
        X0=a["X"],
        X1_N=b["X"],
        X1_flat=b["flat"],
        X1_high=b["U"],
        df_N_pp=100 * df_n,
        df_high_pp=100 * df_alt,
        threshold_ml=b["flat"] - b["X"],
        N_rho_limit_pct=100 * relative_limit(f0, f0 + df_n, more_conductive=True),
        high_rho_limit_pct=100 * relative_limit(f0, f0 + df_alt, more_conductive=True),
    )


def boundary(row, rule, dh):
    require(float(row["conflict_ml"]) == 0, "geometry conflict")
    by_tissue = {
        j: tuple(float(row[f"{rule}_{key}_{j}_ml"]) for key in ("released", "occupied"))
        for j in ("soft", "fat", "lung")
    }
    for i, key in enumerate(("released_ml", "occupied_ml")):
        close(sum(pair[i] for pair in by_tissue.values()), float(row[key]))
    dw = {j: r - o for j, (r, o) in by_tissue.items()}
    dw["arms"] = 0.0
    close(sum(dw.values()), -dh)
    return dw, by_tissue["lung"]


def direct(seq, steps, alt):
    a, b, c = seq[:3]
    x0, x2 = max(a["X"], 0.0), max(c["X"], 0.0)
    first, both = direct_bounds(steps[0][0], steps[1][0], x0, x2, b["U"])
    lo, hi = both
    q0, q1 = steps[0][0], steps[1][0]
    # Free X2 in [0,U2] instead of imposing a common endpoint N.
    free_max = min(first[1], c["U"] + q1.cava)
    require(first[0] < b["flat"] < free_max, "first step sign")
    # Same N at the two ends: lo=max(0,p-N), hi=min(U1,q-N).
    v0, v1, v2 = (p["H"] - p["B"] for p in (a, b, c))
    p = max(v0 - q0.cava, v2 - q1.aorta)
    q = min(v0 + q0.aorta, v2 + q1.cava)
    left, right = max(alt["N_min"], p - b["U"]), min(alt["N_max"], q)
    beta = b["H"] / a["H"]
    envelope = []
    if p <= q and left <= right:
        for n in (left, right, p, q - b["U"]):
            if left <= n <= right:
                flat = v1 - beta * n
                edges = max(0.0, p - n), min(b["U"], q - n)
                envelope.extend(100 * (x - flat) / b["H"] for x in edges)
    return dict(
        X0=x0,
        X2=x2,
        X1_flat=b["flat"],
        forward_low=first[0],
        forward_high=first[1],
        free_end_high=free_max,
        low=lo,
        high=hi,
        feasible=int(lo <= hi),
        gap_ml=max(0.0, lo - hi),
        N_allowed=int(lo <= b["X"] <= hi),
        df_low_pp=100 * (lo - b["flat"]) / b["H"] if lo <= hi else "",
        df_high_pp=100 * (hi - b["flat"]) / b["H"] if lo <= hi else "",
        all_N_low_pp=min(envelope) if envelope else "",
        all_N_high_pp=max(envelope) if envelope else "",
        supply_gap_ml=max(0.0, p - q),
    )


def witnesses(steps, increments, output, key):
    # First two consecutive sign-compatible intervals of one R–R only.
    q0, q1 = steps[0][0], steps[1][0]
    h = common_pulse([q0, q1])
    totals = []
    histories = []
    for sign in (-1, 1):
        a, b = [route(q, sign * s * h, dx) for (q, dx), s in zip(steps[:2], (1, -1), strict=True)]
        totals.append(
            {j: tuple(x + y for x, y in zip(a[0][j], b[0][j], strict=True)) for j in a[0]}
        )
        histories.append([a[1], b[1]])
    for j in totals[0]:
        for x, y in zip(totals[0][j], totals[1][j], strict=True):
            close(x, y, "different cumulative supply or drainage")
        close(sum(t[j] for t in histories[0]), sum(t[j] for t in histories[1]))
    # Both alternatives must start with the same stores. A fixed-size outside
    # reservoir must accommodate both extrema over both histories.
    reserves = {}
    for j in ("other_large", "other_small"):
        limits = [capacity([t[j] for t in history], [0.0, 0.0]) for history in histories]
        initial = max(s[0] for s in limits)
        reserves[j + "_b0_min"] = initial
        reserves[j + "_W0_min"] = initial + max(w - b for b, w in limits)
    for rule in POLICIES:
        bounds = {}
        for j in REGIONS:
            dw = [row[j] for row in increments[rule][:2]]
            # b0=h. Each path alone may need a different minimum b0.
            spare = 0.0
            for history in histories:
                changes = [r[j] for r in history]
                b0, w0 = capacity(changes, dw)
                require(b0 <= h, "insufficient initial storage")
                spare = max(spare, w0 - b0)
            bounds[j + "_W0_gt"] = max(h + spare, abs(dw[0]))
        output.append(dict(**key, policy=rule, h_ml=h, **bounds, **reserves))


def analyse():
    data = table("phases")
    require(len(data) == 24, "phase count")
    inside = [r for r in table("changes") if r["scope"] == "inside"]
    old = unique(inside, "version", "rr", "start", "stop")
    fractions = unique(table("fractions"), "version", "rr", "start", "stop")
    edge = unique(table("boundary"), "rr", "start", "stop")
    require(len(old) == len(fractions) == 20 and len(edge) == 10, "transition count")
    out = defaultdict(list)
    for version in ("v1", "v2"):
        for rr, pct in PHASES.items():
            seq = sorted(
                (phase(r) for r in data if (r["version"], r["rr"]) == (version, rr)),
                key=lambda r: r["pct"],
            )
            require([r["pct"] for r in seq] == pct, "cross-RR or missing phase")
            key = dict(version=version, rr=rr)
            alt = alternatives(seq)
            out["paths"].append(dict(**key, start=pct[0], middle=pct[1], end=pct[-1], **alt))
            steps, increments = [], defaultdict(list)
            for a, b in pairwise(seq):
                pair = rr, str(a["pct"]), str(b["pct"])
                previous = old[(version, *pair)]
                check = fractions[(version, *pair)]
                geo = edge[pair]
                dt = b["t"] - a["t"]
                require(0 < dt < float(geo["resolution_ms"]), "time resolution")
                close(dt, float(geo["dt_ms"]))
                close(dt, float(previous["dt_ms"]))
                d = {s: b[s] - a[s] for s in ("RA", "RV", "LA", "LV", "H", "B", "X")}
                close(d["H"], float(geo["dH_ml"]))
                close(d["X"], d["H"] - d["B"])
                for c in ("RA", "RV", "LA", "LV", "H", "B"):
                    close(d[c], float(previous["d" + c]), "chamber cross-check")
                df = d["H"] * alt["N_max"] / (a["H"] * b["H"])
                # fixed_high refers to the upper bound on N.
                close(df, float(check["fixed_high"]))
                lo = b["B"] / b["H"] - (a["B"] + a["U"]) / a["H"]
                hi = (b["B"] + b["U"]) / b["H"] - a["B"] / a["H"]
                close(lo, float(previous["df_min"]))
                close(hi, float(previous["df_max"]))
                q = circulation(tuple(d[c] for c in ("RA", "RV", "LA", "LV")))
                steps.append((q, d["X"]))
                closed = q.tricuspid == q.mitral == 0
                require(closed == bool(int(previous["candidate"])), "valve sign screen")
                interval = dict(**key, start=a["pct"], stop=b["pct"])
                out["flows"].append(
                    dict(
                        **interval,
                        dt_ms=dt,
                        dH=d["H"],
                        dB=d["B"],
                        dX_N=d["X"],
                        df_free_low_pp=100 * lo,
                        df_free_high_pp=100 * hi,
                        df_N_pp=100 * df,
                        T_min=q.tricuspid,
                        M_min=q.mitral,
                        closed_possible=int(closed),
                        C=q.cava if closed else "",
                        P=q.pulmonary if closed else "",
                        V=q.veins if closed else "",
                        A=q.aorta if closed else "",
                        small=q.small if closed else "",
                        large=q.large if closed else "",
                        large_outside_N=q.large - d["X"] if closed else "",
                    )
                )
                for rule in POLICIES:
                    dw, (released, occupied) = boundary(geo, rule, d["H"])
                    increments[rule].append(dw)
                    if not closed:
                        continue
                    lower, upper, gap = relabel(q.small, released, occupied)
                    out["lung"].append(
                        dict(
                            **interval,
                            policy=rule,
                            small=q.small,
                            dW_soft=dw["soft"],
                            dW_fat=dw["fat"],
                            dW_lung=dw["lung"],
                            released=released,
                            occupied=occupied,
                            mismatch=q.small - dw["lung"],
                            gap=gap,
                            Wdf_lo=lower,
                            Wdf_hi=upper,
                            rho_if_contrast=rho_direction(lower, upper, blood_more_conductive=True),
                        )
                    )
            short = dict(**key, start=pct[0], middle=pct[1], end=pct[2])
            out["direct"].append(dict(**short, **direct(seq, steps, alt)))
            witnesses(steps, increments, out["witnesses"], short)
    return dict(out)
