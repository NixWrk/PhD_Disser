"""СКТ2.1/2.3. Retrospective chamber-volume diagnostics, never an electrical solver."""
from __future__ import annotations

import csv
import hashlib
import io
import math
from itertools import pairwise
from pathlib import Path
from statistics import fmean
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "cardiac" / "phases.csv"
PIN = "4a30e75b93bb3c6764ba80e9e6e573ee8311788dd051c8f237a0ec0c600b958b"
STATUS = "exploratory_hypothesis_not_validated"
CH = ("LV", "RV", "LA", "RA")
GRID = {1: (14, 23, 33, 43, 53, 62, 72, 82, 92), 2: (1, 11, 21)}
EPS = 1e-7   # ml, ms or dimensionless, only for CSV rounding
METHODS = ("zero", "half_H", "half_B", "half_V", "uniform_H", "uniform_B")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    require(abs(x - y) < EPS, "Inconsistent inputs or failed conservation identity")


def load():
    raw = SOURCE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PIN, "Unreviewed phase table")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    groups = {}
    for row in rows:
        k = row["version"], int(row["rr"])
        p = int(row["pct"])
        require(row["status"] == STATUS and row["H_version"] == "v2" and
                row["labels_status"] == "automatic_segmentation_pending_manual_review" and
                row["H_status"] == "automatic_products_pending_manual_review", "Provenance")
        table = groups.setdefault(k, {})
        require(p not in table, "Duplicate phase")
        x = {name[:-3]: float(value) for name, value in row.items()
             if name.endswith(("_ml", "_ms")) and "_minus_product" not in name}
        require(all(math.isfinite(v) and v >= 0 for v in x.values()), "Invalid measurement")
        require(x["H"] > 0 and x["B_in"] > 0 and x["M_in"] > 0, "Empty label")
        require(x["chambers_overlap"] == x["BM_overlap"] == 0, "Overlapping labels")
        for organ in (*CH, "B", "M"):
            close(x[organ], x[organ + "_in"] + x[organ + "_out"])
        for suffix in ("", "_in"):
            close(x["B" + suffix], sum(x[c + suffix] for c in CH))
        close(x["H"], x["B_in"] + x["M_in"] + x["residual"])
        close(x["t"], x["rr"] * p / 100)
        table[p] = x
    require(set(groups) == {(v, r) for v in ("v1", "v2") for r in GRID}, "Missing series")
    for (_, rr), table in groups.items():
        require(tuple(sorted(table)) == GRID[rr], "Missing phase")
        for p, x in table.items():
            for field in ("H", "t", "resolution", "rr"):
                close(x[field], groups["v2", rr][p][field])
            close(x["rr"], table[GRID[rr][0]]["rr"])
            close(x["resolution"], table[GRID[rr][0]]["resolution"])
            require(abs(x["resolution"] - 140) < 1e-5, "Resolution")
    return groups


def complete_systole(delta_b, rr, pr, systole):
    """Eq. 4.4 plus equal net ventricular losses. Not for partial transitions."""
    require(all(math.isfinite(x) for x in (delta_b, rr, pr, systole))
            and 0 < systole < rr - pr <= rr and delta_b <= 0, "Invalid full-systole model")
    return delta_b / (2 * (1 - systole / (rr - pr)))


def limits(x):
    """Unknown blood volume in the residual is allowed between zero and residual."""
    b, m, h = x["B_in"], x["M_in"], x["H"]
    return b / h, (h - m) / h


def constant_nonblood(table):
    """Range of constant non-blood volume compatible with every phase of one cycle."""
    lower = max(x["M_in"] for x in table.values())
    upper = min(x["H"] - x["B_in"] for x in table.values())
    return lower, upper


def segments(table, suffix):
    out = []
    for p, q in pairwise(sorted(table)):
        a, b = table[p], table[q]
        dt = b["t"] - a["t"]
        require(dt > 0, "Time order")
        l, r, la, ra = (b[c + suffix] - a[c + suffix] for c in CH)
        db, dh = b["B" + suffix] - a["B" + suffix], b["H"] - a["H"]
        da, dv = la + ra, l + r
        close(db, dv + da)
        # Signs screen only. Neither valve state nor true ejection timing is known.
        candidate = l < 0 and r < 0 and la > 0 and ra > 0
        out.append(dict(start=p, stop=q, dt_ms=dt, below_resolution=int(dt < a["resolution"]),
                        candidate=int(candidate), dH=dh, dB=db, dA=da, dV=dv,
                        dLV=l, dRV=r, dLA=la, dRA=ra,
                        qA_ml_s=1000 * da / dt, dLV_pct=100 * l / a["LV" + suffix],
                        dH_pct=100 * dh / a["H"], dB_pct=100 * db / a["B" + suffix]))
    return out


def evaluate(rows):
    selected = [x for x in rows if x["candidate"]]
    require(len(selected) >= 2 and all(u["stop"] == v["start"] for u, v in pairwise(selected)),
            "No contiguous block for uniform-rate comparison")
    for row in rows:
        h, b, v, l, a = (row[key] for key in ("dH", "dB", "dV", "dLV", "dA"))
        # Decompose half-H error into outside-chamber, atrial and ventricular imbalance terms.
        close(h/2 - l, (h-b)/2 + a/2 + (row["dRV"]-l)/2)
        row.update(half_H=h/2, half_B=b/2, half_V=v/2, zero=0.0, uniform_H=None,
                   uniform_B=None, uniform_A=None)
        if row["candidate"]:
            rest = [t for t in selected if t is not row]
            # Retrospective, time-weighted mean from other transitions in this R-R.
            estimate = sum(t["dA"] for t in rest) / sum(t["dt_ms"] for t in rest) * row["dt_ms"]
            row.update(uniform_A=estimate, uniform_H=(h-estimate)/2,
                       uniform_B=(b-estimate)/2)
        for key in METHODS:
            row["err_" + key] = None if row[key] is None else row[key] - l
    return selected


def metrics(values, method):
    e = [x["err_" + method] for x in values]
    require(all(x is not None for x in e), "Inapplicable method")
    return dict(method=method, n=len(e), bias_ml=fmean(e), mae_ml=fmean(map(abs, e)),
                rmse_ml=math.sqrt(fmean(x*x for x in e)), max_abs_ml=max(map(abs, e)),
                opposite=sum(x[method] * x["dLV"] < 0 for x in values),
                predicted_zero=sum(x[method] == 0 for x in values))


def timing_bound(t, y):
    """Minimum common absolute ordinate error for a nondecreasing line, time fixed."""
    require(len(t) == len(y) >= 2 and all(math.isfinite(a) for a in (*t, *y))
            and all(a < b for a, b in pairwise(t)), "Invalid times")
    pairs = [(t[j]-t[i], y[j]-y[i]) for j in range(len(t)) for i in range(j)]
    # For all pairs i,j: (dy-2e)/dt <= q <= (dy+2e)/dt, q >= 0.
    err = max(0.0, max(-dy/2 for dt, dy in pairs),
              max((dy1*dt2-dy2*dt1) / (2*(dt1+dt2))
                  for dt1, dy1 in pairs for dt2, dy2 in pairs))
    q = max(0.0, max((dy - 2*err) / dt for dt, dy in pairs))
    intercept = max(yi - q*ti - err for ti, yi in zip(t, y))
    close(max(abs(yi - q*ti - intercept) for ti, yi in zip(t, y)), err)
    return err, q


def lv_paths(losses, total_left, lv0, rv0):
    """Both sharp cumulative LV loss bounds attained by single paths over the whole block."""
    require(losses and all(math.isfinite(x) and x >= 0 for x in (*losses, lv0, rv0, total_left)),
            "Invalid chamber loss")
    total = sum(losses)
    require(total_left <= lv0 and -EPS <= total-total_left <= rv0+EPS, "Infeasible split")
    cumulative = 0.0
    for loss in (0.0, *losses):
        cumulative += loss
        small = max(0.0, total_left - (total - cumulative))
        large = min(total_left, cumulative)
        yield lv0-large, lv0-small, rv0-(cumulative-large), rv0-(cumulative-small)



def share_bounds(losses, left):
    """Conditional sensitivity: keep each LV share within this block's observed range."""
    require(len(losses) == len(left) > 1 and
            all(0 < x < y for x, y in zip(left, losses)), "Need strictly positive net losses")
    shares = [l / v for l, v in zip(left, losses)]
    lo, hi = min(shares), max(shares)
    remaining = sum(left) - lo*sum(losses)
    capacity = (hi-lo)*sum(losses)
    cumulative = 0.0
    for dv in (0.0, *losses):
        cumulative += dv
        upper = lo*cumulative + min(remaining, (hi-lo)*cumulative)
        lower = lo*cumulative + max(0.0, remaining - (capacity - (hi-lo)*cumulative))
        yield lo, hi, upper, lower


def outputs(groups):
    fractions, changes, summary, paths, rates, sensitivity = [], [], [], [], [], []
    for (version, rr), table in sorted(groups.items()):
        group = dict(version=version, rr=rr)
        lo, hi = constant_nonblood(table)
        for pct, x in sorted(table.items()):
            lower, upper = limits(x)
            first = table[GRID[rr][0]]
            prev_half = first["H"]/2
            fractions.append(dict(**group, pct=pct, f_min=lower, f_max=upper,
                                  f_labelled=x["B_in"]/(x["M_in"] + x["B_in"]),
                                  nonblood_low_ml=lo, nonblood_high_ml=hi,
                                  feasible=int(lo <= hi),
                                  f_const_min=1-hi/x["H"] if lo <= hi else None,
                                  f_const_max=1-lo/x["H"] if lo <= hi else None,
                                  half_start_feasible=int(lo <= prev_half <= hi)))
        for suffix, scope in (("", "raw"), ("_in", "inside")):
            key = dict(**group, scope=scope)
            rows = segments(table, suffix)
            selected = evaluate(rows)
            for x in rows:
                a, b = table[x["start"]], table[x["stop"]]
                if suffix:
                    low_a, high_a = limits(a)
                    low_b, high_b = limits(b)
                    x.update(df_min=low_b-high_a, df_max=high_b-low_a,
                             df_none=low_b-low_a, df_all=high_b-high_a)
                else:
                    x.update(df_min=None, df_max=None, df_none=None, df_all=None)
                changes.append(dict(**key, **x))
            for domain, subset, methods in (("all", rows, METHODS[:4]),
                                             ("signs", selected, METHODS)):
                for method in methods:
                    summary.append(dict(**key, domain=domain, **metrics(subset, method)))
            phases = [selected[0]["start"]] + [row["stop"] for row in selected]
            times = [table[p]["t"] for p in phases]
            data = {c: [table[p][c+suffix] for p in phases] for c in CH}
            data["A"] = [la+ra for la, ra in zip(data["LA"], data["RA"])]
            for atrium in ("LA", "RA", "A"):
                y = data[atrium]
                err, q = timing_bound(times, y)
                slopes = [1000*(b-a)/(t-s) for (a, b), (s, t) in
                          zip(pairwise(y), pairwise(times))]
                rates.append(dict(**key, first=phases[0], last=phases[-1],
                                  duration_ms=times[-1]-times[0], chamber=atrium,
                                  min_ml_s=min(slopes), max_ml_s=max(slopes),
                                  min_error_ml=err, minimax_rate_ml_s=q*1000,
                                  mean_ml_s=1000*(y[-1]-y[0])/(times[-1]-times[0])))
            losses = [-row["dV"] for row in selected]
            lv, rv = data["LV"], data["RV"]
            for i, (l1, l2, r1, r2) in enumerate(lv_paths(losses, lv[0]-lv[-1], lv[0], rv[0])):
                close(l1+r1, lv[i]+rv[i])
                close(l2+r2, lv[i]+rv[i])
                require(l1-EPS <= lv[i] <= l2+EPS, "Reference outside interval")
                paths.append(dict(**key, pct=phases[i], early_LV=l1, early_RV=r1,
                                  late_LV=l2, late_RV=r2, LA=data["LA"][i], RA=data["RA"][i],
                                  span_ml=l2-l1, lower_bound_ml=(l2-l1)/2))
            y = data["A"]
            # With A fixed and strictly increasing, a straight A(t) also has straight t(A).
            time_error, _ = timing_bound(y, times)
            for i, (low, high, large, small) in enumerate(
                    share_bounds(losses, [-x["dLV"] for x in selected])):
                require(small-EPS <= lv[0] - lv[i] <= large+EPS, "Share interval")
                removed_error = None
                if 0 < i < len(phases)-1:
                    removed_error, _ = timing_bound(times[:i]+times[i+1:], y[:i]+y[i+1:])
                sensitivity.append(dict(**key, pct=phases[i], share_min=low, share_max=high,
                                        early_LV=lv[0]-large, early_RV=rv[0]-sum(losses[:i])+large,
                                        late_LV=lv[0]-small, late_RV=rv[0]-sum(losses[:i])+small,
                                        span_ml=max(0.0, large-small), time_error_ms=time_error,
                                        omitted_error_ml=removed_error))
    return {"composition": fractions, "changes": changes, "summary": summary,
            "paths": paths, "rates": rates, "sensitivity": sensitivity}


def serialize(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=[*rows[0], "status"], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(row.keys() == rows[0].keys(), "Schema mismatch")
        writer.writerow(dict({k: format(x, ".12g") if isinstance(x, float) else x
                              for k, x in row.items()}, status=STATUS))
    return stream.getvalue().encode("utf-8")


def main():
    require(sys.argv[1:] in ([], ["--write"]), "Use --write only for missing files")
    for name, rows in outputs(load()).items():
        target = HERE / (name + ".csv")
        data = serialize(rows)
        if sys.argv[1:] and not target.exists():
            with target.open("xb") as f:
                f.write(data)
        require(data == target.read_bytes().replace(b"\r\n", b"\n"), f"Mismatch: {target.name}")
        print(target.name, len(rows), hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
