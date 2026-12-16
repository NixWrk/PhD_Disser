"""Descriptive deletion study on measured phases, no extrapolated or cyclic samples."""
from itertools import combinations, pairwise
from statistics import mean

from common import require


def span(x):
    values = tuple(x)
    return max(values) - min(values)


def interpolate(left, right, t):
    require(left.t < t < right.t, "interior targets only")
    return left.lv + (right.lv - left.lv) * ((t - left.t) / (right.t - left.t))


def links(frames):
    rows = []
    for a, b in pairwise(frames):
        require((a.subject, a.rr) == (b.subject, b.rr) and a.t < b.t, "cross-RR or reverse")
        x, y, h = b.old - a.old, b.lv - a.lv, b.h - a.h
        rows.append(dict(subject=a.subject, rr=a.rr, initial_pct=a.pct, final_pct=b.pct,
                         dt_ms=b.t - a.t, dLV_v1_ml=x, dLV_v2_ml=y, dH_ml=h,
                         opposite_versions=int(x * y < 0), opposite_H_LV_v2=int(h * y < 0)))
    return rows


def thinning(frames):
    """Keep both ends. Give each omitted interior target equal weight for each budget."""
    deletion(frames)
    n = len(frames)
    rows = []
    for budget in range(2, n):
        errors, old_errors, gaps = [], [], []
        for i in range(1, n - 1):
            eligible = [j for j in range(1, n - 1) if j != i]
            for others in combinations(eligible, budget - 2):
                left = frames[max(j for j in (0, *others) if j < i)]
                right = frames[min(j for j in (*others, n-1) if j > i)]
                target = frames[i]
                errors.append(abs(interpolate(left, right, target.t) - target.lv))
                w = (target.t - left.t) / (right.t - left.t)
                old_errors.append(abs((1 - w) * left.old + w * right.old - target.old))
                gaps.append(min(right.t - target.t, target.t - left.t))
        rows.append(dict(subject=frames[0].subject, rr=frames[0].rr,
                         retained=budget, targets=n-2, comparisons=len(errors),
                         both_gaps_ge140=sum(g >= 140 for g in gaps),
                         mae_v1_ml=mean(old_errors), mae_v2_ml=mean(errors),
                         worst_v2_ml=max(errors)))
    return rows


def deletion(frames):
    n = len(frames)
    require(n >= 3 and len({(f.subject, f.rr) for f in frames}) == 1, "one segment only")
    require(all(a.t < b.t and a.pct < b.pct for a, b in pairwise(frames)), "phase order")
    rows = []
    first, last = frames[0], frames[-1]
    measured_range = span(f.lv for f in frames)
    for i, f in enumerate(frames):
        retained = frames[:i] + frames[i+1:]
        retained_range = span(a.lv for a in retained)
        interior = 0 < i < n-1
        errors = dict(fixed_first_ml="", endpoints_ml="", neighbors_ml="")
        if interior:
            errors = dict(fixed_first_ml=abs(f.lv - first.lv),
                          endpoints_ml=abs(f.lv - interpolate(first, last, f.t)),
                          neighbors_ml=abs(f.lv - interpolate(frames[i-1], frames[i+1], f.t)))
        rows.append(dict(subject=f.subject, rr=f.rr, pct=f.pct, incident_transitions=1 + int(interior),
                         loss_range_ml=measured_range - retained_range, **errors))
    return rows


def summarize(frames):
    drops = deletion(frames)
    first, last = frames[0], frames[-1]
    interior = drops[1:-1]
    adjacent = list(pairwise(frames))
    all_pairs = list(combinations(frames, 2))
    changes = [(b.h - a.h, b.lv - a.lv, b.old - a.old) for a, b in adjacent]
    summary = dict(subject=first.subject, rr=first.rr, duration_ms=round(first.t * 100 / first.pct),
                   pct=" ".join(str(f.pct) for f in frames), n=len(frames),
                   span_ms=last.t - first.t, adjacent=len(adjacent),
                   min_step_ms=min(b.t - a.t for a, b in adjacent),
                   max_step_ms=max(b.t - a.t for a, b in adjacent),
                   short_adjacent=sum(b.t - a.t < 140 for a, b in adjacent),
                   pairs=len(all_pairs), pairs_ge140=sum(b.t - a.t >= 140 for a, b in all_pairs),
                   h_edge=sum(f.edge_h for f in frames), lv_edge_either=sum(f.edge_lv for f in frames),
                   outside_B_max_ml=max(f.outside for f in frames),
                   uncovered_H_min_ml=min(f.uncovered for f in frames),
                   uncovered_H_max_ml=max(f.uncovered for f in frames),
                   max_abs_LV_versions_ml=max(abs(f.lv - f.old) for f in frames),
                   max_abs_dLV_versions_ml=max(abs(b - c) for a, b, c in changes),
                   opposite_dLV_versions=sum(b * c < 0 for a, b, c in changes),
                   opposite_dH_dLV=sum(a * b < 0 for a, b, c in changes),
                   LV_range_ml=span(f.lv for f in frames),
                   max_loss_pct=max(drops, key=lambda x: x["loss_range_ml"])["pct"],
                   max_loss_ml=max(r["loss_range_ml"] for r in drops),
                   n_inside=len(interior),
                   **{"mae_" + k: mean(r[k] for r in interior)
                      for k in ("fixed_first_ml", "endpoints_ml", "neighbors_ml")})
    return summary, drops
