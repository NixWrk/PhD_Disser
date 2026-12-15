"""Numerical core. Only named columns, boxes and retained scalar equations reach fit()."""
import os
import sys
from itertools import chain
from math import fsum, sqrt
from statistics import fmean

from catalog import CT, PARENTS, require, subsets, verify

verify()
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(CT / "intervals"))
import numpy as np
from projection import Polytope, NumericalError

EPS = 1e-7  # rounding of published interval endpoints, not an observation tolerance


def collapse(groups, box, coeff):
    parts = [g.split("+") for g in groups]
    flat = list(chain.from_iterable(parts))
    require(len(flat) == len(set(flat)) and groups[0] == "V", "duplicated column")
    # Equality of log changes uses the intersection, not the union of bounds.
    limits = [[max(box[k][0] for k in part), min(box[k][1] for k in part)] for part in parts]
    require(all(lo <= 0 <= hi and hi > lo for lo, hi in limits), "invalid common interval")
    matrix = {c: [fsum(row[k] for k in part) for part in parts] for c, row in coeff.items()}
    return limits, matrix


def fit(groups, box, rows):
    """No phase indices, setup, reference data or hidden rows."""
    model = Polytope([r[0] for r in rows], box, [r[1] for r in rows], [r[2] for r in rows])
    scaled = model.A * model.rad
    weighted = scaled / model.tau[:, None]
    require(np.isfinite(weighted).all(), "overflow of channel weights")
    singular = np.linalg.svd(weighted, compute_uv=False)
    nuisance = weighted[:, 1:]
    rank = int(np.linalg.matrix_rank(weighted)) if weighted.size else 0
    data = dict(rank=rank, singular=singular.tolist(), columns=list(groups),
                nuisance_rank=int(np.linalg.matrix_rank(nuisance)) if nuisance.size else 0)
    try:
        span = model.first()
    except NumericalError:
        return dict(data, status="numerical"), None
    if span is None:
        return dict(data, status="empty"), None
    for side, endpoint in zip(("low", "high"), (span.low, span.high)):
        prediction = model.A @ endpoint.x
        data[side] = dict(value=endpoint.value, x=list(endpoint.x),
                          active=[groups[int(t[:-1])] + t[-1] for t in endpoint.active_box],
                          rows=list(endpoint.active_rows), prediction=prediction.tolist(),
                          residual=(prediction - model.y).tolist())
    return dict(data, status="ok", width=span.width, edge=bool(
        span.low.active_box or span.high.active_box)), model


def within(smaller, bigger):
    if smaller["status"] == "ok" and bigger["status"] != "numerical":
        require(bigger["status"] == "ok" and
                smaller["low"]["value"] >= bigger["low"]["value"] - EPS and
                smaller["high"]["value"] <= bigger["high"]["value"] + EPS, "nesting")


def hidden(model, row, y, tau):
    try:
        span = model.project(row)
    except NumericalError:
        return dict(status="numerical")
    require(span is not None, "lost feasible set")
    lo, hi = span.bounds
    gap = max(lo - y, y - hi, 0.)
    return dict(status="ok", low=lo, high=hi, gap=gap, error=(lo+hi)/2-y,
                compatible=bool(gap <= tau + EPS))


def predict(stages, box, coeff, obs, tau):
    """All fits are fixed before omitted rows are scored."""
    leads = tuple(coeff)
    require(set(leads) == set(obs) == set(tau) and all(t > 0 for t in tau.values()), "channels")
    result = {}
    for stage, groups in stages.items():
        limits, mat = collapse(groups, box, coeff)
        models = {}
        for keep in subsets(leads):
            visible = [(mat[i], obs[i], tau[i]) for i in keep]
            answer, models[keep] = fit(groups, limits, visible)
            result[stage, keep] = answer
            for parent in PARENTS.get(stage, ()):
                if parent in stages:
                    within(result[parent, keep], answer)
            for i in keep:
                within(answer, result[stage, tuple(j for j in keep if j != i)])
        for keep, model in models.items():
            answer = result[stage, keep]
            answer["hidden"] = {}
            if model is None or not keep:
                continue
            for i in leads:
                if i not in keep:
                    test = hidden(model, mat[i], obs[i], tau[i])
                    answer["hidden"][i] = test
                    joint = result[stage, tuple(j for j in leads if j in keep or j == i)]
                    if test["status"] == "ok" and joint["status"] != "numerical":
                        require(test["compatible"] == (joint["status"] == "ok"), "held-out channel")
    return result


def score(result, ref):
    """Reference data are opened by the caller only after estimation."""
    rows = []
    for (stage, keep), a in result.items():
        row = dict(stage=stage, keep="+".join(keep) or "prior", status=a["status"],
                   candidate=False, loss=False, edge=None, narrower=False,
                   hidden_failure=any(v["status"] != "ok" for v in a["hidden"].values()))
        if a["status"] == "ok":
            low, high = a["low"]["value"], a["high"]["value"]
            midpoint = (high+low)/2
            row.update(edge=a["edge"], low_H=low, high_H=high, width_H=a["width"],
                       low_LV=low/2, high_LV=high/2, width_LV=a["width"]/2,
                       half_gap_LV=a["width"]/4, zero_possible=low <= 0 <= high)
            for key, factor in (("H", 1.), ("v1", .5), ("v2", .5)):
                target = ref[key]
                row["hit_"+key] = low*factor-EPS <= target <= high*factor+EPS
                row["error_"+key] = midpoint*factor-target
                row["opposite_"+key] = midpoint*target < 0
                row["zero_"+key] = midpoint == 0
                row["baseline_"+key] = -target
            row["both"] = row["hit_v1"] and row["hit_v2"]
            row["loss"] = not (row["hit_H"] and row["both"])
            prior = result[stage, ()]
            row["gain_prior_LV"] = (prior["width"] - a["width"])/2
            parents = [result[stage, tuple(j for j in keep if i != j)] for i in keep]
            if parents and all(p["status"] == "ok" for p in parents):
                row["gain_parent_LV"] = (min(p["width"] for p in parents)-a["width"])/2
                row["narrower"] = row["gain_parent_LV"] > EPS
                row["candidate"] = (row["narrower"] and not row["loss"] and not row["edge"]
                                    and all(t["status"] == "ok" and t["compatible"]
                                            for t in a["hidden"].values()))
        rows.append(row)
    return rows


def summary(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("rr", "shape", "stage", "keep"))
        groups.setdefault(key, []).append(r)
    for (rr, shape, stage, keep), items in groups.items():
        good = [i for i in items if i["status"] == "ok"]
        for name in ("H", "v1", "v2"):
            errors = [i["error_"+name] for i in good]
            widths = [i["width_H" if name == "H" else "width_LV"] for i in good]
            yield dict(rr=rr, shape=shape, stage=stage, keep=keep, target=name,
                       attempts=len(items), accepted=len(good),
                       refused=sum(i["status"] == "empty" for i in items),
                       numerical=sum(i["status"] == "numerical" for i in items),
                       hits=sum(i["hit_"+name] for i in good), both=sum(i["both"] for i in good),
                       edge=sum(i["edge"] for i in good), narrower=sum(i["narrower"] for i in good),
                       candidate=sum(i["candidate"] for i in good),
                       wrong_sign=sum(i["opposite_"+name] for i in good) if good else None,
                       zero=sum(i["zero_"+name] for i in good) if good else None,
                       bias_ml=fmean(errors) if good else None,
                       mae_ml=fmean(map(abs, errors)) if good else None,
                       rmse_ml=sqrt(fmean(x*x for x in errors)) if good else None,
                       max_abs_ml=max(map(abs, errors)) if good else None,
                       zero_mae_ml=fmean(abs(i["baseline_"+name]) for i in good) if good else None,
                       mean_width_ml=fmean(widths) if good else None,
                       mean_gain_prior_ml=fmean(i["gain_prior_LV"] for i in good) *
                       (2 if name == "H" else 1) if good else None)


def pack(raw):
    return [{"stage": stage, "keep": "+".join(keep) or "prior", **answer}
            for (stage, keep), answer in raw.items()]


def additions(rows):
    """One exact ablation per channel, preserving the installation and time interval."""
    idx = {(r["stage"], r["keep"]): r for r in rows}
    require(len(idx) == len(rows), "mixed installations or trials")
    for (stage, keep), r in idx.items():
        if keep == "prior":
            continue
        leads = keep.split("+")
        for added in leads:
            previous = "+".join(c for c in leads if c != added) or "prior"
            parent = idx[stage, previous]
            both_ok = r["status"] == parent["status"] == "ok"
            yield dict(stage=stage, keep=keep, before=previous, added=added,
                       previous_status=parent["status"], status=r["status"],
                       gain_ml=(parent["width_LV"]-r["width_LV"]) if both_ok else None,
                       lost_hit=bool(both_ok and any(parent["hit_"+v] and not r["hit_"+v]
                                                   for v in ("H", "v1", "v2"))),
                       new_refusal=parent["status"] == "ok" and r["status"] == "empty",
                       edge=r["edge"], candidate=r["candidate"])


def ablations(rows):
    batches = {}
    for r in rows:
        key = (r.get("setup", "archive_TB"), r["rr"], r["shape"], r["start"], r["stop"])
        batches.setdefault(key, []).append(r)
    groups = {}
    for (setup, rr, shape, _, _), cases in batches.items():
        for edge in additions(cases):
            group = (setup, rr, shape, edge["stage"], edge["keep"], edge["added"])
            groups.setdefault(group, []).append(edge)
    for (setup, rr, shape, stage, keep, added), items in groups.items():
        gains = [r["gain_ml"] for r in items if r["gain_ml"] is not None]
        yield dict(setup=setup, rr=rr, shape=shape, stage=stage, keep=keep, added=added,
                   attempts=len(items), paired=len(gains), mean_gain_ml=fmean(gains) if gains else None,
                   new_refusal=sum(r["new_refusal"] for r in items),
                   lost_hit=sum(r["lost_hit"] for r in items),
                   active=sum(bool(r["edge"]) for r in items),
                   candidates=sum(r["candidate"] for r in items),
                   all_pass=all(r["candidate"] for r in items))
