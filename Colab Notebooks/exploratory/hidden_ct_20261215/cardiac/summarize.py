"""Cycle-level descriptive summaries of the published CSV tables."""
from collections import defaultdict

import numpy as np

from phases import HERE, STATUS, read, require, write


def metrics(x):
    x = np.asarray(x, dtype=float)
    return dict(bias_ml=x.mean(), mae_ml=np.abs(x).mean(), rmse_ml=np.sqrt((x*x).mean()),
                max_abs_ml=np.abs(x).max())


def chamber_summary():
    differences = read(HERE / "differences.csv")
    summary = []
    for rr in ("1", "2"):
        for subset in ("adjacent", "at_least_resolution"):
            data = [x for x in differences if x["rr"] == rr and
                    (x["adjacent"] == "1" if subset == "adjacent" else x["below_resolution"] == "0")]
            for label in ("LV", "RV", "LA", "RA", "M", "B", "residual"):
                summary.append(dict(rr=rr, subset=subset, label=label, n=len(data),
                    **metrics([r[f"d{label}_v2_minus_v1_ml"] for r in data]),
                    opposite=sum(int(x[f"d{label}_opposite"]) for x in data), status=STATUS))
    write("chamber_summary.csv", summary)


def shape_summary():
    groups = defaultdict(list)
    columns = ("rr", "form", "mode", "orientation")
    steps = read(HERE / "shape_changes.csv")
    states = read(HERE / "shape.csv")
    for x in steps:
        groups[tuple(x[k] for k in columns)].append(x)
    results = []
    for key, group in groups.items():
        end = [x for x in states if tuple(x[k] for k in columns) == key and x["pct"] != x["anchor"]]
        require([x["stop"] for x in group] == [x["pct"] for x in end], "Intervals")
        error = np.array([float(x["increment_error_ml"]) for x in group])
        change = np.array([float(x["mask_change_ml"]) for x in group])
        results.append(dict(zip(columns, key), n=len(group),
            mean_dice=np.mean([float(r["dice"]) for r in end]),
            mean_symmetric_diff_ml=np.mean([float(r["symmetric_diff_ml"]) for r in end]),
            mean_center_error_mm=np.mean([float(r["continuous_center_error_mm"]) for r in end]),
            max_render_volume_error_ml=max(abs(float(r["render_minus_model_ml"])) for r in end),
            max_render_center_error_mm=max(float(r["render_minus_model_center_mm"]) for r in end),
            **metrics([r["derror_ml"] for r in group]),
            opposite=sum(float(r["dH_ml"])*float(r["dmodel_ml"]) < 0 for r in group),
            zero=sum(float(r["dmodel_ml"]) == 0 for r in group),
            mean_mask_change_ml=change.mean(), mean_increment_error_ml=error.mean(),
            max_increment_error_ml=error.max(), mean_relative_error=np.mean(error/change),
            smaller_than_static=int(sum(error < change)),
            max_abs_n4_minus_n2_ml=max(abs(float(r["n4_minus_n2_ml"])) for r in group),
            status=STATUS))
    write("shape_summary.csv", results)


def motion_omission():
    """Interpolation diagnostic internal to the same R–R. No use in inference."""
    data = read(HERE / "motion.csv")
    results = []
    for rr in ("1", "2"):
        seq = [r for r in data if r["rr"] == rr]
        for a,b,c in zip(seq,seq[1:],seq[2:]):
            t0,t,t1 = (float(x["t_ms"]) for x in (a,b,c))
            u = (t-t0)/(t1-t0)
            def vector(r):
                return np.array([float(r[f"d{k}_mm"]) for k in "xyz"])
            err = vector(a) + u*(vector(c)-vector(a)) - vector(b)
            row = dict(rr=rr, start=a["pct"], omit=b["pct"], stop=c["pct"],
                       dt_ms=t1-t0, fixed_mm=np.linalg.norm(vector(b)),
                       previous_mm=np.linalg.norm(vector(b)-vector(a)),
                       interpolated_mm=np.linalg.norm(err))
            for col in ("a_mm","b_mm","c_mm"):
                row["error_" + col] = (1-u)*float(a[col])+u*float(c[col])-float(b[col])
            results.append(dict(**row, status=STATUS))
    write("motion_omitted.csv", results)


if __name__ == "__main__":
    chamber_summary()
    shape_summary()
    motion_omission()
