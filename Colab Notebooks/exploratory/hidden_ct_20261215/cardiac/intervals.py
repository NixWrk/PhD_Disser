"""СКТ2.1: strictly within-cycle pairs, extrema and omitted frames."""
from itertools import combinations
from statistics import mean

import numpy as np

from phases import HERE, STATUS, read, require, write

MEASURES = ("H", "LV", "RV", "LA", "RA", "B", "M", "B_in", "B_out", "M_in",
            "M_out", "residual", "LV_in", "LV_out", "H_minus_B")
EXTREMA = ("H", "LV", "RV", "LA", "RA", "M", "B", "residual")


def volume(r, key):
    return float(r[key + "_ml"])


def validate(seq):
    require(len(seq) >= 2 and len({(i["rr"], i["version"]) for i in seq}) == 1,
            "Do not cross versions or R–R")
    require(all(float(a["t_ms"]) < float(b["t_ms"]) and int(a["pct"]) < int(b["pct"])
                for a, b in zip(seq, seq[1:])), "Strict order required")


def extremum(seq, key, choose):
    vals = [volume(i, key) for i in seq]
    value = choose(vals)
    j = vals.index(value)
    bounded = 0 < j < len(seq)-1 and vals.count(value) == 1
    return dict(pct=seq[j]["pct"], ml=value, interior=int(bounded),
                left_pct=seq[j-1]["pct"] if bounded else "",
                right_pct=seq[j+1]["pct"] if bounded else "",
                left_ms=float(seq[j-1]["t_ms"]) if bounded else "",
                right_ms=float(seq[j+1]["t_ms"]) if bounded else "")


def extrema(seq):
    validate(seq)
    rows = []
    for key in EXTREMA:
        for i in [None, *range(1, len(seq)-1)]:
            use = [x for j, x in enumerate(seq) if i != j]
            lo, hi = extremum(use, key, min), extremum(use, key, max)
            row = dict(version=seq[0]["version"], rr=seq[0]["rr"], label=key,
                       omit_pct=seq[i]["pct"] if i else "", n=len(use))
            for tag, record in (("min", lo), ("max", hi)):
                row.update({tag + "_" + k: v for k, v in record.items()})
            if i is None:
                low, high = lo["ml"], hi["ml"]
            row.update(min_shift_ml=lo["ml"] - low, max_shift_ml=hi["ml"] - high,
                       max_before_min=int(int(hi["pct"]) < int(lo["pct"])),
                       interior_ordered=int(hi["interior"] and lo["interior"] and
                                            int(hi["pct"]) < int(lo["pct"])), status=STATUS)
            rows.append(row)
    return rows


def pairs(seq, qc):
    validate(seq)
    result = []
    for i, j in combinations(range(len(seq)), 2):
        a, b = seq[i], seq[j]
        dt = float(b["t_ms"]) - float(a["t_ms"])
        resolution = max(float(r["resolution_ms"]) for r in (a, b))
        row = dict(version=a["version"], rr=a["rr"], start=a["pct"], stop=b["pct"],
                   adjacent=int(j == i+1), dt_ms=dt, below_resolution=int(dt < resolution),
                   dt_over_resolution=dt/resolution)
        for k in MEASURES:
            x, y = (volume(t, k) for t in (a, b))
            row["d" + k + "_ml"] = y - x
            row["d" + k + "_pct"] = 100*(y-x)/x if x else ""
        for k in ("LV", "RV", "H"):
            row["d" + k + "_ml_per_s"] = 1000*row["d" + k + "_ml"]/dt
        for n in (1, 8):
            field = "minus_1_slice_ml" if n == 1 else "minus_8_slices_ml"
            cropped = float(qc[b["pct"]][field]) - float(qc[a["pct"]][field])
            row[f"dH_drop_{n}_ml"] = cropped
            row[f"crop_{n}_minus_full_ml"] = cropped - row["dH_ml"]
        row["opposite_H_LV"] = int(row["dH_ml"]*row["dLV_ml"] < 0)
        row["status"] = STATUS
        result.append(row)
    return result


def compare(rows):
    results = []
    for a in rows:
        if a["version"] != "v1":
            continue
        key = {k: a[k] for k in ("rr", "start", "stop", "adjacent", "dt_ms", "below_resolution")}
        (b,) = [t for t in rows if t["version"] == "v2" and all(t[k] == x for k,x in key.items())]
        np.testing.assert_allclose(a["dH_ml"], b["dH_ml"], atol=1e-8, rtol=0)
        for k in ("LV", "RV", "LA", "RA", "M", "B", "residual"):
            col = f"d{k}_ml"
            key[f"d{k}_v1_ml"] = a[col]
            key[f"d{k}_v2_ml"] = b[col]
            key[f"d{k}_v2_minus_v1_ml"] = b[col]-a[col]
            key[f"d{k}_opposite"] = int(a[col]*b[col] < 0)
        key["status"] = STATUS
        results.append(key)
    return results


def main():
    source = read(HERE / "phases.csv")
    quality = read(HERE / "mask_qc.csv")
    changes, tests = [], []
    for rr in ("1", "2"):
        top = {r["pct"]: r for r in quality if r["label"] == "H" and r["rr"] == rr}
        for v in ("v1", "v2"):
            seq = [r for r in source if r["rr"] == rr and r["version"] == v]
            require(len(seq) == (9 if rr == "1" else 3), "Incomplete phases")
            changes.extend(pairs(seq, top))
            tests.extend(extrema(seq))
    differences = compare(changes)
    write("pairs.csv", changes)
    write("differences.csv", differences)
    write("extrema.csv", tests)
    for rr in ("1", "2"):
        x = [r for r in differences if r["rr"] == rr and r["adjacent"]]
        for label in ("LV", "RV", "LA", "RA", "M"):
            d = [y[f"d{label}_v2_minus_v1_ml"] for y in x]
            print(rr, label, len(x), "bias MAE RMSE max abs opposite",
                  mean(d), mean(map(abs, d)), np.sqrt(mean(z*z for z in d)), max(map(abs, d)),
                  sum(y[f"d{label}_opposite"] for y in x))


if __name__ == "__main__":
    main()
