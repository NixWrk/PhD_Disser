"""Frozen comparisons only. No imports from run/, no measurements, no motion subtraction."""
import sys
from itertools import pairwise

from catalog import CT, GRID, SHAPES, STATUS, read, require, trials
from bounds import EPS, pack, predict, score, summary, within
import replay
sys.path.insert(0, str(CT / "coverage"))
import compare as coverage


def close(x, y):
    require(abs(float(x)-float(y)) < EPS, "reference mismatch")


def key(r):
    return tuple(int(r[k]) for k in ("rr", "start", "stop"))


def references():
    """Only for scoring. Independently check all signs, clocks and the two masks."""
    phase = read(CT / "cardiac/phases.csv")
    require(all(r["labels_status"] == "automatic_segmentation_pending_manual_review" and
                r["H_status"] == "automatic_products_pending_manual_review" and r["status"] == STATUS
                for r in phase), "mask status")
    refs = {k: dict(v1=v1, v2=v2) for k, (v1, v2) in coverage.references(phase)}
    require(set(refs) == {key(t) for t in trials()}, "trial grid")
    for row in read(CT / "run/transitions.csv"):
        r = refs[key(row)]
        require("H" not in r, "duplicate outer volume")
        r["H"] = float(row["external_ml"])
        close(r["v1"], row["alternate_LV_ml"])
        close(r["v2"], row["LV_ml"])
    for filename, filt, lv, h in (
        ("cardiac/pairs.csv", ("adjacent", "1"), "dLV_ml", "dH_ml"),
        ("exchange/changes.csv", ("scope", "raw"), "dLV", "dH"),
    ):
        seen = set()
        for row in read(CT / filename):
            if row[filt[0]] != filt[1]:
                continue
            k, mask = key(row), row["version"]
            require((k, mask) not in seen and row["below_resolution"] == "1"
                    and row["status"] == STATUS, "duplicate or unverified")
            seen.add((k, mask))
            r = refs[k]
            close(r[mask], row[lv])
            close(r["H"], row[h])
            close(r.setdefault("dt_ms", float(row["dt_ms"])), row["dt_ms"])
            if "half_H" in row:
                close(row["half_H"], r["H"]/2)
        require(len(seen) == 20, "incomplete mask evidence")
    paths = read(CT / "exchange/paths.csv")
    require(len(paths) == 28, "exchange paths")
    for row in paths:
        close(float(row["early_LV"])+float(row["early_RV"]),
              float(row["late_LV"])+float(row["late_RV"]))
        close(float(row["late_LV"])-float(row["early_LV"]), 2*float(row["lower_bound_ml"]))
    return refs


def archive(rr, shape):
    # Scenarios actually saved by SKT1 and KR1. No calibration or hidden positions.
    stages = {"volume": ("V",), "still": ("V", "S", "L", "F"),
              "move": ("V", "S", "L", "F", "x", "y", "z")}
    if shape == "native":
        stages["common"] = ("V", "S+F")
    cols = ("V_ml", "lnS", "lnL", "lnF", "x_mm", "y_mm", "z_mm")
    fields = {r["lead"]: dict(zip(stages["move"], (float(r[c]) for c in cols)))
              for r in read(CT / "run/sensitivity.csv") if r["case"] == shape and r["step"] == "main"}
    require(list(fields) == ["T", "B"], "legacy setup")
    box = dict(V=(-60, 60), S=(-.001, .001), L=(0, .001), F=(-.001, .001),
               x=(-3, 3), y=(-3, 3), z=(-3, 3))
    answers = {}
    for row in read(CT / "run/residual.csv"):
        k = key(row)
        if k[0] != rr:
            continue
        require(k not in answers, "duplicate observation")
        obs = {c: float(row["y"+c]) for c in fields}
        raw = predict(stages, box, fields, obs, {"T": 1., "B": 1.})
        for keep in ((), ("T",), ("B",), ("T", "B")):
            within(raw["volume", keep], raw["still", keep])
            within(raw["still", keep], raw["move", keep])
            if "common" in stages:
                within(raw["common", keep], raw["still", keep])
        answers[k] = raw
    require(list(answers) == [(rr, a, b) for a, b in pairwise(GRID[rr])], "cycle order")

    # Open labels and saved answers only after all estimates of this task are fixed.
    refs = references()
    frozen = coverage.frozen(read(CT / "run/errors.csv"),
                             {k: (r["v1"], r["v2"]) for k, r in refs.items()})
    kr = {(key(r), r["law"], r["keep"]): r for r in read(CT / "intervals/kr1.csv")
          if r["motion"] == "ignored"}
    hidden = {(key(r), r["law"], r["keep"]): r for r in read(CT / "intervals/holdout.csv")
              if r["motion"] == "ignored"}
    checks = dict(coverage=0, kr1=0, omitted=0, max_error_ml=0.)
    rows, detail = [], []
    for k, raw in answers.items():
        for (stage, keep), a in raw.items():
            if not keep:
                continue
            lead = "".join(keep)
            if stage != "common":
                mode = "onlyV" if stage == "volume" else stage
                saved = frozen[*k, shape, mode, lead, "v2"]
                error = replay.compare(None if a["status"] != "ok" else
                                       [a[t]["value"]/2 for t in ("low", "high")], saved)
                checks["coverage"] += 1
                checks["max_error_ml"] = max(checks["max_error_ml"], error)
            if shape == "native" and stage in ("volume", "common"):
                law = "fixed" if stage == "volume" else "tied"
                ref = kr[k, law, lead]
                close(ref["truth"], refs[k]["H"])
                saved = None if int(ref["refused"]) else [float(ref[t]) for t in ("low", "high")]
                error = replay.compare(None if a["status"] != "ok" else
                                       [a[t]["value"] for t in ("low", "high")], saved)
                checks["max_error_ml"] = max(checks["max_error_ml"], error)
                checks["kr1"] += 1
                if len(keep) == 1:
                    mask = hidden[k, law, lead]
                    answer = a["hidden"][mask["hidden"]]
                    for name in ("low", "high", "gap"):
                        close(answer[name], mask[name+"_mohm"])
                    require(int(mask["compatible"]) == answer["compatible"], "omitted row")
                    checks["omitted"] += 1
        detail.append(dict(start=k[1], stop=k[2], estimates=pack(raw)))
        rows.extend(dict(r, shape=shape, rr=rr, start=k[1], stop=k[2]) for r in score(raw, refs[k]))
    require(all(r["status"] != "numerical" for r in rows), "numerical failure")
    return dict(rows=rows, detail=detail, summary=list(summary(rows)), checks=checks)


def arithmetic():
    # The only example with ED/ES labels is purely mathematical.
    rows, edges = replay.scenario()
    replay.verify_table("scenarios.csv", rows, False)
    triples = [r for r in rows if r["metric"] == "stroke_ml" and r["keep"] == "RGC"]
    require([r["inside"] for r in triples] == [1, 0], "negative control")
    for name, body in coverage.outputs().items():
        if name.endswith(".csv"):
            require((CT / "coverage" / name).read_text(encoding="utf-8") == body, name)
    references()
    return dict(rows=len(rows), nesting=edges, triple_width=[r["width"] for r in triples],
                triple_hit=[r["inside"] for r in triples], references=20, exchange_paths=28)
