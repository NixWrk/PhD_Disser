"""Arithmetic checks only. Run without --write to verify the released tables."""
import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np

from projection import Polytope
from protocol import Block, Family, Origins, Prior, Scope, SETS, select, trajectory

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "run"
REVIEW = HERE.parents[1] / "critical_review_20261215"
SUMS = "5b2f4d82b73c51c022cc5c6154ee017cd20213b9d4040552862da561ae4a5fbb"
KR1 = "79433a01947adbddd997880bf1e21fd7c5f9f0d5d6145fce4088236a38c78ab5"
PURE = Origins(frozenset(), frozenset(), False)


def require(test, label):
    if not test:
        raise ValueError(label)


def read(path, digest):
    text = path.read_text(encoding="utf-8")
    require(sha256(text.encode()).hexdigest() == digest, path.name)
    return text


def records(text):
    return list(csv.DictReader(io.StringIO(text)))


def old_inputs():
    sums = {s[66:]: s[:64] for s in read(OLD / "SHA256SUMS.txt", SUMS).splitlines()}
    legacy = types.ModuleType("frozen")
    code = read(OLD / "inverse.py", sums["inverse.py"])
    exec(compile(code, "frozen/inverse.py", "exec"), legacy.__dict__)
    sens = records(read(OLD / "sensitivity.csv", sums["sensitivity.csv"]))
    native = {s["lead"]: s for s in sens if s["step"] == "main" and s["case"] == "native"}
    return legacy, sums, native


def example(bad=False):
    """Purely algebraic units. R,G,C label rows, not measured sensitivities."""
    scope = Scope("math", "toy", "toy", "one", "fixed", (0, 1, 2, 3))
    prior = Prior(scope, PURE, ((-10, 10), (-4, 4), (-4, 4)))
    blocks = {}
    for name, row in zip("RGC", ((1, 1, 0), (1, 0, 1), (1, -1, -1)), strict=True):
        base = 5 if bad and name == "C" else 2
        factors = (1, -1, 2)
        blocks[name] = Block(scope, replace(PURE, channels=frozenset(name)),
                             tuple(tuple(k*x for x in row) for k in factors),
                             tuple(base*k for k in factors), (.5, .5, 1.))
    family = Family(scope, PURE, ((130, 0, 0, 0), (145, 0, 1, 0),
                                  (95, -1, 1, 0), (125, 0, 0, -1)), True, 1, 2)
    return prior, blocks, family


def inclusion(spans):
    """Adding a block cannot enlarge a feasible projection on the same prior."""
    count = 0
    for larger, span in spans.items():
        for smaller, outer in spans.items():
            if not set(smaller) < set(larger) or len(larger) != 1 + len(smaller):
                continue
            count += 1
            if span is not None:
                require(outer is not None and outer.low.value <= span.low.value + 1e-7
                        and outer.high.value >= span.high.value - 1e-7, "nesting")
    return count


def guarded(requests):
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(HERE / "projection.py")],
                            check=True, input=json.dumps(requests, allow_nan=False),
                            stdout=subprocess.PIPE, text=True)
    return json.loads(result.stdout)


def compare(left, right):
    if left is None or right is None:
        require(left is right, "refusal mismatch")
        return 0.
    err = float(np.max(np.abs(np.array(left) - np.array(right))))
    require(err <= 1e-7, "interval mismatch")
    return err


def item(span, truth):
    if span is None:
        return dict(refused=1, low="", high="", width="", midpoint="", truth=truth, inside=0,
                    error="", wrong_sign="", low_box="", high_box="", low_x="", high_x="")
    low, high = span.bounds
    mid = (low + high) / 2
    return dict(refused=0, low=low, high=high, width=span.width, midpoint=mid, truth=truth,
                inside=int(low - 1e-8 <= truth <= high + 1e-8), error=mid - truth,
                wrong_sign=int(mid * truth < 0), low_box=" ".join(span.low.active_box),
                high_box=" ".join(span.high.active_box),
                low_x=" ".join(format(v, ".12g") for v in span.low.x),
                high_x=" ".join(format(v, ".12g") for v in span.high.x))


def scenario():
    rows, comparisons = [], 0
    for bad in (False, True):
        prior, blocks, family = example(bad)
        results = {keep: trajectory(prior, blocks, keep, family) for keep in SETS}
        for metric, truth in (("delta_ml", -5.), ("stroke_ml", 52.), ("fraction_pct", 5200 / 145)):
            spans = {k: result[metric] for k, result in results.items()}
            comparisons += inclusion(spans)
            for k, span in spans.items():
                rows.append(dict(case="offset_C" if bad else "consistent", metric=metric,
                                 keep="".join(k) or "prior", **item(span, truth)))
    return rows, comparisons


def requests(sums, native):
    jobs = []
    for r in records(read(OLD / "residual.csv", sums["residual.csv"])):
        key = tuple(r[k] for k in ("rr", "start", "stop"))
        for motion in ("known", "ignored"):
            # 'known' is an archival control with CT motion removed, never a blind trial.
            source = "KR1_motion_control" if motion == "known" else "KR1"
            scope = Scope(source, "SKT1", "control_" + motion, key[0], "T+B", tuple(map(int, key[1:])))
            blocks = {}
            for name in "TB":
                s = native[name]
                row = (float(s["V_ml"]), float(s["lnS"]) + float(s["lnF"]))
                y = float(r["y"+name]) - (float(r["move"+name]) if motion == "known" else 0.)
                origins = replace(PURE, channels=frozenset(name), other_ct_phases=motion == "known")
                blocks[name] = Block(scope, origins, (row,), (y,), (1.,))
            for law in ("fixed", "tied"):
                bound = .001 if law == "tied" else 0.
                prior = Prior(scope, PURE, ((-60., 60.), (-bound, bound)))
                for keep in ("T", "B", "TB"):
                    jobs.append((key, motion, law, keep, select(prior, blocks, keep)))
    require(len(jobs) == 120, "transition count")
    return jobs


def replay():
    legacy, sums, native = old_inputs()
    jobs = requests(sums, native)
    inputs = [j[-1] for j in jobs]
    estimates = [Polytope(**q).first() for q in inputs]
    blind = guarded(inputs)
    original = legacy.solve(inputs)
    # Reveal targets and reference intervals only after all predictions.
    labels = records(read(OLD / "transitions.csv", sums["transitions.csv"]))
    truth = {(r["rr"], r["start"], r["stop"]): float(r["external_ml"]) for r in labels}
    require(len(truth) == len(labels) == 10, "duplicate transitions")
    saved = records(read(REVIEW / "outer_volume.csv", KR1))
    archive = {(r["rr"], r["start"], r["stop"], r["motion"]): r for r in saved}
    require(len(archive) == len(saved) == 20, "KR1 key count")
    audit = dict(intervals=len(jobs), guard_max=0., original_max_ml=0., archived_max_ml=0.,
                 pair_checks=0, pair_refused=0, refused=0, nesting=0)
    rows, groups = [], {}
    for job, span, sealed, old in zip(jobs, estimates, blind, original, strict=True):
        key, motion, law, keep, q = job
        bounds = span.bounds if span is not None else None
        audit["guard_max"] = max(audit["guard_max"], compare(bounds, sealed))
        audit["original_max_ml"] = max(audit["original_max_ml"], compare(bounds, old))
        audit["refused"] += int(span is None)
        groups.setdefault((key, motion, law), {})[keep] = span
        result = item(span, truth[key])
        if keep == "TB":
            audit["pair_checks"] += 1
            audit["pair_refused"] += int(span is None)
            r = archive[(*key, motion)]
            ref = None if int(r[law+"_refused"]) else [float(r[law+k]) for k in ("_low_ml", "_high_ml")]
            audit["archived_max_ml"] = max(audit["archived_max_ml"], compare(bounds, ref))
            compare(q["y"], [float(r["yT_mohm"]), float(r["yB_mohm"])])
            require(abs(truth[key] - float(r["external_ml"])) < 1e-7, "CT label")
            require(int(r[law+"_contains_truth"]) == result["inside"], "CT inclusion")
        rows.append(dict(rr=key[0], start=key[1], stop=key[2], motion=motion,
                         law=law, keep=keep, **result))
    require(len(groups) == 40, "group count")
    audit["nesting"] = sum(inclusion(g) for g in groups.values())
    require(audit["guard_max"] == 0., "guarded mismatch")
    return rows, audit


def summary(rows):
    groups = {}
    for row in rows:
        key = {k: row[k] for k in ("rr", "motion", "law", "keep")}
        groups.setdefault(tuple(key.items()), []).append(row)
    for key, group in groups.items():
        good = [r for r in group if not r["refused"]]
        err = np.array([r["error"] for r in good])
        yield dict(key, attempts=len(group), refused=len(group)-len(good),
                   inside=sum(r["inside"] for r in good),
                   box_hits=sum(bool(r["low_box"] or r["high_box"]) for r in good),
                   wrong_sign=sum(r["wrong_sign"] for r in good) if good else "",
                   zero=sum(r["midpoint"] == 0 for r in good) if good else "",
                   bias_ml=err.mean() if good else "", mae_ml=np.abs(err).mean() if good else "",
                   rmse_ml=np.sqrt(np.mean(err**2)) if good else "",
                   max_abs_ml=np.abs(err).max() if good else "",
                   mean_width_ml=np.mean([r["width"] for r in good]) if good else "")


def holdout(frozen):
    """Score the omitted row after fixing single-channel volume estimates.

    The omitted static coefficients are used only as a linear objective here.
    No omitted observation or derived correction constrains the fit.
    """
    _, sums, native = old_inputs()
    singles = {(r["rr"], r["start"], r["stop"], r["motion"], r["law"], r["keep"]): r
               for r in frozen}
    inputs = {(*key, motion, law, keep): q for key, motion, law, keep, q in requests(sums, native)}
    for key, q in inputs.items():
        rr, start, stop, motion, law, keep = key
        if keep == "TB":
            continue
        hidden = "B" if keep == "T" else "T"
        model = Polytope(**q)
        single = singles[key]
        compare(model.first().bounds, [single["low"], single["high"]])
        omitted = inputs[(*key[:-1], hidden)]
        predicted = model.project(omitted["A"][0])
        lo, hi = predicted.bounds
        target = omitted["y"][0]
        gap = max(lo - target, target - hi, 0.)
        ok = int(gap <= omitted["tau"][0] + 1e-8)
        joint = singles[(*key[:-1], "TB")]
        require(ok == 1 - joint["refused"], "hidden row consistency")
        yield dict(rr=rr, start=start, stop=stop, motion=motion,
                   law=law, keep=keep, hidden=hidden, low_mohm=lo,
                   high_mohm=hi, width_mohm=predicted.width, target_mohm=target,
                   gap_mohm=gap, compatible=ok, joint_inside=joint["inside"])


def verify_table(name, rows, write):
    content = io.StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in r.items()})
    file = HERE / name
    if write and not file.exists():
        with file.open("x", encoding="utf-8", newline="") as fp:
            fp.write(content.getvalue())
    require(file.read_text(encoding="utf-8") == content.getvalue(), name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="create absent tables only")
    args = cli.parse_args()
    data, checks = replay()
    omitted = list(holdout(data))
    checks["holdout"] = len(omitted)
    checks["incompatible"] = sum(1-r["compatible"] for r in omitted)
    toy, checks["trajectory_nesting"] = scenario()
    print(json.dumps(checks, indent=2))
    verify_table("kr1.csv", data, args.write)
    verify_table("holdout.csv", omitted, args.write)
    verify_table("summary.csv", list(summary(data)), args.write)
    verify_table("scenarios.csv", toy, args.write)
