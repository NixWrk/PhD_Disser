"""СКТ2.4а. Retrospective scoring of frozen intervals against two mask versions."""
import argparse
import csv
import hashlib
import io
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent / "cardiac/phases.csv"
ERROR = HERE.parent / "run/errors.csv"
SHAPES = ("native", "sphere", "ellipsoid")
MODES = ("onlyV", "still", "move")
LEADS = ("T", "B", "TB")
EPS = 1e-7  # ml, comparison of rounded table entries only


def require(condition, key):
    if not condition:
        raise ValueError(key)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def references(rows):
    phases = {}
    for r in rows:
        key = (r["version"], int(r["rr"]), int(r["pct"]))
        require(key not in phases and r["H_version"] == "v2", key)
        h = float(r["H_ml"])
        total = sum(float(r[c + "_in_ml"]) for c in ("LV", "RV", "LA", "RA", "M"))
        require(float(r["chambers_excess_ml"]) == float(r["BM_overlap_ml"]) == 0
                and abs(h - total - float(r["residual_ml"])) < EPS, key)
        phases[key] = (float(r["LV_ml"]), h)
    require(len(phases) == 24, "phase count")
    for rr, pct in [(1, (14, 23, 33, 43, 53, 62, 72, 82, 92)), (2, (1, 11, 21))]:
        for p in pct:
            require(phases["v1", rr, p][1] == phases["v2", rr, p][1], "outer mask")
        for a, b in zip(pct, pct[1:]):
            yield (rr, a, b), tuple(phases[v, rr, b][0] - phases[v, rr, a][0] for v in ("v1", "v2"))


def contains(interval, x):
    return interval is not None and interval[0] - EPS <= x <= interval[1] + EPS


def frozen(rows, refs):
    saved = {}
    for r in rows:
        tag = r["variant"].split("_")
        if r["law"] != "half" or tuple(tag) not in product(SHAPES, MODES, LEADS):
            continue
        key = tuple(int(r[c]) for c in ("rr", "start", "stop"))
        v = r["version"]
        identity = (*key, *tag, v)
        require(identity not in saved and float(r["tau_mohm"]) == 1 and float(r["k"]) == .5, identity)
        ref = refs[key][("v1", "v2").index(v)]
        require(abs(ref - float(r["reference_ml"])) < EPS, identity)
        if r["accepted"] == "1":
            interval = (float(r["low_ml"]), float(r["high_ml"]))
            require(-30 <= interval[0] <= interval[1] <= 30, identity)
            require(int(r["hit"]) == contains(interval, ref), identity)
        else:
            require(r["accepted"] == "0" and not any(r[k] for k in ("low_ml", "high_ml", "hit")), identity)
            interval = None
        saved[identity] = interval
    require(len(saved) == 300, "frozen selection")
    for key, mode in product(refs, MODES):
        require(saved[*key, "native", mode, "TB", "v1"] == saved[*key, "native", mode, "TB", "v2"],
                "inconsistent intervals across references")
    return saved


def compare(phases, errors):
    refs = dict(references(phases))
    saved = frozen(errors, refs)
    for shape, mode, (key, values) in product(SHAPES, MODES, refs.items()):
        group = [saved[*key, shape, mode, channel, "v2"] for channel in LEADS]
        row = dict(zip(("rr", "start", "stop"), key), shape=shape, mode=mode,
                   v1_ml=values[0], v2_ml=values[1], spread_ml=abs(values[0]-values[1]))
        for name, iv in zip(LEADS, group):
            row[name + "_width_ml"] = iv[1] - iv[0] if iv else ""
            row[name + "_both"] = int(all(contains(iv, x) for x in values))
        pair = group[-1]
        if pair:
            require(all(contains(s, p) for s in group[:2] for p in pair), ("nesting", key))
            smaller = min(row["T_width_ml"], row["B_width_ml"])
            gain = smaller - row["TB_width_ml"]
            row.update(refusal=0, low_ml=pair[0], high_ml=pair[1],
                       v1_hit=int(contains(pair, values[0])), v2_hit=int(contains(pair, values[1])),
                       bound=int(any(abs(abs(x)-30) < EPS for x in pair)),
                       gain_ml=gain, narrower_both=int(gain > EPS and row["TB_both"]))
        else:
            row.update(refusal=1, low_ml="", high_ml="", v1_hit="", v2_hit="", bound="",
                       gain_ml="", narrower_both=0)
        yield row


def summary(data):
    for rr, shape, mode in product((1, 2), SHAPES, MODES):
        rows = [r for r in data if (r["rr"], r["shape"], r["mode"]) == (rr, shape, mode)]
        good = [r for r in rows if not r["refusal"]]
        yield dict(rr=rr, shape=shape, mode=mode, n=len(rows), refused=len(rows)-len(good),
                   **{c+"_both": sum(r[c+"_both"] for r in rows) for c in LEADS},
                   hits_v1=sum(r["v1_hit"] for r in good), hits_v2=sum(r["v2_hit"] for r in good),
                   narrower_both=sum(r["narrower_both"] for r in good),
                   narrower_both_interior=sum(r["narrower_both"] and not r["bound"] for r in good),
                   full=sum(r["TB_width_ml"] >= 60-EPS for r in good),
                   width_mean_ml=mean(r["TB_width_ml"] for r in good) if good else "")


def encode(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v, ".11g") if isinstance(v, float) else v for k, v in r.items()})
    return out.getvalue()


def outputs():
    data = list(compare(read(PHASE), read(ERROR)))
    digest = "".join(hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                     + "  " + p.relative_to(HERE.parent).as_posix() + "\n" for p in (PHASE, ERROR))
    return {"by_transition.csv": encode(data), "summary.csv": encode(list(summary(data))),
            "sources.sha256": digest}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    for name, body in outputs().items():
        path = HERE / name
        if args.create and not path.exists():
            with path.open("x", encoding="utf-8", newline="") as stream:
                stream.write(body)
        require(path.read_text(encoding="utf-8") == body, name)
        print(name, "OK")
