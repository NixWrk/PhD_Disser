"""Frozen physical contact sets and paired contrasts for the geometry-only dry run."""
from itertools import combinations

from arm_data import (ES, FIXED, MATERIALS, STATUS, MODES, digest, encode,
                      queue, require, series, table)


def leads():
    """Use exactly the two-lead series I bases, plus A alone for the old mixture control."""
    src = {r["id"]: r for r in table(ES / "series/design.csv") if r["mode"] == "base"}
    result = []
    for q in series.tasks("base"):
        if len(q["leads"]) != 2 and q["leads"] != ["A"]:
            continue
        r = src[q["id"]]
        require((r["subject"], r["leads"], r["exclusion"], r["caution"], r["level"])
                == (q["subject"], "+".join(q["leads"]), q["hold"], q["flag"], "0"),
                "series I design mismatch")
        result.append(q)
    require(len(result) == 20 and sum(bool(q["hold"]) for q in result) == 4, "pair inventory")
    return result


def sessions(bases):
    """Provenance only. No time series or averaging across trials."""
    rows = table(ES / "sessions/pairs.csv")
    pairs = {}
    for q in bases:
        a = q["leads"]
        keys = []
        if len(a) == 2 and a[0] == "A" and not q["hold"]:
            chest = a[1].startswith("T")
            channels = ("arms", "teps" + a[1][1:]) if chest else ("right" + a[1][1:], "arms")
            date = "2026-10-05" if chest else "2026-11-19"
            for row in rows:
                if ((row["participant"], row["date"], row["bei1"], row["bei2"])
                        == (q["subject"], date, *channels)):
                    keys.append({k: row[k] for k in ("date", "participant", "posture", "record",
                                                     "bei1", "bei2", "base", "pulse", "flags")})
            if chest:
                require([v["record"] for v in keys] == (["01" + a[1][1:]] if q["subject"] == "U2" else []),
                        "wrong chest trial")
            else:
                require(sorted(v["posture"] for v in keys) == ["lying", "seated"], "posture")
        pairs[q["id"]] = keys
    require(sum(map(len, pairs.values())) == 10, "trial count")
    return pairs


def key(base, shape, material):
    return "_".join((base, shape, material))


def matched_pairs(bases):
    """Same CT and one common lead. Right minus left after the within-set contrast."""
    for a, b in combinations(sorted(bases, key=lambda q: q["id"]), 2):
        if a["hold"] or b["hold"] or a["subject"] != b["subject"]:
            continue
        x, y = set(a["leads"]), set(b["leads"])
        if len(x) != 2 or len(y) != 2 or len(x & y) != 1:
            continue
        yield dict(subject=a["subject"], minus=a["id"], plus=b["id"], common=next(iter(x & y)),
                   old=next(iter(x - y)), new=next(iter(y - x)),
                   caution="posterior_contour" if any(k.startswith("R") for k in x | y) else "")


def tasks(bases, links):
    out = []
    # Reference first. The mixture, layer and core precede their combination.
    for shape in (*FIXED, "shift"):
        for material in ("soft", "mixed10", "layer10", "core", "both"):
            for q in bases:
                base = q["id"]
                after = []
                if shape != "reference":
                    after.append(key(base, "reference", material))
                if material != "soft":
                    after.append(key(base, shape, "soft"))
                if material in ("layer10", "both"):
                    after.append(key(base, shape, "mixed10" if material == "layer10" else "layer10"))
                if material == "both":
                    after.append(key(base, shape, "core"))
                hold = [e for e in (q["hold"], "shift_review" if shape == "shift" else "") if e]
                posterior = any(s in ("R100", "R200") for s in q["leads"])
                out.append(dict(id=key(base, shape, material), base=base, subject=q["subject"],
                                level=0, leads=q["leads"], shape=shape, material=material,
                                side="LR", modes=list(MODES), after=after, hold="+".join(hold),
                                flag="posterior_contour" if posterior else "",
                                disputed_U2=bool(q["flag"]), matched_trials=len(links[base])))
    queue.validate_plan(dict(tasks=out))
    return out


def contrasts():
    """A two-point contrast or a complete 2x2 table. Always preserve signs."""
    def grid(shape, material):
        return shape + "_" + material

    def line(name, a, b, c="", d=""):
        return dict(name=name, q00=a, q10=b, q01=c, q11=d)

    for s in FIXED:
        root = grid(s, "soft")
        for m in MATERIALS[1:]:
            yield line(s + "_add_" + m, root, grid(s, m))
        yield line(s + "_layer_minus_mix", grid(s, "mixed10"), grid(s, "layer10"))
        yield line(s + "_core_x_layer", root, grid(s, "core"), grid(s, "layer10"), grid(s, "both"))
        if s == "reference":
            continue
        for m in MATERIALS:
            yield line(s + "_shape_at_" + m, grid("reference", m), grid(s, m))
            if m != "soft":
                yield line(s + "_x_" + m, "reference_soft", root, grid("reference", m), grid(s, m))
        yield line(s + "_x_distribution", "reference_mixed10", grid(s, "mixed10"),
                   "reference_layer10", grid(s, "layer10"))


def compare(values, spec):
    a, b, c, d = (values.get(spec[k]) for k in ("q00", "q10", "q01", "q11"))
    if a is None or b is None or (spec["q11"] and (c is None or d is None)):
        return None
    if not spec["q11"]:
        return dict(change=b - a)
    return dict(first=b - a, second=c - a, joint=d - a,
                additive=(b - a) + (c - a), interaction=(d - b) - (c - a))


def design_rows(plan, state):
    for t in plan["tasks"]:
        yield dict(id=t["id"], subject=t["subject"], leads="+".join(t["leads"]),
                   shape=t["shape"], material=t["material"], side=t["side"],
                   after=" ".join(t["after"]), exclusion=t["hold"], caution=t["flag"],
                   disputed_U2=int(t["disputed_U2"]), matched_trials=t["matched_trials"],
                   preparation=state[t["id"]], electrical="not_run")


def receipt(t, geo):
    require(not t["hold"], "excluded task")
    row = geo[t["subject"], t["shape"], t["material"]]
    require(row["status"] == STATUS and row["min_ratio"] > 0 and row["shift_mm"] == 0
            and row["max_fat_error_ml"] <= 1e-7, "geometry")
    return dict(type="III_geometry_only", task=digest(encode(t)), geometry=digest(encode(row)),
                electrical_solutions=0)


def dry(root, plan, geo):
    def accept(task, value):
        require(value == receipt(task, geo), "geometry identity")

    def work(task, directory, tick):
        return receipt(task, geo)

    # No resource polling, supervisor, subprocess, MATLAB or access to the I queue.
    return queue.execute(root, plan, work, accept)
