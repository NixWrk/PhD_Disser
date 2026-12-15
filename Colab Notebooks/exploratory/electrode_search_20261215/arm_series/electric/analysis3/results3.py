"""Offline final analysis of series III. Public entry point: summarize(out, records)."""
from collections import Counter, defaultdict
import csv
import io
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
if __package__:
    from . import checks3 as c
    from .text3 import render
else:
    import checks3 as c
    from text3 import render

np = c.np
queue = c.queue
require = c.require
META = ("subject", "base", "channel", "caution", "disputed_U2")
KEYS = ("subject", "minus", "plus", "common", "old", "new", "caution")
VALUES = ("metric", *c.GRID_NAMES, "remap_L1", "mesh_L2", "remap_L2", "total_L2",
          "status_L1", "reason_L1", "status_L2", "reason_L2", "hidden_L2",
          "one_percent_L1", "one_percent_L2", "source_flags_L2", "eligible_L2",
          "max_drift_L2", "effect_over_drift", "heart_both_L2", "heart_direction_L2")
HEADERS = {
    "mesh": (*META, "id", "shape", "material", *VALUES),
    "contrasts": (*META, "contrast", "part", *VALUES),
    "pairs": (*KEYS, "disputed_U2", "role", "minus_channel", "plus_channel",
              "contrast", "part", "minus_L2_fresh", "plus_L2_fresh", *VALUES),
}
SCOPES = tuple(HEADERS)
COUNTS = ("rows", "available_L1", "pass_L1", "missing_L2", "absent_part",
          "pass_L2", "failed_L2", "zero_L2", "sign_L2", "mesh_L2", "remap_L2",
          "total_L2", "hidden_L2", "percent_checked_L2", "percent_fail_L2", "source_only_L2",
          "eligible_L2", "passed_both", "heart_both_L2", "heart_opposite_L2")
THREE = {"Z_ohm", "heart_step_mohm", "J_heart_ohm"}
FOCUS = {"reference_add_mixed10", "reference_layer_minus_mix",
         "reference_add_core", "reference_add_both", "reference_core_x_layer",
         "junction_shape_at_soft", "longer_shape_at_soft", "longer_x_both"}


def status(code, absolute):
    if code == c.MISSING:
        return "missing"
    if code == c.ABSENT:
        return "absent"
    return ("over_limit" if absolute else "unresolved") if code else "pass"


def decimal(value):
    """Round-trip binary64, empty only for absent inputs."""
    return "" if math.isnan(value) else float(value)


def channel_meta(row, lead):
    return row["subject"], row["base"], lead, row["caution"], row["disputed_U2"]


def origins(scope, info, panel):
    """Yield each channel separately, aligned by physical role rather than column index."""
    if scope == "pairs":
        row, = info
        mask = int(row["subject"] == "U2" and bool(row["caution"]))
        head = tuple(row[k] for k in KEYS)
        for t, (contrast, part) in enumerate(panel.labels):
            for h, role in enumerate(("common", "substituted")):
                old, new = ((row["common"], row["common"]) if not h else (row["old"], row["new"]))
                yield t, h, role, part, (*head, mask, role, old, new, contrast, part)
    else:
        row = info[0]
        for t, label in enumerate(panel.labels):
            if scope == "mesh":
                item = info[t]
                require(label == item["label"], "channel alignment")
                suffix = item["id"], item["shape"], item["material"]
                part = "raw"
            else:
                suffix = label
                part = label[1]
            for h, lead in enumerate(row["leads"].split("+")):
                yield t, h, "installed", part, (*channel_meta(row, lead), *suffix)


def tally(counter, reason1, reason2, hidden, percent, source):
    """Counts of causes intentionally overlap. Status counts are disjoint."""
    counter["rows"] += 1
    counter["available_L1"] += int(reason1 != c.MISSING)
    counter["pass_L1"] += int(reason1 == 0)
    if reason2 == c.MISSING:
        counter["missing_L2"] += 1
    elif reason2 == c.ABSENT:
        counter["absent_part"] += 1
    elif reason2 == 0:
        counter["pass_L2"] += 1
        counter["source_only_L2"] += int(bool(source))
        counter["eligible_L2"] += int(not source)
        counter["passed_both"] += int(reason1 == 0 and not source)
    else:
        counter["failed_L2"] += 1
        counter["zero_L2"] += int(bool(reason2 & c.ZERO))
        counter["sign_L2"] += int(bool(reason2 & (c.SIGN_MESH | c.SIGN_REMAP | c.SIGN_TOTAL)))
        counter["mesh_L2"] += int(bool(reason2 & c.MESH))
        counter["remap_L2"] += int(bool(reason2 & c.REMAP))
        counter["total_L2"] += int(bool(reason2 & c.TOTAL))
        counter["hidden_L2"] += hidden
    counter["percent_checked_L2"] += int(percent >= 0)
    counter["percent_fail_L2"] += int(percent == 0)


def emit(panel, scope, info, review, focus, original=None):
    chk = panel.check
    acceptable = panel.eligible()
    for t, h, role, part, keys in origins(scope, info, panel):
        joint = int(acceptable[t, h, c.STEP] and acceptable[t, h, c.HEART])
        direction = ""
        if joint:
            step, derivative = chk.data[t, h, [c.STEP, c.HEART], -1]
            direction = "same" if (step > 0) == (derivative < 0) else "opposite"
        for k, metric in enumerate(c.METRICS):
            index = (t, h, k)
            absolute = scope == "mesh" and k < 2
            reason1, reason2 = int(chk.l1[index]), int(chk.l2[index])
            source = int(panel.support[index])
            hidden = int(chk.hidden[index])
            pct1, pct2 = int(chk.one1[index]), int(chk.one2[index])
            group = review[scope, keys[0], role, part, metric]
            tally(group, reason1, reason2, hidden, pct2, source)
            # One count per comparison, on the heart step, never again on its derivative.
            if k == c.STEP:
                group["heart_both_L2"] += joint
                group["heart_opposite_L2"] += int(direction == "opposite")
            vals = tuple(map(decimal, chk.data[index]))
            diffs = tuple(map(decimal, chk.changes[index]))
            drift = ratio = ""
            if reason2 not in (c.MISSING, c.ABSENT):
                drift = max(map(abs, diffs[1:]))
                if not absolute and drift:
                    q = abs(vals[-1]) / drift
                    if math.isfinite(q):
                        ratio = q
            ends = () if original is None else tuple(decimal(v[index][-1]) for v in original)
            ok = int(acceptable[index])
            fields = (*keys, *ends, metric, *vals, *diffs,
                      status(reason1, absolute), c.CODES[reason1],
                      status(reason2, absolute), c.CODES[reason2],
                      "" if reason2 == c.MISSING else hidden,
                      "" if pct1 < 0 else pct1, "" if pct2 < 0 else pct2,
                      c.SUPPORT[source], ok, drift, ratio,
                      joint if k == c.STEP else "", direction if k == c.STEP else "")
            if (scope != "mesh" and keys[-2] in FOCUS and metric in THREE and
                    part in ("change", "interaction")):
                focus[scope].append(dict(zip(HEADERS[scope], fields, strict=True)))
            yield fields


def alternatives(info, panel, specs):
    # reference_core_x_layer.joint duplicates reference_add_both.change.
    # Keep both in the factorial breakdown, only the direct contrast in the range.
    lookup = {(s["name"], "joint" if s["q11"] else "change"): s["q11"] or s["q10"]
              for s in specs if s["q00"] == c.BASELINE and s["name"] != "reference_core_x_layer"}
    ix = {lookup[key]: t for t, key in enumerate(panel.labels) if key in lookup}
    require(len(lookup) == len(ix) == 29 and set(ix) == {r["label"] for r in info} - {c.BASELINE},
            "reference coverage")
    return ix


def shifts(info, panel, specs):
    """All 29 alternatives versus the same reference. No duplicate variants."""
    ix = alternatives(info, panel, specs)
    good = panel.eligible()
    row = info[0]
    for h, lead in enumerate(row["leads"].split("+")):
        for k, metric in enumerate(c.METRICS):
            points = [(label, float(panel.check.data[t, h, k, -1]), bool(good[t, h, k]))
                      for label, t in ix.items()]
            observed = [r for r in points if math.isfinite(r[1])]
            kept = [r for r in observed if r[2]]
            result = dict(zip(META, channel_meta(row, lead), strict=True),
                          metric=metric, planned=29, observed=len(observed), eligible=len(kept),
                          down=sum(p[1] < 0 for p in kept), up=sum(p[1] > 0 for p in kept))
            for suffix, rows in (("all", observed), ("eligible", kept)):
                for name, func in (("min", min), ("max", max)):
                    case = func(rows, key=lambda x: x[1]) if rows else None
                    result[name+"_"+suffix] = case[1] if case else ""
                    result[name+"_case_"+suffix] = case[0] if case else ""
            yield result


def within(info, panel, specs):
    """Difference of magnitudes within a fixed setup, not a difference of two recordings."""
    row = info[0]
    leads = row["leads"].split("+")
    if len(leads) != 2:
        return
    order = alternatives(info, panel, specs)
    v = panel.check.data
    gap = c.screen(abs(v[:, 0])-abs(v[:, 1]))
    eligible = panel.eligible()
    for label, t in order.items():
        for k, metric in enumerate(c.METRICS):
            if metric not in THREE:
                continue
            flags = [leads[i] for i in range(2) if not eligible[t, i, k]]
            if k == c.STEP:
                flags.extend(leads[i]+"_Jheart" for i in range(2) if not eligible[t, i, c.HEART])
            reasons = int(gap.l2[t, k])
            delta = decimal(gap.data[t, k, -1])
            smaller = "" if reasons or flags else leads[int(delta > 0)]
            yield dict(subject=row["subject"], base=row["base"], caution=row["caution"],
                       disputed_U2=row["disputed_U2"], alternative=label, metric=metric,
                       first=leads[0], second=leads[1],
                       first_effect=decimal(v[t, 0, k, -1]), second_effect=decimal(v[t, 1, k, -1]),
                       magnitude_gap=delta, mesh_L2=decimal(gap.changes[t, k, 1]),
                       remap_L2=decimal(gap.changes[t, k, 2]), total_L2=decimal(gap.changes[t, k, 3]),
                       reason_L1=c.CODES[int(gap.l1[t, k])], reason_L2=c.CODES[reasons],
                       unresolved_inputs=" ".join(flags), smaller_L2=smaller)


def factorial(info, panel, specs):
    """Which components remain uncertain even when the joint response is stable?"""
    row = info[0]
    indices = {label: n for n, label in enumerate(panel.labels)}
    eligible = panel.eligible()
    for s in specs:
        if not s["q11"]:
            continue
        terms = [indices[s["name"], part] for part in c.FACTORS]
        for h, lead in enumerate(row["leads"].split("+")):
            for k, metric in enumerate(c.METRICS):
                good = eligible[terms, h, k]
                codes = panel.check.l2[terms, h, k]
                values = panel.check.data[terms, h, k, -1]
                def names(mask):
                    return " ".join(x for x, b in zip(c.FACTORS, mask, strict=True) if b)
                lost = (codes == c.MISSING)
                absent = (codes == c.ABSENT)
                uncertain = ~good & ~lost & ~absent
                yield dict(zip(META, channel_meta(row, lead), strict=True),
                           contrast=s["name"], metric=metric,
                           **dict(zip(c.FACTORS, map(decimal, values), strict=True)),
                           missing=names(lost), absent=names(absent), uncertain=names(uncertain),
                           joint_only_warning=int(good[2] and uncertain.any()),
                           interaction_eligible=int(good[-1]), all_five_eligible=int(good.all()))


def heart_rows(info, panel):
    """A first-order diagnostic. It does not impose a new cutoff on a finite increment."""
    for t, r in enumerate(info):
        for h, channel in enumerate(r["leads"].split("+")):
            signals = panel.check.data[t, h]
            for j, (level, variant) in enumerate(c.GRIDS):
                step = float(signals[c.STEP, j])
                derivative = float(signals[c.HEART, j])
                predicted = -1000. * c.arm_data.series.STEP * derivative
                present = math.isfinite(step)
                sign = ("" if not present else "zero" if not predicted or not step
                        else "same" if (step > 0) == (predicted > 0) else "opposite")
                yield dict(zip(META, channel_meta(r, channel), strict=True),
                           id=r["id"], level=level, integration=variant,
                           heart_step_mohm=decimal(step), linear_mohm=decimal(predicted),
                           difference_mohm=decimal(step-predicted), sign=sign)


def store(out, name, columns, rows, files):
    """One CSV in memory at a time. queue.write checks or atomically creates immutable outputs."""
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(columns)
    count = 0
    for row in rows:
        require(len(columns) == len(row), "column count: "+name)
        writer.writerow(row)
        count += 1
    raw = text.getvalue().encode("utf-8")
    text.close()
    queue.write(out/name, raw)
    files[name] = dict(rows=count, sha256=queue.digest(raw))


def store_dicts(out, name, rows, files):
    columns = tuple(rows[0])
    store(out, name, columns, (tuple(r[k] for k in columns) for r in rows), files)


def by_scope(review):
    groups = []
    for (scope, subject, role, part, metric), counters in sorted(review.items()):
        r = dict(scope=scope, subject=subject, role=role, part=part, metric=metric)
        r.update({k: counters[k] for k in COUNTS})
        require(r["rows"] == r["missing_L2"] + r["absent_part"] + r["pass_L2"] + r["failed_L2"]
                and r["pass_L2"] == r["eligible_L2"] + r["source_only_L2"], "denominator")
        groups.append(r)
    return groups


def rollup(groups, scope, metric=None, part=None):
    selected = [g for g in groups if g["scope"] == scope and
                (metric is None or metric == g["metric"]) and (part is None or part == g["part"])]
    return {k: sum(g[k] for g in selected) for k in COUNTS}


def summarize(out, records):
    """Write the final or partial analysis, including refusals. Return strict JSON counters.

    out: existing separate output directory. Keys of records: (1|2, 'inherit'|'fresh',
    design id). Values must already have passed outcomes.response in the parent queue.
    """
    out = Path(out)
    require(out.is_dir(), "expected existing analysis directory")
    rows, excluded, specs, matches = c.catalog()
    cells, inventory = c.collect(records, rows)
    tasks = {base: [r for r in rows if r["base"] == base] for base in cells}
    setups = {base: group[0] for base, group in tasks.items()}
    files, review, focus = {}, defaultdict(Counter), defaultdict(list)
    status = Counter(r["status"] for r in inventory)
    require(sum(status.values()) == 1920 and status["missing"] == 1920 - len(records), "inventory")
    store_dicts(out, "records.csv", inventory, files)
    store_dicts(out, "excluded.csv", [{k: r[k] for k in ("id", "exclusion", "caution", "disputed_U2")}
                                     for r in excluded], files)
    raw = {base: c.raw_panel(grid) for base, grid in cells.items()}
    effects = {base: c.contrasts(grid, raw[base], specs) for base, grid in cells.items()}

    def pairs():
        for match in matches:
            panel, old, new = c.pair_panel(match, setups, effects)
            yield from emit(panel, "pairs", [match], review, focus, (old, new))

    for scope, source in (("mesh", raw), ("contrasts", effects)):
        store(out, scope+".csv", HEADERS[scope],
              (line for base, panel in source.items()
               for line in emit(panel, scope, tasks[base], review, focus)), files)
    store(out, "pairs.csv", HEADERS["pairs"], pairs(), files)
    groups = by_scope(review)
    spread = [x for base, panel in effects.items() for x in shifts(tasks[base], panel, specs)]
    heart = [x for base, panel in raw.items() for x in heart_rows(tasks[base], panel)]
    same = [x for base, panel in effects.items() for x in within(tasks[base], panel, specs)]
    components = [x for base, panel in effects.items() for x in factorial(tasks[base], panel, specs)]
    for name, table in (("review.csv", groups), ("shifts.csv", spread), ("heart.csv", heart),
                        ("within.csv", same), ("factorial.csv", components)):
        store_dicts(out, name, table, files)
    counts = {scope: rollup(groups, scope) for scope in SCOPES}
    for scope, n in zip(SCOPES, (12600, 88200, 188160), strict=True):
        require(files[scope+".csv"]["rows"] == counts[scope]["rows"] == n, "lost comparison")
    require(len(spread) == 420 and len(heart) == 3600, "missing diagnostic")
    require(len(same) == 1218 and len(components) == 13020, "incomplete comparisons")
    info = dict(status=c.arm_data.STATUS, series_II=c.VERSION_II, design_sha256=c.PINS["design.csv"],
                complete=status["ok"] == 1920, expected=1920, received=len(records), accepted=status["ok"],
                missing=status["missing"], invalid=status["invalid"], blocked=status["blocked"],
                sequence_gaps=sum(r["sequence_gap"] for r in inventory),
                cases=len(rows), excluded=len(excluded), setups=len(cells), matched_pairs=len(matches),
                posterior_cases=sum(bool(r["caution"]) for r in rows),
                disputed_U2_cases=sum(int(r["disputed_U2"]) for r in rows),
                specs=len(specs), terms=210, heart_opposite=sum(r["sign"] == "opposite" for r in heart),
                joint_only_warnings=sum(r["joint_only_warning"] for r in components),
                within_resolved=sum(bool(r["smaller_L2"]) for r in same),
                heart_available=sum(bool(r["sign"]) for r in heart),
                counts=counts, files=files)
    report = render(info, groups, focus, spread, inventory, rollup, same).encode("utf-8")
    queue.write(out/"result.md", report)
    files["result.md"] = dict(sha256=queue.digest(report))
    for name, stats in files.items():
        require(queue.digest((out/name).read_bytes()) == stats["sha256"], "failed verification: "+name)
    queue.encode(info)
    return info
