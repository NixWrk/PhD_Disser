"""Independent arithmetic for the predeclared series II contrasts (no solver imports)."""

from collections import Counter
import math

PARTS = ("near_I", "near_V", "distal_rest", "join", "other_soft", "lung", "bone", "heart", "fat")
MODES = ("base", "arm_up", "heart_down", "both", "join_up", "soft_up", "lung_up", "fat_up")
METRICS = {"Z_ohm": 118, "delta_mohm": 98, "J_ohm": 180}
BASES = (
    "U1_A",
    "U2_A",
    "U1_A_T4",
    "U2_A_T3",
    "U2_A_T4",
    "U1_T4_R100",
    "U1_T4_R200",
    "U2_T3_R100",
    "U2_T3_R200",
    "U2_T4_R100",
    "U2_T4_R200",
)
EXTRA = ("U1_A_R100", "U1_A_R200", "U2_A_R100", "U2_A_R200", "U2_T3_T4")
BASE_ONLY = ("U1_A_T4", "U2_A_T3", "U2_A_T4")
STATES = ((1, "inherit"), (1, "fresh"), (2, "inherit"), (2, "fresh"))
IDENTITY = ("subject", "leads", "channel", "level", "metric", "parameter")
VALUES = ("previous", "inherit", "fresh", "mesh", "remap", "total")
FLAGS = (
    "mesh_pass",
    "remap_pass",
    "total_pass",
    "limit_pass",
    "one_percent_pass",
    "sign_stable",
    "unresolved",
)


class AuditError(ValueError):
    """Only raise with a safe label or a planned task identifier, never raw input."""


def need(ok, msg):
    if not ok:
        raise AuditError(msg)


def modes(key):
    return ("base",) if key in BASE_ONLY else MODES


def source_id(base, mode):
    return base if mode == "base" else base + "_" + mode


def posterior(leads):
    return "posterior_contour" if any(k in ("R100", "R200") for k in leads) else ""


def validate_design(tasks):
    """Enumerate all physical sets independently of the refinement generator."""
    expected = {}
    for key in BASES:
        s, *leads = key.split("_")
        flag = posterior(leads) if s == "U2" else ""
        for mode in modes(key):
            source = source_id(key, mode)
            for level, variant in STATES:
                tag = source + f"_L{level}_{variant}"
                expected[tag] = (s, leads, mode, source, level, variant, flag)
    need(len(tasks) == len(expected) == 268, "task count")
    for q in tasks:
        fields = ("subject", "leads", "mode", "source", "level", "variant", "flag")
        need(
            expected.pop(q["id"], None) == tuple(q[k] for k in fields) and not q["hold"] and not q["control"],
            "physical set, variant or caution",
        )
    need(not expected, "missing tasks")


def identity(row):
    return tuple(str(row[k]) for k in IDENTITY)


def comparison(kind, a, b, c):
    """Signed errors and acceptance. No tolerance is added to the physical criteria."""
    need(kind in METRICS and all(math.isfinite(x) for x in (a, b, c)), "nonfinite metric")
    d = (b - a, c - b, c - a)
    need(
        all(math.isfinite(x) for x in d)
        and math.isclose(math.fsum(d[:2]), d[2], rel_tol=1e-12, abs_tol=1e-12),
        "nonclosure",
    )
    result = dict(zip(VALUES, (a, b, c, *d), strict=True))
    result.update(dict.fromkeys(FLAGS, ""))
    if kind == "Z_ohm":
        tests = [int(abs(diff) <= 0.02 + 0.005 * abs(end)) for diff, end in zip(d, (b, c, c), strict=True)]
        result.update(zip(FLAGS[:3], tests, strict=True))
        result["limit_pass"] = int(all(tests))
        result["one_percent_pass"] = int(abs(d[2]) <= 0.01 * abs(c))
    else:
        same = all(x > 0 for x in (a, b, c)) or all(x < 0 for x in (a, b, c))
        result["sign_stable"] = int(same)
        result["unresolved"] = int(not same or any(abs(err) >= abs(c) for err in d))
    return result


def z(record, i):
    return record["T"][2 * i + 1][2 * i]


def measures(data):
    """Index by physical set before taking any difference. Missing modes stay absent."""
    result = {}
    for base in BASES:
        s, *leads = base.split("_")
        cases = {mode: data[source_id(base, mode)] for mode in modes(base) if source_id(base, mode) in data}
        if not cases:
            continue
        need("base" in cases, "missing reference " + base)
        for i, channel in enumerate(leads):
            key = (s, "+".join(leads), channel)
            impedances = {m: z(v, i) for m, v in cases.items()}
            for label, value in zip(PARTS, cases["base"]["J"][i], strict=True):
                result[(*key, "J_ohm", label)] = value
            for mode, value in impedances.items():
                result[(*key, "Z_ohm", mode)] = value
                if mode == "base":
                    continue
                if mode == "both":
                    need({"arm_up", "heart_down"} <= cases.keys(), "missing interaction controls")
                    # Four absolute values, rather than the three increments used by series II.
                    change = math.fsum(
                        [value, impedances["base"], -impedances["arm_up"], -impedances["heart_down"]]
                    )
                else:
                    change = value - impedances["base"]
                result[(*key, "delta_mohm", mode)] = 1000 * change
    return result


def rebuild(initial, tasks, answers):
    buckets = {k: {} for k in STATES}
    for q in tasks:
        if q["id"] in answers:
            dst = buckets[q["level"], q["variant"]]
            need(q["source"] not in dst, "duplicate source")
            dst[q["source"]] = answers[q["id"]]
    prior = measures(initial)
    need(Counter(k[3] for k in prior) == METRICS, "incomplete L0 measurements")
    rows = []
    for level in (1, 2):
        mesh = measures(buckets[level, "inherit"])
        fresh = measures(buckets[level, "fresh"])
        need(fresh.keys() <= mesh.keys() <= prior.keys(), "missing refinement prerequisite")
        for key in sorted(fresh):
            subject, leads, channel, kind, name = key
            flag = posterior(leads.split("+")) if subject == "U2" else ""
            rows.append(
                dict(
                    subject=subject,
                    leads=leads,
                    channel=channel,
                    level=level,
                    metric=kind,
                    parameter=name,
                    caution=flag,
                    **comparison(kind, prior[key], mesh[key], fresh[key]),
                )
            )
        prior = fresh
    need(len(rows) == len({identity(r) for r in rows}), "duplicate comparison")
    return rows


def summary(rows):
    """Reconstruct the original summary columns only."""
    zrows = [r for r in rows if r["metric"] == "Z_ohm"]
    failed = [r for r in zrows if not r["limit_pass"]]
    return dict(
        Z_failed=len(failed),
        Z_cancellation=sum(r["total_pass"] for r in failed),
        Z_base_failed=sum(r["parameter"] == "base" for r in failed),
        Z_one_percent_failed=sum(not r["one_percent_pass"] for r in zrows),
        delta_unresolved=sum(r["unresolved"] for r in rows if r["metric"] == "delta_mohm"),
        J_unresolved=sum(r["unresolved"] for r in rows if r["metric"] == "J_ohm"),
        rows=dict(Counter(r["metric"] for r in rows)),
    )


def mandatory(row):
    return row["level"] == 2 and (
        row["metric"] == "Z_ohm"
        or (row["metric"], row["parameter"]) in {("delta_mohm", "heart_down"), ("J_ohm", "heart")}
    )


def failures(row):
    if row["metric"] == "Z_ohm":
        return [k for k in ("mesh", "remap", "total") if row[k + "_pass"] == 0]
    return ([] if row["sign_stable"] else ["sign"]) + [
        k for k in ("mesh", "remap", "total") if abs(row[k]) >= abs(row["fresh"])
    ]


def diagnostic(row):
    reasons = failures(row)
    need(bool(reasons) == (row["limit_pass"] == 0 or row["unresolved"] == 1), "flag mismatch")
    margins = {
        name + "_margin_ohm": (
            0.02 + 0.005 * abs(row[end]) - abs(row[name]) if row["metric"] == "Z_ohm" else None
        )
        for name, end in (("mesh", "inherit"), ("remap", "fresh"), ("total", "fresh"))
    }
    return dict(
        row,
        **margins,
        posterior=posterior(row["leads"].split("+")),
        mandatory=int(mandatory(row)),
        issues=" ".join(reasons),
        unresolved_or_coarse=int(bool(reasons) or row["level"] == 1),
    )


def heart_table(rows):
    """Same-set derivative and heart step. A missing perturbation is never filled with zero."""
    data = {identity(r): r for r in rows}
    heart = []
    for r in rows:
        if (r["metric"], r["parameter"]) != ("J_ohm", "heart"):
            continue
        prefix = identity(r)[:4]
        base = "_".join([r["subject"], *r["leads"].split("+")])
        step = data.get((*prefix, "delta_mohm", "heart_down"))
        issue = "not_designed" if base in BASE_ONLY else "pending"
        # -0.001 log step multiplied by 1000 mOhm/Ohm is exactly -1.
        heart.append(
            dict(
                subject=r["subject"],
                leads=r["leads"],
                channel=r["channel"],
                level=r["level"],
                posterior=posterior(r["leads"].split("+")),
                caution=r["caution"],
                J_heart_ohm=r["fresh"],
                J_unresolved=r["unresolved"],
                step_state="checked" if step else issue,
                heart_step_mohm=step["fresh"] if step else None,
                step_unresolved=step["unresolved"] if step else None,
                step_minus_linear_mohm=step["fresh"] + r["fresh"] if step else None,
            )
        )
    return heart


def groups(rows):
    """Disjoint subsets of Z, J and step responses, with separate failure counts."""
    out = []
    for metric, parameter in sorted({(r["metric"], r["parameter"]) for r in rows}):
        part = [r for r in rows if (r["metric"], r["parameter"]) == (metric, parameter)]
        reasons = [failures(r) for r in part]
        out.append(
            dict(
                metric=metric,
                parameter=parameter,
                n=len(part),
                failed=sum(bool(x) for x in reasons),
                sign_failed=sum("sign" in x for x in reasons),
                mesh_failed=sum("mesh" in x for x in reasons),
                remap_failed=sum("remap" in x for x in reasons),
                total_failed=sum("total" in x for x in reasons),
                one_percent_failed=sum(not r["one_percent_pass"] for r in part)
                if metric == "Z_ohm"
                else None,
                min_fresh=min(r["fresh"] for r in part),
                max_fresh=max(r["fresh"] for r in part),
                max_abs_total=max(abs(r["total"]) for r in part),
            )
        )
    return out


def statistics(rows, full):
    stats = {}
    for level in (1, 2):
        part = [r for r in rows if r["level"] == level]
        h = summary(part)
        heart = [r for r in part if r["metric"] == "J_ohm" and r["parameter"] == "heart"]
        step = [r for r in part if r["metric"] == "delta_mohm" and r["parameter"] == "heart_down"]
        inter = [r for r in part if r["metric"] == "delta_mohm" and r["parameter"] == "both"]
        base_z = [r for r in part if r["metric"] == "Z_ohm" and r["parameter"] == "base"]
        if full:
            need(
                h["rows"] == METRICS
                and (len(part), len(heart), len(step), len(inter), len(base_z)) == (396, 20, 14, 14, 20),
                "incomplete metric scope L" + str(level),
            )
        stats[str(level)] = dict(
            h,
            Z_base_n=len(base_z),
            Z_modified_failed=h["Z_failed"] - h["Z_base_failed"],
            heart_J_n=len(heart),
            heart_J_unresolved=sum(r["unresolved"] for r in heart),
            heart_step_n=len(step),
            heart_step_unresolved=sum(r["unresolved"] for r in step),
            interaction_n=len(inter),
            interaction_unresolved=sum(r["unresolved"] for r in inter),
            groups=groups(part),
            disputed_U2_rows=sum(bool(r["caution"]) for r in part),
        )
        for component in ("mesh", "remap", "total"):
            name = component + "_margin_ohm"
            candidates = [(diagnostic(r)[name], identity(r)) for r in part if r["metric"] == "Z_ohm"]
            if candidates:
                margin, where = min(candidates)
                stats[str(level)]["minimum_" + name] = dict(value=margin, key=list(where))
    return stats


def blockers(rows):
    return ["|".join((*identity(r), ",".join(failures(r)))) for r in rows if mandatory(r) and failures(r)]
