"""Audit IV and export electrical observations. No validation geometry in a working operator."""
from pathlib import Path
import sys
import csv
import collections
import itertools
import math
import time

HERE = Path(__file__).resolve().parent
DATA = HERE / "private"
CT = HERE.parents[1]
IV = CT / "motion_series/electric"
V4 = "3f913269fcf41f5cebe67b79f947c5beafd50283e7f3b13e09acfab99b6b7e03"
INPUT = IV / "private/runs" / V4
sys.path.insert(0, str(IV))
import autonomous4 as iv
from domain4 import read, write, sha, digest, encode, check, np, RR, packet, FULL, record
from results4 import get, gather, metric, save

POLICIES = ("soft", "nearest")


def status():
    check(sha(INPUT / "plan.json") == V4, "IV changed")
    state = read(INPUT / "status.json")["jobs"]
    check(len(state) == 222 and set(state.values()) <= {"ok", "pending", "running", "retry", "waiting"},
          "IV stopped, consult status")
    if len([v for v in state.values() if v == "ok"]) < 222:
        return False
    return (INPUT / "complete.json").is_file() and (INPUT / "summary.json").is_file()


def ready():
    check(status(), "incomplete IV")
    study = iv.Series()
    check(study.version == V4 and study.out == INPUT and len(study.jobs) == 222 and
          study.fields == 70256 and len(study.plan["blocked"]) == 79, "scope IV")
    gate = read(INPUT / "gate.json")
    receipts = study.audit()
    check(len(receipts) == 222 and gate == {k:receipts[k] for k in list(study.jobs)[:2]} and
          read(INPUT / "complete.json") == dict(version=V4, products=receipts), "audit IV")
    summary = read(INPUT / "summary.json")
    table = INPUT / "comparisons.csv"
    check(summary == dict(version=V4, packages=222, fields=70256, rows=36000,
                          counts=dict(calculated=32040, conflict=3960), sha=sha(table),
                          scope="hidden_reference_only"), "IV summary")
    return study, summary


def collect(study):
    out, qc = {}, collections.Counter()
    for case, setup in study.cases.items():
        phases = {}
        for j in study.jobs.values():
            if j["case"] != case or not set(j["names"]).intersection(iv.STATES):
                continue
            key = j["id"]
            _, z, ans = get(study, key)
            for i, row in enumerate(ans["rows"]):
                if row["name"] not in iv.STATES:
                    continue
                tag = (row["name"], j["level"])
                check(tag not in phases, "duplicate phase")
                phases[tag] = (z[i], [np.atleast_1d(v["J"]) for v in row["values"]])
        check(len(phases) == 24, "missing reference mask")
        for rr, points in RR.items():
            z = np.array([[phases[packet(rr, p, FULL), l][0] for l in (1, 2)] for p in points])
            check(z.shape == (len(points), 2, 4, len(setup["leads"])), "grid")
            for level in (1, 2):
                anchor = phases[packet(rr, points[0], FULL), level]
                for ip, policy in enumerate(POLICIES):
                    y = np.diff(z[:,level-1,2+ip,:], axis=0)*1000
                    out[case, rr, level, policy] = dict(
                        anchor_z=anchor[0][2+ip].tolist(), anchor_j=anchor[1][2+ip].tolist(),
                        leads=setup["leads"], y=y.tolist())
            for i, p in enumerate(points[:-1]):
                for ip, policy in enumerate(POLICIES):
                    for c, lead in enumerate(setup["leads"]):
                        x = 1000*(z[i+1,:,:,c]-z[i,:,:,c])[:,ip::2]
                        qc[case, lead, rr, p, points[i+1], policy] = metric(x)
    check(len(out) == 88 and len(qc) == 400, "incomplete channel catalogue")
    return out, dict(qc)


TERMS = (iv.VOLUME, iv.SHIFT, iv.SHAPE, iv.ROTATE)


def interaction(row, components, full):
    """A missing isolated geometry invalidates only this decomposition."""
    names = ("interaction_mohm", "interaction_drift_mohm", "interaction_resolved")
    check(set(components) == set(TERMS), "incomplete isolated catalogue")
    if any(v is None for v in components.values()):
        check(all(row[k] == "" for k in names), "unexpected interaction across a conflict")
        return "", ""
    x, drift, resolved = (float(row[names[0]]), float(row[names[1]]), int(row[names[2]]))
    check(math.isfinite(x) and math.isfinite(drift) and drift >= 0 and resolved in (0, 1)
          and abs(x - (full - sum(components.values()))) < 1.e-6, "invalid interaction")
    return x, resolved


def comparisons(study, summary, full):
    counts, ids, groups, records = collections.Counter(), set(), {}, []
    terms, native = collections.defaultdict(dict), {}
    worst = dict(residual=0., reciprocity=0., mesh_ohm=0., quadrature_ohm=0.)
    last = {}
    for key, job in study.jobs.items():
        _, z, ans = get(study, key)
        if job["level"] == 2:
            check(last[0] == key[:-1], "grid order")
            worst["mesh_ohm"] = max(worst["mesh_ohm"], float(abs(z-last[1]).max()))
        last = (key[:-1], z)
        worst["quadrature_ohm"] = max(worst["quadrature_ohm"], float(abs(z[:,2:]-z[:,:2]).max()))
        for row in ans["rows"]:
            for a in row["values"]:
                for k in ("residual", "reciprocity"):
                    worst[k] = max(worst[k], a["qc"][k])
    forms = study.d.prep.plan["models"]
    with (INPUT / "comparisons.csv").open(newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            key = (r["case"], r["lead"], int(r["rr"]), int(r["start"]), int(r["stop"]), r["policy"])
            form, tag = r["form"], r["status"]
            token = (*key, form)
            check(key in full and token not in ids and form in forms, "unexpected comparison")
            ids.add(token)
            rr, p, end = key[2:5]
            allowed = all(study.table["aliases"][packet(rr, a, form)] not in study.plan["blocked"]
                          for a in (p, end))
            check(tag == ("calculated" if allowed else "conflict"), "exclusion mismatch")
            counts[tag] += 1
            if form in TERMS:
                terms[key][form] = float(r["B_mohm"]) if allowed else None
            if tag == "conflict":
                check(not any(list(r.values())[8:]), "fabricated conflict row")
                continue
            a, b, c = [float(r[k+"_mohm"]) for k in "ABC"]
            aa, drift, resolved = full[key]
            check(abs(aa-a)<1.e-6 and abs(drift-float(r["A_drift_mohm"]))<1.e-6 and
                  resolved == int(r["A_resolved"]), "reconstructed y mismatch")
            for name, val in (("A_B",a-b), ("B_C",b-c), ("A_C",a-c)):
                check(math.isfinite(val) and abs(val-float(r[name+"_mohm"]))<1.e-6, "closure")
            if form == FULL:
                check(abs(a-b)<1.e-9, "native control")
                native[key] = (r, a, drift, resolved, a-c)
            name = (key[0], key[1], rr, key[5], form)
            stats = groups.setdefault(name, [])
            stats.append((abs(a-b), abs(b-c), a*b < 0, bool(int(r["A_B_resolved"])),
                          a*b < 0 and resolved and bool(int(r["B_resolved"]))))
    check(set(native) == set(full) == set(terms), "reference coverage")
    for key, (r, a, drift, resolved, error) in native.items():
        records.append([*key, a, drift, resolved, *interaction(r, terms[key], a), error])
    check(dict(counts) == summary["counts"] and len(records) == 400, "comparison totals")
    lines = []
    for name in itertools.product(study.cases, RR, POLICIES, forms):
        case, rr, policy, form = name
        for lead in study.cases[case]["leads"]:
            cat = (case, lead, rr, policy, form)
            rows = groups.get(cat, [])
            a = np.array(rows)
            values = [*a[:,:2].mean(0), *a[:,2:].sum(0).astype(int)] if rows else [""]*5
            lines.append([*cat, len(RR[rr])-1, len(rows), *values])
    return worst, records, lines


def audit():
    study, summary = ready()
    out, full = collect(study)
    worst, native, forms = comparisons(study, summary, full)
    dest = DATA / "iv"
    dest.mkdir(parents=True, exist_ok=True)
    save(dest/"native.csv", ["setup","lead","rr","start","stop","policy","change_mohm",
         "drift_mohm","resolved","interaction_mohm","interaction_resolved","native_linear_error_mohm"], native)
    save(dest/"forms.csv", ["setup","lead","rr","policy","model","attempts","valid","mae_AB_mohm",
         "mae_BC_mohm","opposite","resolved_AB","resolved_opposite"], forms)
    packet_file = dest / "electrical.json"
    write(packet_file, encode({"_".join(map(str,k)): v for k,v in out.items()}))
    result = dict(iv=summary, complete=sha(INPUT/"complete.json"), maxima=worst,
                  tables={k:sha(dest/k) for k in ("electrical.json", "native.csv", "forms.csv")})
    write(dest/"verified.json", encode(result))
    print(result, flush=True)
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["status"]:
        print(status())
    else:
        check(sys.argv[1:] == ["verify"], "use status or verify")
        audit()
