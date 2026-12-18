"""Внешняя приёмка состояний. Один R–R и неизменные физические площадки."""

from collections import defaultdict
from itertools import product
from math import isfinite
from parents import require, read, sha
from layout import inventory, rank, PILOT

REPEATS = set(product((1, 2), (1024, 4096), ("nearest", "soft")))


def cases(parents, groups, include="all"):
    """Допуск только при полном перекрёстном контроле. Отсутствие хотя бы одного шага учитывается явно."""
    by_id = {x["batch_id"]: x for x in parents}
    expected = defaultdict(set)
    for k, item in by_id.items():
        expected[item["set_id"], item["anchor"]].add(k)
    jobs = defaultdict(list)
    for g in groups:
        require(g["group"] in ("real", "approx"), "stage")
        ks = g["batch_ids"]
        members = [by_id[k] for k in ks]
        key = {(x["set_id"], x["anchor"], x["level"]) for x in members}
        require(len(key) == 1 and len(ks) == len(set(ks)), "cohort")
        name, anchor, level = key.pop()
        jobs[name, anchor, g["group"]].append(g)
    out = []
    refused = []
    for group in ("real", "approx"):
        if include != "all" and include != group:
            continue
        for key in sorted(expected, key=rank):
            tag = (*key, group)
            bucket = jobs[tag]
            ids = [k for g in bucket for k in g["batch_ids"]]
            require(len(ids) == len(set(ids)), "duplicate job")
            if set(ids) != expected[key]:
                refused.append(tag)
                continue
            require(
                {
                    (by_id[k]["level"], by_id[k]["points"], by_id[k]["policy"])
                    for k in ids
                }
                == REPEATS
                and len(ids) == 8,
                "grid",
            )
            out.append(
                dict(
                    set_id=key[0],
                    anchor=key[1],
                    group=group,
                    control=key in PILOT,
                    ids=sorted(ids),
                    jobs=sorted(g["id"] for g in bucket),
                )
            )
    real = {(u["set_id"], u["anchor"]) for u in out if u["group"] == "real"}
    kept = []
    for row in out:
        if (row["set_id"], row["anchor"]) not in real:
            refused.append((row["set_id"], row["anchor"], row["group"]))
        else:
            kept.append(row)
    require(real and all(x in real for x in PILOT), "control set missing")
    return kept, refused


def response(root, parent, stage):
    k = parent["batch_id"]
    d = root / k / stage
    f = d / "accepted.json"
    h = sha(f)
    a = read(f)
    require(
        a["batch_id"] == k
        and a["group"] == stage
        and a["source"] == parent["source"]
        and a["parent_request_sha"] == parent["request_sha"]
        and a["parent_accepted_sha"] == parent["accepted_sha"]
        and a["request_sha"] == sha(d / "request.json")
        and a["response_sha"] == sha(d / "response.json"),
        "receipt",
    )
    require(
        all(
            0 <= a[var] < 1.0e-7
            for var in ("max_common", "residual", "identity", "reciprocity")
        ),
        "solver",
    )
    if parent["points"] == 4096 or a["domain"] == "strict":
        require(0 <= a["zero_shift_ohm"] < 1.0e-7, "baseline")
    rows = {}
    for t in a["rows"]:
        key = (t["key"], t["lead"])
        require(
            key not in rows
            and all(
                t[x] == parent[x]
                for x in ("anchor", "set_id", "level", "points", "policy", "batch_id")
            )
            and t["group"] == stage
            and all(isfinite(t[x]) for x in ("z_ohm", "dz_mohm", "volume_ml")),
            "invalid row",
        )
        rows[key] = t
    require(rows and sha(f) == h, "unstable")
    return rows, h, a["domain"]


def test_grid(answers):
    """Абсолютный допуск по Z и разброс ΔZ на обеих квадратурах и сетках."""
    require(set(answers) == REPEATS, "coverage")
    controls = []
    for policy in ("nearest", "soft"):
        tab = {(lev, p): a for (lev, p, q), a in answers.items() if q == policy}
        ref = tab[2, 4096]
        require(ref and all(set(t) == set(ref) for t in tab.values()), "different keys")
        for u, v in (
            ((1, 1024), (2, 1024)),
            ((1, 4096), (2, 4096)),
            ((1, 1024), (1, 4096)),
            ((2, 1024), (2, 4096)),
        ):
            ratios = []
            dz = []
            for key in ref:
                x, y = tab[u][key], tab[v][key]
                ratios.append(
                    abs(x["z_ohm"] - y["z_ohm"]) / (0.02 + 0.005 * abs(y["z_ohm"]))
                )
                dz.append(abs(x["dz_mohm"] - y["dz_mohm"]))
            controls.append(
                dict(policy=policy, a=u, b=v, ratio=max(ratios), spread_mohm=max(dz))
            )
    return controls


def inspect(root, case, parents):
    frames, _ = inventory()
    anchor = case["anchor"]
    answers = {}
    hashes = {}
    domains = set()
    for k in case["ids"]:
        p = parents[k]
        obj, h, dom = response(root, p, case["group"])
        domains.add(dom)
        if case["group"] == "real":
            names = {anchor + "_" + str(pct) for pct in frames[anchor]}
            require({key[0] for key in obj} == names, "missing phase")
        else:
            real, prior, domain = response(root, p, "real")
            domains.add(domain)
            hashes["real/" + k] = prior
            require(any("__" in key[0] for key in obj), "no approximation")
            for key, t in obj.items():
                if t["zero"]:
                    require(
                        abs(t["z_ohm"] - real[key]["z_ohm"]) < 1.0e-7, "common zero"
                    )
        answers[p["level"], p["points"], p["policy"]] = obj
        hashes[k] = h
    require(len(domains) == 1, "mixed domains")
    tests = test_grid(answers)
    return dict(
        passed=all(t["ratio"] <= 1 for t in tests),
        checks=tests,
        answers=hashes,
        domain=domains.pop(),
    )
