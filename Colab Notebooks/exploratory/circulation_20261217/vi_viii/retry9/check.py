"""IX. Отдельный вход для исправленных сеток. Ни записи, ни запуска очереди."""
import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

if __package__:
    from . import references as ref
else:
    import references as ref

from check7r import catalog as c, field, geometry, prepare as reader
from check7r.catalog import require
from inverse9 import evaluate, phases, source as src

RUN = "4de91dbb1ed3f7859a07"
QUEUE_SHA = "943108b022efbe7eeb7efefe611713c8d56cd24c8b8a1d6c3df4c021d20a1241"
LEDGER = src.BASE/"weekend/private"/RUN
ROOT = src.BASE/"field7/private"/RUN


def selection(job, parents):
    chosen = {k: p for k, p in parents.items() if p["source"] == "retry"}
    units, seen = {}, set()
    for i, u in enumerate(job["units"]):
        if u["group"] != "real" or not chosen.keys() & set(u["ids"]):
            continue
        ids = set(u["ids"])
        tag = u["set_id"], u["anchor"]
        require(len(ids) == len(u["ids"]) == 8 and ids <= chosen.keys() and not ids & seen,
                "retry_scope")
        require(all((chosen[k]["set_id"], chosen[k]["anchor"]) == tag for k in ids)
                and {repeat(chosen[k]) for k in ids} == phases.REPEATS, "retry_repeats")
        units[i] = u
        seen.update(ids)
    require(seen == chosen.keys() and len(seen) == 304 and len(units) == 38, "retry_count")
    return units, chosen


def repeat(p):
    return p["level"], p["points"], p["policy"]


def context():
    job, _ = c.read(LEDGER/"queue.json", QUEUE_SHA)
    require(job["run"] == RUN and job["mode"] == "final" and job["domain"] == "expanded"
            and not job["blocked"] and len(job["units"]) == 360, "queue")
    for name, h in job["programs"].items():
        if name.startswith(("inverse9/", "check7r/")) or name == "weekend/parents.py":
            src.checked(src.BASE/name, h)
    src.checked(src.BASE/"runner7/contrast7.py",
                "634f947a665bb36463a954e4025af32d4cf264b260bb4310ff0ced6d160d9ce1")
    require(c.CHECKS == src.PHASES, "transitions")
    _, states = c.catalog()
    data = phases.named_index("final", "expanded", states)
    ctx = reader.plan_scope(ROOT, "expanded", data["parents_sha"], data["families"])
    require(ctx["preview"] is False and ctx["plan_sha"] == job["plan"] and ctx["geometry"] == "final"
            and job["parents"] == ctx["parents_sha"] and ctx["receipt_sha"] == data["receipt_sha"]
            and job["index"] == ctx["index"][1] == data["index"][1], "phase_plan")
    units, parents = selection(job, data["parents"])
    return units, parents, ctx, states


def phase_request(p, vi, ctx, expected):
    key = p["batch_id"]
    qh, rejected = ctx["scope"][key, "real"]
    q, _ = c.read(ROOT/key/"real/request.json", qh)
    field.protocol(q, p)
    require(q["group"] == "real" and q["domain"] == ctx["domain"] and q["adapter"] == ctx["adapter_sha"]
            and q["parent_id"] == vi[0]["id"] and q["parents_sha"] == ctx["parents_sha"]
            and q["index_sha"] == ctx["index"][1] and rejected == field.json_sha([])
            and q["source"] == p["source"] == "retry", "phase_request")
    field.request_states(q, p, vi, "real", ctx, expected, set())
    geo = ctx["index"][0][field.geometry_key(p, vi[0]["files"], "real")]
    geometry.check_block(geo, expected, ctx["domain"])
    require([s["key"] for s in q["steps"][1:]] == list(expected), "phase_sequence")
    return q


def verify_files(request, seen):
    for item in request["files"].values():
        path = Path(item["path"])
        if path not in seen:
            require(path.resolve(strict=True).is_relative_to(src.BASE), "nonlocal_file")
            seen[path] = src.sha(path)
        require(seen[path] == item["sha"], "mesh_or_state_sha")


def ratio(a, b):
    require(a and a.keys() == b.keys(), "grid_rows")
    return max(abs(c.number(a[k]["z_ohm"])-c.number(r["z_ohm"]))/(.02+.005*abs(r["z_ohm"]))
               for k, r in b.items())


def reference_grid(ids, six, seven, checks):
    """Повторение приёмки VI по всем шагам и проверка Z в узлах z6."""
    tested, peak = [], 0.
    for policy in ("nearest", "soft"):
        for a, b in phases.EDGES:
            x, y = (*a, policy), (*b, policy)
            r = checks[ids[x], ids[y]]
            require(r["within"] is True and r["sign_disagreements"] == 0 and
                    all(six[x][k]["dz_mohm"] * six[y][k]["dz_mohm"] > 0
                        for k in six[x] if k[1] != 0), "grid_sign")
            tested.append(dict(policy=policy, a=a, b=b, ratio=r["ratio"], spread_mohm=r["max_dz_mohm"]))
            peak = max(peak, ratio(seven[x], seven[y]))
    require(peak <= 1, "z6_grid")
    phases.verify_grid(six, tested)
    return max(r["ratio"] for r in tested), peak


def prepare():
    units, parents, ctx, states = context()
    book = ref.inventory(parents)
    packets, seen = {}, {}
    counts = Counter()
    ratios = []
    for unit in units.values():
        expected = states[unit["anchor"]]["real"]
        ids, six, seven = {}, {}, {}
        for k in unit["ids"]:
            p = parents[k]
            model, vi, q7, rows6, rows7 = ref.packet(p, book)
            real = phase_request(p, vi, ctx, expected)
            for request in (vi[0], q7, real):
                verify_files(request, seen)
            point = repeat(p)
            ids[point] = k
            six[point] = c.unique(((r["lead"], r["step_ml"]), r) for r in rows6)
            seven[point] = c.unique(((r["lead"], r["dh_ml"], r["z_mm"]), r) for r in rows7)
            packets[k] = model
            counts.update(packets=1, nodes=len(model.actual), channels=len(rows7),
                          states=len(expected), phase_leads=len(expected)*len(model.leads))
        ratios.append(reference_grid(ids, six, seven, book["checks"]))
    src.repeats(packets)
    code = {p.name: src.sha(p) for p in (Path(__file__), Path(ref.__file__))}
    audit = dict(status=src.STATUS, run=RUN, source="retry", queue_sha=QUEUE_SHA, code=code,
                 plan_sha=ctx["plan_sha"], parents_sha=ctx["parents_sha"], index_sha=ctx["index"][1],
                 retry_sha=ref.COMPLETE, protocol_sha=src.PROTOCOL, tolerance_mohm=evaluate.TAU,
                 device="Scorpion", frequency_hz=100000, groups=len(units), **counts,
                 per_anchor=dict(Counter(p["anchor"] for p in parents.values())), files=len(seen),
                 max_ratio_vi=max(x for x, _ in ratios), max_ratio_z6=max(y for _, y in ratios))
    return packets, audit, units, parents, ctx, states


def check():
    """Опорные Packet и сводка. Не обращается к ответам текущего запуска."""
    return prepare()[:2]


def completed():
    if not (LEDGER/"finished.json").is_file():
        raise ValueError("run_pending")
    done, _ = c.read(LEDGER/"finished.json")
    receipt, _ = c.read(LEDGER/"field_archive.json")
    status, _ = c.read(LEDGER/"status.json")
    require(done["verified"] == receipt and status["stage"] == "checked" and not status["running"]
            and status["done"] == status["total"] == 360 and status["pending"] == 0, "incomplete_run")
    index = ref.manifest(LEDGER, receipt, "CT4D_"+QUEUE_SHA[:16]+".zip")
    require(index["queue.json"] == QUEUE_SHA, "archive_queue")
    return index, receipt["sha256"]


def load_group(i, unit, parents, ctx, expected, index):
    name = f"case{i:04d}.json"
    cp, _ = c.read(LEDGER/name, index["results/"+name])
    require(type(cp["passed"]) is bool, "grid_status")
    if cp["passed"]:
        phases.gate(cp, ctx["domain"], unit["ids"])
    else:
        require(cp["domain"] == ctx["domain"] and set(cp["answers"]) == set(unit["ids"]),
                "rejected_scope")
    block, series = {}, {}
    for k in unit["ids"]:
        p = parents[k]
        require(p["source"] == "retry", "foreign_source")
        vi = field.parent_files(p)
        issues = []
        record, result = reader.load_group(ROOT/k/"real", p, vi, "real", ctx, expected, issues.append)
        require(not issues and record["status"] == "accepted"
                and record["accepted_sha"] == cp["answers"][k] and all(
                    record[t+"_sha"] == index[f"{k}/real/{t}.json"]
                    for t in ("request", "response", "accepted")), "phase_receipt")
        rows = result["states"]
        require(list(rows) == list(expected) and all(set(x) == set(p["leads"]) for x in rows.values()),
                "phase_coverage")
        series[k] = rows
        block[repeat(p)] = {(key, lead): r for key, leads in rows.items() for lead, r in leads.items()}
    if not cp["passed"]:
        verify_rejection(block, cp["checks"])
        return None
    phases.verify_grid(block, cp["checks"])
    return series


def verify_rejection(block, checks):
    recorded = c.unique(((r["policy"], tuple(r["a"]), tuple(r["b"])), r) for r in checks)
    require(len(recorded) == 8 and set(block) == phases.REPEATS, "rejected_grid")
    peak = 0.
    for policy in ("nearest", "soft"):
        for a, b in phases.EDGES:
            x, y = block[*a, policy], block[*b, policy]
            row = recorded[policy, a, b]
            value = ratio(x, y)
            spread = max(abs(x[k]["dz_mohm"]-y[k]["dz_mohm"]) for k in x)
            c.close(value, row["ratio"], "rejected_ratio", 1e-10)
            c.close(spread, row["spread_mohm"], "rejected_spread", 1e-8)
            peak = max(peak, value)
    require(peak > 1, "invalid_grid_rejection")


def load():
    """Только завершённый запуск. Ключ обоих словарей — batch_id."""
    index, digest = completed()
    packets, audit, units, parents, ctx, states = prepare()
    require(index["plan.json"] == ctx["plan_sha"] and index["parents.json"] == ctx["parents_sha"],
            "archive_plan")
    series, rejected = {}, []
    for i, unit in units.items():
        group = load_group(i, unit, parents, ctx, states[unit["anchor"]]["real"], index)
        if group is None:
            rejected.append(i)
        else:
            series.update(group)
    accepted = {k: packets[k] for k in series}
    require(len(accepted) == 8*(len(units)-len(rejected)), "accepted_scope")
    audit.update(archive_sha=digest, grid_not_accepted=rejected, accepted_groups=len(units)-len(rejected),
                 accepted_packets=len(accepted), loaded_states=sum(map(len, series.values())))
    return accepted, series, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "load"))
    args = parser.parse_args()
    try:
        audit = check()[1] if args.command == "check" else load()[2]
    except (*reader.ISSUES, BadZipFile) as exc:
        parser.exit(2, reader.failed(exc)+"\n")
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
