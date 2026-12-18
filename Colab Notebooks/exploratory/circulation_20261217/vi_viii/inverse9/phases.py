"""Внешняя проверка на фактических контурах. Только чтение field7, check7r и weekend."""
from collections import Counter, defaultdict
from itertools import product
from math import isclose, isfinite
from pathlib import Path
import re
import sys

if __package__:
    from . import source as src, evaluate as ev
    from .intervals import require
else:
    import source as src
    import evaluate as ev
    from intervals import require

# Готовые проверки матриц, исходной геометрии и хронологии. Решатель не импортируется.
if str(src.BASE) not in sys.path:
    sys.path.insert(0, str(src.BASE))
from check7r import catalog, contrast, field, geometry, prepare as check7

REPEATS = set(product((1, 2), (1024, 4096), ("nearest", "soft")))
EDGES = (((1, 1024), (2, 1024)), ((1, 4096), (2, 4096)),
         ((1, 1024), (1, 4096)), ((2, 1024), (2, 4096)))


def applicability(pairs):
    """Все хронологические пары, без повторного взвешивания числом каналов."""
    tally = defaultdict(Counter)
    for p in pairs.values():
        for group in ("all", p["subject"], p["anchor"]):
            for interval in ("all", "adjacent" if p["steps"] == 1 else "distant"):
                c = tally[group+"/"+interval]
                c["total"] += 1
                c["outside"] += int(abs(p["dH_ml"]) > 6.)
                c["below"] += int(p["dH_ml"] < -6.)
                c["above"] += int(p["dH_ml"] > 6.)
    return {k: dict(v, fraction=v["outside"]/v["total"]) for k, v in tally.items()}


def gate(checkpoint, domain, ids):
    """Пропуск только после всех восьми сравнений в одной области."""
    require(checkpoint["domain"] == domain and checkpoint["passed"] is True, "grid_not_accepted")
    require(len(ids) == len(set(ids)) == 8 and set(ids) == set(checkpoint["answers"]), "grid_scope")
    expected = {(policy, a, b) for policy in ("nearest", "soft") for a, b in EDGES}
    for r in checkpoint["checks"]:
        edge = r["policy"], tuple(r["a"]), tuple(r["b"])
        require(edge in expected and 0 <= r["ratio"] <= 1
                and isfinite(r["spread_mohm"]) and r["spread_mohm"] >= 0, "grid_check")
        expected.remove(edge)
    require(not expected, "missing_grid_check")


def verify_grid(block, checks):
    """Сверяем критерий weekend по исходным Z, независимо от флага passed."""
    require(set(block) == REPEATS, "missing_repeat")
    for item in checks:
        u, v = (block[(*item[t], item["policy"])] for t in ("a", "b"))
        require(u.keys() == v.keys() and u, "incomplete_phases")
        ratio = spread = 0.
        for key in u:
            a, b = u[key], v[key]
            require(all(isfinite(r[f]) for r in (a, b) for f in ("z_ohm", "dz_mohm")), "nonfinite")
            ratio = max(ratio, abs(a["z_ohm"]-b["z_ohm"])/(.02+.005*abs(b["z_ohm"])))
            spread = max(spread, abs(a["dz_mohm"]-b["dz_mohm"]))
        require(ratio <= 1 and isclose(ratio, item["ratio"], abs_tol=1.e-10)
                and isclose(spread, item["spread_mohm"], abs_tol=1.e-8), "grid_mismatch")


def binding(packet, parent, unit):
    m = packet.meta
    require(m["request_sha"] == parent["request_sha"] and parent["source"] == "original"
            and parent["record_id"] == (m["record_id"] or None)
            and tuple(parent["leads"]) == packet.leads
            and all(str(parent[k]) == m[k] for k in
                    ("batch_id", "anchor", "set_id", "subject", "level", "points", "policy", "role"))
            and m["anchor"] == unit["anchor"] and m["set_id"] == unit["set_id"]
            and m["subject"] in ("U1", "U2"), "session_or_parent")


def check_requests(unit, packets, parents, ctx, expected):
    """До появления поля проверяем каждое задание, включая опору и порядок фаз."""
    seen = set()
    for k in unit["ids"]:
        parent = parents[k]
        binding(packets[k], parent, unit)
        repeat = parent["level"], parent["points"], parent["policy"]
        require(repeat not in seen, "duplicate_repeat")
        seen.add(repeat)
        folder = ctx["origin"]/k
        require(Path(parent["folder"]).resolve() == folder.resolve(), "folder")
        orig = src.read(folder/"request.json", parent["request_sha"])
        receipt = src.read(folder/"accepted.json", parent["accepted_sha"])
        qh, rejected = ctx["scope"][k, "real"]
        dest = ctx["root"]/k/"real"
        q = src.read(dest/"request.json", qh)
        field.protocol(q, parent)
        require(q["group"] == "real" and q["domain"] == ctx["domain"]
                and q["parent_id"] == orig["id"] and q["parents_sha"] == ctx["parents_sha"]
                and q["index_sha"] == ctx["index"][1], "phase_request")
        require(rejected == field.json_sha([]), "phase_files")
        field.request_states(q, parent, (orig, receipt["response"], None), "real", ctx, expected, set())
        offset = int(ctx["domain"] == "expanded")
        require([s["key"] for s in q["steps"][offset:]] == list(expected), "phase_sequence")
    require(seen == REPEATS, "missing_repeat")


def load_unit(unit, checkpoint, packets, parents, ctx, expected):
    gate(checkpoint, ctx["domain"], unit["ids"])
    block = {}
    out = {}
    for key in unit["ids"]:
        p, packet = parents[key], packets[key]
        binding(packet, p, unit)
        require(Path(p["folder"]).resolve() == (ctx["origin"]/key).resolve(), "folder")
        vi = field.parent_files(p)
        d = ctx["root"]/key/"real"
        issues = []
        record, result = check7.load_group(d, p, vi, "real", ctx, expected, issues.append)
        require(not issues and record["status"] == "accepted"
                and record["accepted_sha"] == checkpoint["answers"][key], "changed_receipt")
        series = result["states"]
        require(set(series) == set(expected) and all(set(t) == set(packet.leads) for t in series.values()),
                "incomplete_phase")
        flat = {}
        for phase, leads in series.items():
            for lead, row in leads.items():
                require(row["variant"] == "native" and row["pair"] is None
                        and row["key"] == phase and row["lead"] == lead
                        and row["rr"] == int(p["anchor"][-1]), "mixed_phase")
                flat[phase, lead] = row
        block[p["level"], p["points"], p["policy"]] = flat
        out[key] = series
    verify_grid(block, checkpoint["checks"])
    return out


def evaluate_packet(report, packet, series, pairs):
    """Отклик каждого перехода формируется только из двух состояний одного пакета."""
    models = {mode: ev.fields(packet, mode) for mode in ("fixed", "free")}
    for p in pairs:
        require(p["anchor"] == packet.meta["anchor"] and p["subject"] == packet.meta["subject"]
                and p["rr"] == int(p["anchor"][-1]) and p["start"] < p["stop"]
                and (p["a"], p["b"]) == tuple(p["anchor"]+"_"+str(p[k]) for k in ("start", "stop")),
                "different_rr")
        first, last = series[p["a"]], series[p["b"]]
        for phase, rows in ((p["a"], first), (p["b"], last)):
            require(set(rows) == set(packet.leads) and all(
                r["key"] == phase and r["lead"] == lead and r["batch_id"] == packet.key
                and r["anchor"] == p["anchor"] and r["rr"] == p["rr"]
                and r["group"] == "real" and r["variant"] == "native"
                for lead, r in rows.items()), "mixed_observation")
        y = {lead: contrast.delta(first[lead], last[lead]) for lead in packet.leads}
        # Прогноз для обоих допущений готов до обращения к эталону.
        predictions = {mode: ev.forecast(*model, y) for mode, model in models.items()}
        truth = p["dH_ml"]
        for mode, result in predictions.items():
            report.trial(packet, "phase_"+mode, packet.key,
                         "adjacent" if p["steps"] == 1 else "distant", p["dt_ms"],
                         y, result, truth, None, pair=p["pair"])


def named_index(stage, domain, states):
    """Именованная опись и её собственная приёмка. Подстановки другой версии нет."""
    require(stage in ("real", "final") and domain in ("strict", "expanded"), "stage")
    base = src.BASE
    parent_file = base/"weekend"/"private"/(geometry.NAMES[stage]+".json")
    families, ph = catalog.families(parent_file, states)
    parents = {p["batch_id"]: p for group in families.values() for p in group.values()}
    home = base/"real7"/"private"/stage
    path = home/("expanded.json" if domain == "expanded" else "index.json")
    note, stamp = catalog.read(home/"receipt.json")
    require(stage != "real" or stamp == geometry.BASE_RECEIPT, "base_receipt")
    require(re.fullmatch("[0-9a-f]{64}", note["program"]), "real7_program")
    archived = home.parent/"versions"/(note["program"]+".py")
    require(note["parents_sha"] == ph and note["count"] == len(parents)
            and note["status"] == src.STATUS and note["release"] == src.PHASES
            and (note["program"] == src.sha(base/"real7"/"prepare.py")
                 or (archived.is_file() and src.sha(archived) == note["program"])), "real7_receipt")
    index = field.geometries(path)
    require(index[1] == note["files"][path.stem], "real7_index_sha")
    companion = "index" if domain == "expanded" else "expanded"
    src.checked(home/(companion+".json"), note["files"][companion])
    require(note["methods"] == geometry.METHODS and note["serial"] == geometry.SERIAL,
            "geometry_version")
    groups = {"real"} if stage == "real" else {"real", "approx"}
    require({k[-1] for k in index[0]} == groups and
            all((*key[:-1], group) in index[0] for key in index[0] for group in groups),
            "real7_groups")
    return dict(stage=stage, path=path, parent_file=parent_file, parents=parents,
                parents_sha=ph, receipt_sha=stamp, families=families, index=index)


def original_home():
    root = src.BASE/"electric"/"private"
    scope = src.read(root/"series7"/src.VII[:16]/"plan.json", src.VII)["scope"]
    return root/"verified6"/scope


def preflight(report, packets, args, pairs, states):
    data = named_index(args.stage, args.domain, states)
    index, index_sha = data["index"]
    checked = {}
    def validate_file(item):
        path = Path(item["path"]).resolve(strict=True)
        require(path.is_relative_to(src.BASE), "nonlocal_input")
        if path not in checked:
            checked[path] = src.sha(path)
        require(checked[path] == item["sha"], "geometry_sha")
    usable = {}
    counts = Counter()
    for key, geo in index.items():
        if geo["group"] != "real":
            continue
        anchor = geo["anchor"]
        expected = states[anchor]["real"]
        steps = geometry.check_block(geo, expected, args.domain)
        validate_file(geo["region"])
        validate_file(geo["base_region"])
        rejected = {s["key"] for s in geo["rejected"]}
        require(next(iter(expected)) in steps
                and next(iter(steps.values()))["sha"] == geo["new_zero_sha"], "phase_scope")
        require(list(steps) == [name for name in expected if name not in rejected], "phase_order")
        for s in steps.values():
            validate_file(s)
        usable[key] = not rejected
        counts["grids"] += 1
        counts["grid_states"] += len(steps)
        counts["rejected_states"] += len(rejected)
    origin = original_home()
    units = defaultdict(dict)
    for k, parent in data["parents"].items():
        unit = parent["set_id"], parent["anchor"]
        point = parent["level"], parent["points"], parent["policy"]
        require(point not in units[unit], "duplicate_repeat")
        if k not in packets:
            require(parent["source"] == "retry", "missing_original_vii")
            units[unit][point] = (k, "no_vii_model")
            continue
        binding(packets[k], parent, parent)
        require(Path(parent["folder"]).resolve() == (origin/k).resolve(), "folder")
        q = src.read(origin/k/"request.json", parent["request_sha"])
        src.checked(origin/k/"accepted.json", parent["accepted_sha"])
        field.protocol(q, parent)
        require(q["study"] == "VI", "parent_study")
        cell = field.geometry_key(parent, q["files"], "real")
        units[unit][point] = (k, "ready" if usable[cell] else "incomplete_geometry")
    for (name, anchor), members in units.items():
        require(set(members) == REPEATS, "incomplete_unit")
        ready = all(s == "ready" for _, s in members.values())
        counts["units"] += 1
        counts["ready_units"] += int(ready)
        transitions = [p for p in pairs.values() if p["anchor"] == anchor]
        for k, status in members.values():
            counts[status] += 1
            report.put("readiness.csv.gz", dict(batch_id=k, anchor=anchor, set_id=name,
                                                 status=status, unit_ready=ready))
            if not ready:
                continue
            packet = packets[k]
            counts["states"] += len(states[anchor]["real"])
            counts["phase_leads"] += len(states[anchor]["real"])*len(packet.leads)
            for p in transitions:
                counts["transitions"] += 1
                for opened in ev.subsets(packet.leads):
                    report.put("schedule.csv.gz", dict(batch_id=k, pair=p["pair"], start=p["a"],
                               stop=p["b"], opened="+".join(opened),
                               hidden="+".join(x for x in packet.leads if x not in opened)))
                    counts["subsets"] += 1
    src.checked(data["path"], index_sha)
    src.checked(data["path"].with_name("receipt.json"), data["receipt_sha"])
    src.checked(data["parent_file"], data["parents_sha"])
    print("Подготовка без поля", dict(counts))
    return dict(stage=args.stage, domain=args.domain, receipt=data["receipt_sha"],
                parents=data["parents_sha"], index=index_sha, files=len(checked), counts=counts)


def import_run(report, packets, args, pairs, states):
    """Читаем только зафиксированные выдачи. Пустая очередь не даёт нулевого отклика."""
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", args.run), "имя выдачи")
    base = src.BASE
    weekend = base/"weekend"/"private"
    ledger = weekend/args.run
    root = base/"field7"/"private"/args.run
    job, stamp = catalog.read(ledger/"queue.json", args.queue_sha)
    domain = job["domain"]
    require(job["run"] == args.run and job["mode"] in ("parents", "final")
            and domain in ("strict", "expanded"), "queue")
    stage = "final" if job["mode"] == "final" else "real"
    data = named_index(stage, domain, states)
    ph, parents = data["parents_sha"], data["parents"]
    ctx = check7.plan_scope(root, domain, ph, data["families"])
    require(ctx["preview"] is False and ctx["plan_sha"] == job["plan"] and ctx["geometry"] == stage
            and job["parents"] == ph and job["index"] == ctx["index"][1] == data["index"][1]
            and ctx["receipt_sha"] == data["receipt_sha"], "plan")
    ctx.update(root=root, origin=original_home())
    counts = Counter()
    seen = set()
    for i, unit in enumerate(job["units"]):
        if unit["group"] != "real":
            continue
        tag = unit["set_id"], unit["anchor"]
        require(tag not in seen and tag[1] in states, "duplicate_unit")
        seen.add(tag)
        path = ledger/f"case{i:04d}.json"
        stamp_case = None
        status = "pending"
        try:
            if any(k not in packets for k in unit["ids"]):
                status = "no_vii_model"
            else:
                check_requests(unit, packets, parents, ctx, states[tag[1]]["real"])
                counts["checked_requests"] += len(unit["ids"])
                counts["checked_states"] += len(unit["ids"])*len(states[tag[1]]["real"])
            if status == "pending" and path.is_file():
                cp, stamp_case = catalog.read(path)
                if cp.get("passed") is False:
                    status = "grid_not_accepted"
                else:
                    series = load_unit(unit, cp, packets, parents, ctx, states[tag[1]]["real"])
                    status = "accepted"
        except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, StopIteration) as exc:
            status = "invalid_" + (str(exc) if re.fullmatch(r"[A-Za-z0-9_.]+", str(exc))
                                   else type(exc).__name__)
        counts[status] += 1
        report.put("units.csv.gz", dict(unit=i, set_id=tag[0], anchor=tag[1], status=status, sha=stamp_case))
        if status == "accepted":
            selected = [p for p in pairs.values() if p["anchor"] == tag[1]]
            for key, series_one in series.items():
                evaluate_packet(report, packets[key], series_one, selected)
    require(seen == {(p["set_id"], p["anchor"]) for p in parents.values()}
            and not job["blocked"], "состав очереди")
    src.checked(ledger/"queue.json", stamp)
    src.checked(root/"plan.json", job["plan"])
    return dict(queue=stamp, plan=job["plan"], parents=ph, run=args.run, domain=domain,
                geometry_receipt=data["receipt_sha"], stage=stage,
                index=ctx["index"][1], driver=ctx["driver"], units=counts, blocked=job["blocked"])


def run(report, packets, args):
    require(catalog.CHECKS == src.PHASES, "версия переходов")
    pairs, states = catalog.catalog()
    stats = applicability(pairs)
    for p in pairs.values():
        report.put("pairs.csv.gz", dict(**{k: v for k, v in p.items() if k != "flags"},
                                         outside=abs(p["dH_ml"]) > 6))
    for k in ("all/all", "all/adjacent", "all/distant"):
        c = stats[k]
        print(k, "вне ±6 мл", c["outside"], "/", c["total"])
    result = dict(phase_checks=src.PHASES, applicability=stats,
                  readers={Path(m.__file__).name: src.sha(Path(m.__file__))
                           for m in (catalog, field, contrast, geometry, check7)})
    if args.command == "preflight":
        result["preflight"] = preflight(report, packets, args, pairs, states)
    if args.command == "phases":
        result["external"] = import_run(report, packets, args, pairs, states)
        print("Группы внешней проверки", dict(result["external"]["units"]))
    return result
