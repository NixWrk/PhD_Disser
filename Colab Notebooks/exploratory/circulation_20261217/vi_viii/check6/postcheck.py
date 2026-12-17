"""СКТ3.2. Чтение завершённых ответов VI без MATLAB, подготовки запросов и записи в очередь."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import re
import sys
import time

from evidence import (HERE, HISTORY, PILOTS, RUNS, STATUS, STEPS, V_CASES, V_SHA, V_TABLE, VI,
                      Evidence, csv_out, digest, historical, read, require, rows, sha)


def finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def sign(x):
    return int(x > 0) - int(x < 0)


def checks(row, n):
    t, qc = row["T"], row["qc"]
    require(len(t) == n and all(len(r) == n and all(map(finite, r)) for r in t)
            and all(t[i][i] > 0 for i in range(n)), "матрица T")
    reciprocity = max(abs(t[i][j] - t[j][i]) for i in range(n) for j in range(i))
    res = qc["system_relative_residual"]
    rec = qc["reciprocity_ohm"]
    require(finite(res) and finite(rec) and 0 <= res < 1e-7 and 0 <= rec < 1e-7
            and reciprocity < 1e-7 and abs(rec - reciprocity) < 1e-11
            and qc["right_hand_sides"] == n and type(qc["factorizations"]) is int
            and qc["factorizations"] == 1, "невязка, взаимность или число решений")
    # Неравенство Коши для передаточных сопротивлений пассивного проводника.
    require(all(t[i][j] ** 2 <= t[i][i] * t[j][j] * (1 + 1e-12)
                for i in range(n) for j in range(n)), "пассивность")
    return res, reciprocity


def decode(request, answer, steps):
    """Индексы T нумеруются с нуля. Строка V, столбец I того же отведения."""
    require(digest({k: v for k, v in request.items() if k != "id"}) == request["id"] == answer["id"]
            and answer["input_sha"] == digest(request), "связь запроса и ответа")
    leads = request["leads"]
    require(request["steps"] == list(STEPS) and len(set(leads)) == len(leads) > 0, "каналы и шаги")
    result = []
    for h, row, geom in zip(STEPS, answer["rows"], steps, strict=True):
        require(row["step_ml"] == geom["step_ml"] == h and not geom["reasons"]
                and finite(geom["realized_ml"]) and finite(geom["target_ml"]), "порядок шагов")
        dv = geom["realized_ml"] - steps[0]["realized_ml"]
        require(abs(geom["target_ml"] - steps[0]["target_ml"] - h) < 1e-8
                and sign(dv) == sign(h), "знак объёма")
        res, rec = checks(row, 2 * len(leads))
        for i, lead in enumerate(leads):
            z = row["T"][2*i+1][2*i]
            z0 = answer["rows"][0]["T"][2*i+1][2*i]
            dz = 1000 * (z - z0)
            require(finite(dz), "единицы")
            result.append(dict(lead=lead, step_ml=h, actual_ml=dv, z_ohm=z, dz_mohm=dz,
                               residual=res, reciprocity_ohm=rec))
    volumes = [x["realized_ml"] for x in sorted(steps, key=lambda x: x["step_ml"])]
    require(all(a < b for a, b in zip(volumes, volumes[1:])), "порядок объёмов")
    return result


def compare_pair(minus, plus):
    """Различимость двух состояний. Допуск ±1 мОм на ΔZ каждого состояния."""
    a, b = minus["dz_mohm"], plus["dz_mohm"]
    x, y = minus["actual_ml"], plus["actual_ml"]
    require(x < 0 < y and all(map(finite, [x, y, a, b])), "некорректная пара")
    gap = abs(b - a)
    return dict(minus_ml=x, plus_ml=y, minus_mohm=a, plus_mohm=b, gap_mohm=gap,
                exact_fit=int(gap <= 1), overlap=int(gap <= 2),
                slope_mohm_ml=(b-a)/(y-x), left_mohm_ml=a/x, right_mohm_ml=b/y,
                turn=int(sign(a) == sign(b) != 0), zero_offset_mohm=a-x*(b-a)/(y-x))


def contrasts(data, radii):
    states = {(v["lead"], v["step_ml"]): v for v in data}
    leads = list(dict.fromkeys(v["lead"] for v in data))
    required = {(k, h*s) for k in leads for h in radii for s in (-1, 1)}
    require(len(states) == len(data) and required and required <= states.keys(), "неполные пары")
    out = []
    for h in radii:
        parts = {k: compare_pair(states[k, -h], states[k, h]) for k in leads}
        require(len({(v["minus_ml"], v["plus_ml"]) for v in parts.values()}) == 1, "объём каналов")
        gap = max(p["gap_mohm"] for p in parts.values())
        for lead, values in parts.items():
            omitted = max((p["gap_mohm"] for k, p in parts.items() if k != lead), default=None)
            out.append(dict(h_ml=h, lead=lead, **values, set_gap_mohm=gap, set_overlap=int(gap <= 2),
                            without_lead_gap_mohm=omitted,
                            without_lead_overlap=None if omitted is None else int(omitted <= 2)))
    return out


def reference():
    raw = V_TABLE.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == V_SHA, "версия исходной таблицы V")
    groups = defaultdict(list)
    for r in rows(V_TABLE):
        key = (r["setup"].replace("U1_", "U1_M_"), "U1_R" + r["rr"], r["policy"])
        require(V_CASES.get(key) == r["setup"] and r["lead"] in r["setup"].split("_")[1:]
                and abs(int(r["step"])) in (6, 12), "сценарий V")
        groups[key].append(dict(lead=r["lead"], step_ml=int(r["step"]),
                                actual_ml=float(r["actual_step"]), dz_mohm=float(r["direct"])))
    require(groups.keys() == V_CASES.keys() and sum(map(len, groups.values())) == 20, "охват V")
    return {key: contrasts(group, [6, 12]) for key, group in groups.items()}


def demo():
    table = []
    existing = rows(VI / "channels_V.csv")
    pairs = rows(VI / "pairs_V.csv")
    for key, data in reference().items():
        for v in data:
            def match(o):
                return (o["setup"], o["rr"], o["policy"], int(o["step_ml"])) == (
                    V_CASES[key], key[1][-1], key[2], v["h_ml"])
            channel, = [r for r in existing if match(r) and r["lead"] == v["lead"]]
            pair, = [r for r in pairs if match(r)]
            require(float(pair["max_gap_mohm"]) == v["set_gap_mohm"]
                    and int(pair["boxes_intersect"]) == v["set_overlap"]
                    and float(channel["actual_per_ml"]) == v["slope_mohm_ml"]
                    and abs(float(channel["zero_offset_mohm"]) - v["zero_offset_mohm"]) < 1e-12
                    and int(channel["local_turn"]) == v["turn"], "сводка V")
            table.append(dict(source="V", setup=V_CASES[key], anchor=key[1], policy=key[2], **v))
    csv_out(HERE / "demo_V.csv", table)
    return len(table)


def difference(left, right, factor, key1, key2):
    ix = {(v["lead"], v["h_ml"]): v for v in right}
    out = []
    for a in left:
        lead, h = a["lead"], a["h_ml"]
        b = ix[lead, h]
        d1 = b["minus_mohm"] - a["minus_mohm"]
        d2 = b["plus_mohm"] - a["plus_mohm"]
        out.append(dict(factor=factor, first=key1, second=key2, lead=lead, h_ml=h,
                        diff_minus_ml=b["minus_ml"] - a["minus_ml"], diff_plus_ml=b["plus_ml"] - a["plus_ml"],
                        diff_minus_mohm=d1, diff_plus_mohm=d2, max_abs_mohm=max(abs(d1), abs(d2)),
                        diff_slope_mohm_ml=b["slope_mohm_ml"] - a["slope_mohm_ml"],
                        sign_minus_changed=int(sign(a["minus_mohm"]) != sign(b["minus_mohm"])),
                        sign_plus_changed=int(sign(a["plus_mohm"]) != sign(b["plus_mohm"])),
                        sign_slope_changed=int(sign(a["slope_mohm_ml"]) != sign(b["slope_mohm_ml"])),
                        first_gap_mohm=a["gap_mohm"], second_gap_mohm=b["gap_mohm"],
                        first_set_gap_mohm=a["set_gap_mohm"], second_set_gap_mohm=b["set_gap_mohm"],
                        turn_changed=int(a["turn"] != b["turn"]),
                        exact_fit_changed=int(a["exact_fit"] != b["exact_fit"]),
                        overlap_changed=int(a["overlap"] != b["overlap"]),
                        set_exact_fit_changed=int((a["set_gap_mohm"] <= 1) != (b["set_gap_mohm"] <= 1)),
                        set_overlap_changed=int(a["set_overlap"] != b["set_overlap"])))
    return out


def comparisons(packets, batches):
    """Один изменяемый фактор. Для V исходный расчёт был только на L2, Q4096."""
    ref = reference()
    result = []
    slots = {}
    for key, data in packets.items():
        b = batches[key]
        case = (b["set_id"], b["anchor"], b["policy"])
        option = b["role"] if b["role"] in ("passive", "overlap") else "regular"
        loc = (*case, b["level"], b["points"], option)
        require(loc not in slots, "повтор варианта")
        slots[loc] = key
        if case in ref:
            factor = "V_L2_Q4096" if loc[3:5] == (2, 4096) else "V_diagnostic"
            result.extend(difference(ref[case], data, factor, V_CASES[case], key))
    for loc, key in slots.items():
        for axis, first, second, factor in (
            (3, 1, 2, "mesh"), (4, 1024, 4096, "quadrature"), (2, "soft", "nearest", "replacement"),
            (5, "regular", "overlap", "U2_L2_group"), (5, "regular", "passive", "U3_passive")):
            if loc[axis] != first:
                continue
            other = slots.get(loc[:axis] + (second,) + loc[axis+1:])
            if other:
                result.extend(difference(packets[key], packets[other], factor, key, other))
    return result


def absolute_v(key, ev, data):
    """Дополнительная диагностика Z старой и расширенной L2. В критерий по ΔZ не входит."""
    spec = ev.batches[key]
    case = V_CASES[spec["set_id"], spec["anchor"], spec["policy"]]
    request, _ = ev.expected(key)
    _, r, answer = historical(case, int(spec["anchor"][-1]), spec["policy"], request)
    current = {(row["lead"], row["step_ml"]): row for row in data}
    out = []
    for j, h in enumerate([0, -12, -6, 6, 12], 1):
        state = answer
        if h:
            name = "V_" + str(j)
            test, = [x for x in r["tests"] if x["name"] == name]
            require(test["geometry"] == j and not any(test["step"]), "возмущение V")
            state, = [x for x in answer["rows"] if x["name"] == name]
        checks(state, 2 * len(r["leads"]))
        for i, lead in enumerate(r["leads"]):
            old = state["T"][2*i+1][2*i]
            new = current[lead, h]["z_ohm"]
            bound = .02 + .005 * abs(new)
            out.append(dict(setup=case, lead=lead, step_ml=h, v_ohm=old, vi_ohm=new, diff_ohm=new-old,
                            limit_ohm=bound, ratio=abs(new-old)/bound, exceeds=int(abs(new-old) > bound)))
    return out


def convergence(states, differences):
    """По каждому знаку и нулю. Опора для групп У2 — центральная L2."""
    data = {(x["batch"], x["lead"], x["step_ml"]): x for x in states}
    pairs = sorted({(x["factor"], x["first"], x["second"], x["lead"]) for x in differences
                    if not x["factor"].startswith("V_")})
    result = []
    for factor, first, second, lead in pairs:
        if factor in ("U2_L2_group", "U3_passive"):
            first, second = second, first
        numerical = factor in ("mesh", "quadrature", "U2_L2_group")
        for h in STEPS:
            a, b = [data[k, lead, h] for k in (first, second)]
            change = b["z_ohm"] - a["z_ohm"]
            dz = b["dz_mohm"] - a["dz_mohm"]
            limit = .02 + .005 * abs(b["z_ohm"])
            legacy = .02 + .001 * abs(b["z_ohm"])
            result.append(dict(factor=factor, first=first, second=second, lead=lead, step_ml=h,
                               diff_z_ohm=change, diff_dz_mohm=dz,
                               sign_issue=int(a["dz_mohm"] * b["dz_mohm"] <= 0) if h else None,
                               bound_ohm=limit if numerical else None,
                               ratio=abs(change) / limit if numerical else None,
                               passed=int(abs(change) <= limit) if numerical else None,
                               quad_legacy_ratio=abs(change) / legacy if factor == "quadrature" else None))
    return result


def scope_check(root, evidence):
    grant = read(root / "scope.json", root.name)
    require(grant["inputs"]["private/checked.json"] == sha(VI / "private/checked.json")
            and digest(grant) == root.name, "версия запуска")
    for rel in ("size/size6.m", "size/kernel.py", "queue6.py", "pack6.py", "remap6.py", "passive6.py",
                "size/protocol6.py", "materials6.py", "contacts12/status.csv", "contacts3/status.csv",
                "contacts12/private/U1.html", "contacts12/private/U2.html", "contacts3/private/index.html"):
        require(sha(VI / rel) == grant["inputs"][rel], "версия входа запуска")
    for key, p in grant["permits"].items():
        t = evidence.tickets[key]
        k = t["batch"]["set_id"]
        s = evidence.sets[k]
        sheet = {"U1": "contacts12/private/U1.html", "U2": "contacts12/private/U2.html",
                 "U3": "contacts3/private/index.html"}[s["person"]]
        require(p["scope"] == "VI" and p["batch_id"] == key and p["ticket_sha"] == digest(t)
                and p["leads"] == s["leads"].split("+") and p["record"] == (s["record_id"] or None)
                and p["group"] == t["group"] and p["sheet"] == sheet
                and p["models"] == evidence.ready[k]["evidence"].split("+")
                and all(p[a] is True for a in ("shown", "approved", "release")), "состав допуска")
    return grant["permits"]


def complete(folder):
    return (folder / "accepted.json").is_file() and not (folder / "response.json.pending").exists()


def repeat_manifest(folder, ctrl):
    """recover6 хранит исходный запрос и ведомость повтора в коротком рабочем каталоге."""
    local = folder / "bundle.json"
    if local.is_file():
        return local
    expected = [sha(folder / name) for name in ("request.json", "response.json", "elapsed.json")]
    matches = []
    for path in ctrl.glob("*/bundle.json"):
        work = path.parent
        if (work / "elapsed.json").is_file() and all(
                (work / name).is_file() and sha(work / name) == stamp
                for name, stamp in zip(("request.json", "response.json", "elapsed.json"), expected)):
            matches.append(path)
    require(len(matches) == 1, "неоднозначная связь с повтором в коротком каталоге")
    return matches[0]


def inspect(folder, expected, steps, group_files=()):
    files = ("request.json", "response.json", "steps.json", "accepted.json")
    before = {name: sha(folder / name) for name in files}
    r, a, s, receipt = [read(folder / f, before[f]) for f in files]
    require(digest(expected) == before["request.json"] == receipt["input"]
            and r == expected and digest(steps) == before["steps.json"] == receipt["steps"]
            and steps == s and receipt["response"] == before["response.json"], "версии ответа и входа")
    require(before["accepted.json"] == digest(receipt), "формат приёмки")
    if "shared" in a or "group_sha" in a:
        require(a.get("shared") is True and all(
            item["qc"]["shared"] is True and 0 <= item["qc"]["identity"] < 1e-7
            for item in a["rows"]), "совместное решение")
        manifest, = group_files
        bundle = read(manifest)
        job = folder / "request.json"
        if manifest.parent.parent == RUNS.parent / "ctrl":
            job = manifest.parent / "request.json"
            require(sha(job) == before["request.json"] and
                    sha(job.parent / "response.json") == before["response.json"], "копия рабочего ответа")
        require(bundle["code"] == a["group_sha"] and bundle["core"] == r["kernel"]
                and bundle["driver"] == r["driver"] and bundle["version"] == "VI.group.1"
                and dict(file=str(job), sha=before["request.json"]) in bundle["jobs"],
                "связь с группой")
    data = decode(r, a, s)
    fields = ("lead", "step_ml", "z_ohm", "dz_mohm")
    require([{k: line[k] for k in fields} for line in data] == receipt["rows"]
            and max(v["residual"] for v in data) == receipt["residual"]
            and max(v["qc"]["reciprocity_ohm"] for v in a["rows"]) == receipt["reciprocity"],
            "расхождение с приёмкой")
    require(complete(folder) and all(sha(folder / f) == before[f] for f in files), "файлы изменились")
    return data, before


def crosscheck(root, key, ev, primary, proof):
    """Повторы с общей факторизацией отдельны от прямых ответов size6."""
    completed = []
    for comparison in sorted((root / "check").glob("*/" + key + "/comparison.json")):
        folder = comparison.parent
        if not complete(folder):
            continue
        _, hashes = inspect(folder, *ev.expected(key), [repeat_manifest(folder, RUNS.parent / "ctrl")])
        receipt = read(comparison)
        main = read(primary / "response.json", proof["response.json"])
        fast = read(folder / "response.json", hashes["response.json"])
        require(receipt["direct"] == proof["response.json"] and receipt["fast"] == hashes["response.json"]
                and receipt["batch"] == key and fast["group_sha"] == sha(folder.parent / "batch6.m"),
                "связь повторного контроля")
        for a, b in zip(main["rows"], fast["rows"], strict=True):
            delta = max(abs(x-y) for ra, rb in zip(a["T"], b["T"], strict=True)
                        for x, y in zip(ra, rb, strict=True))
            require(delta < 1e-7, "повторное решение")
            completed.append(dict(batch=key, group_sha=fast["group_sha"], step_ml=a["step_ml"],
                                  max_t_ohm=delta, residual=b["qc"]["system_relative_residual"],
                                  reciprocity_ohm=b["qc"]["reciprocity_ohm"]))
        require(max(z["max_t_ohm"] for z in completed[-len(STEPS):]) == receipt["max_t"],
                "итог повторной проверки")
    return completed


def summarize(diff):
    result = []
    for factor in sorted({s["factor"] for s in diff}):
        for h in (3, 6, 12, 24):
            block = [s for s in diff if s["factor"] == factor and s["h_ml"] == h]
            if not block:
                continue
            sets = {(s["first"], s["second"]) for s in block if s["set_overlap_changed"]}
            result.append(dict(factor=factor, h_ml=h, comparisons=len(block),
                               max_abs_mohm=max(s["max_abs_mohm"] for s in block),
                               max_abs_slope_mohm_ml=max(abs(s["diff_slope_mohm_ml"]) for s in block),
                               signs_changed=sum(s["sign_minus_changed"]+s["sign_plus_changed"] for s in block),
                               slopes_changed_sign=sum(s["sign_slope_changed"] for s in block),
                               turns_changed=sum(s["turn_changed"] for s in block),
                               channel_overlap_changed=sum(s["overlap_changed"] for s in block),
                               set_overlap_changed=len(sets)))
    return result


def run(root, all_batches=False):
    ev = Evidence()
    permits = scope_check(root, ev)
    keys = sorted(permits) if all_batches else PILOTS
    packets, proofs, issues, missing = {}, {}, {}, []
    states, channels, repeated, absolute = [], [], [], []
    repeat_errors = {}
    # Каждый запуск анализируется изолированно. Не выбираем последний повтор одного задания.
    folders = defaultdict(list)
    bundles = defaultdict(list)
    wanted = set(keys)
    for subdir in root.iterdir():
        if not subdir.is_dir() or subdir.name in ("check", "pilot7"):
            continue
        if subdir.name in ev.tickets:
            if subdir.name in wanted and complete(subdir):
                folders[subdir.name].append(subdir)
            continue
        for f in subdir.rglob("accepted.json"):
            if f.parent.name in wanted and complete(f.parent):
                folders[f.parent.name].append(f.parent)
        if all_batches:
            for bundle in subdir.rglob("bundle.json"):
                spec = read(bundle)
                if spec.get("version") == "VI.group.1":
                    for job in spec["jobs"]:
                        bundles[job["file"]].append(bundle)
    for key in keys:
        if not folders[key]:
            missing.append(key)
            continue
        try:
            require(len(folders[key]) == 1 and key in permits, "повтор ответа или нет допуска")
            folder = folders[key][0]
            manifests = bundles[str(folder / "request.json")]
            if not manifests and (folder / "bundle.json").is_file():
                manifests = [folder / "bundle.json"]
            data, before = inspect(folder, *ev.expected(key), manifests)
            if key in PILOTS:
                require("shared" not in read(folder / "response.json", before["response.json"]),
                        "вместо прямого контроля принят повтор")
                try:
                    repeated.extend(crosscheck(root, key, ev, folder, before))
                except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError) as err:
                    repeat_errors[key] = str(err) if type(err) is ValueError else type(err).__name__
            if key in PILOTS[:2] and (HISTORY / "plan.json").is_file():
                absolute.extend(absolute_v(key, ev, data))
            pairs = contrasts(data, [3, 6, 12, 24])
            packets[key] = pairs
            proofs[key] = before
            states.extend(dict(batch=key, **s) for s in data)
            channels.extend(dict(batch=key, **s) for s in pairs)
        except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError) as err:
            issues[key] = str(err) if type(err) is ValueError else type(err).__name__
    diff = comparisons(packets, ev.batches)
    summary = summarize(diff)
    limits = convergence(states, diff)
    failures = sum(x["passed"] == 0 for x in limits)
    numerical = sum(x["passed"] is not None for x in limits)
    pairs_v = sum(x["factor"] == "V_L2_Q4096" for x in diff)
    disagree = sum(x["factor"] == "V_L2_Q4096" and
                   (x["max_abs_mohm"] > 1 or x["set_overlap_changed"] or x["set_exact_fit_changed"])
                   for x in diff)
    result = dict(status=STATUS, scope=root.name, complete=len(packets), planned=len(keys),
                  pilot_complete=all(k in packets for k in PILOTS), missing=missing, rejected=issues,
                  z_limit_failures=failures, v_disagreements=disagree,
                  z_checks=numerical, v_checks=pairs_v,
                  diagnostic_V_Z_count=len(absolute), diagnostic_V_Z_above=sum(x["exceeds"] for x in absolute),
                  repeat_errors=repeat_errors, repeated_states=len(repeated),
                  max_t_ohm=max((x["max_t_ohm"] for x in repeated), default=None),
                  legacy_quad_failures=sum((x["quad_legacy_ratio"] or 0) > 1 for x in limits),
                  inputs=proofs, programs={f: sha(HERE / f) for f in ("postcheck.py", "evidence.py")},
                  V_source=V_SHA, summary=summary)
    dest = HERE / "private" / root.name / str(time.time_ns())
    dest.mkdir(parents=True)
    for name, table in (("states", states), ("channels", channels), ("differences", diff),
                        ("convergence", limits), ("crosscheck", repeated), ("V_absolute", absolute),
                        ("summary", summary)):
        csv_out(dest / (name + ".csv"), table)
    (dest / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
                                       encoding="utf-8")
    print(root.name[:12], dest.name, "проверено", len(packets), "/", len(keys),
          "отказы", len(issues), "нет принятого ответа", len(missing),
          "превышения по Z внутри VI", failures, "из", numerical, "расхождения по ΔZ с V", disagree, "из", pairs_v,
          "повторов состояний", len(repeated), "отказы повторов", len(repeat_errors))
    print("Отдельная диагностика абсолютного Z между V и VI, выше сеточного допуска",
          result["diagnostic_V_Z_above"], "из", len(absolute))
    for s in summary:
        print(s["factor"], s["h_ml"], "мл, макс. |δΔZ|", f'{s["max_abs_mohm"]:.9g}', "мОм,",
              "смен знака ΔZ", s["signs_changed"], "изменений пересечения набора", s["set_overlap_changed"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="проверить опубликованные примеры V")
    mode.add_argument("--run", help="SHA-256 одного запуска VI")
    parser.add_argument("--all", action="store_true", help="все пакеты ведомости, включая контрольные")
    args = parser.parse_args()
    if args.demo:
        print("V, пар каналов и шагов", demo())
        return 0
    if args.run:
        require(re.fullmatch(r"[a-f0-9]{64}", args.run), "формат SHA-256")
        roots = [RUNS / args.run]
    else:
        roots = sorted(p.parent for p in RUNS.glob("*/scope.json") if re.fullmatch(r"[a-f0-9]{64}", p.parent.name))
    if not roots:
        print("Нет ведомостей VI")
        return 2
    status = 0
    for root in roots:
        try:
            result = run(root, args.all)
            if result["rejected"] or result["repeat_errors"] or result["z_limit_failures"] or result["v_disagreements"]:
                status = 1
            elif result["missing"] and status == 0:
                status = 2
        except (ValueError, KeyError, OSError, TypeError, ArithmeticError) as err:
            print(root.name[:12], "отказ", str(err) if type(err) is ValueError else type(err).__name__)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
