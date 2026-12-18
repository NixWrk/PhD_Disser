"""СКТ3.5. Перечень разрешённых пар и проверка готовых ответов без решения поля."""
import argparse
import csv
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import catalog as c, contrast, field, geometry
else:
    import catalog as c
    import contrast
    import field
    import geometry

ISSUES = (OSError, KeyError, TypeError, IndexError, ValueError, ArithmeticError, StopIteration)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def writer(stack, folder, name, columns):
    f = stack.enter_context((folder/name).open("x", encoding="utf-8", newline=""))
    out = csv.DictWriter(f, fieldnames=columns.split(), lineterminator="\n")
    out.writeheader()
    return out.writerow


def lists(stack, out, pairs):
    pair_csv = writer(stack, out, "pairs.csv",
                      "pair anchor subject rr a b zero start stop t0_ms t1_ms dt_ms steps short_140 dH_ml")
    forms = writer(stack, out, "controls.csv",
                   "pair variant kind base base_screen screen allowed scheduled")
    links = writer(stack, out, "dependencies.csv", "pair basis shared_frames n_shared")
    counts = Counter()
    for p in pairs.values():
        pair_csv({k: v for k, v in p.items() if k != "flags"})
        counts["adjacent" if p["steps"] == 1 else "distant"] += 1
        counts["short_140"] += p["short_140"]
        for item in c.controls(p):
            forms(item)
            counts["screen_"+item["screen"]] += 1
            if item["scheduled"]:
                counts["scheduled_"+item["kind"]] += 1
            if p["steps"] == 1:
                counts["adjacent_"+item["screen"]] += 1
            if item["allowed"]:
                counts["allowed_"+item["kind"]] += 1
    for row in contrast.dependencies(pairs):
        links(row)
        counts["pairs_sharing_frame_twice"] += row["n_shared"]
    counts["pairs_sharing_frame"] = counts.pop("pairs_sharing_frame_twice") // 2
    return counts


def plan_scope(root, domain, ph, groups):
    plan, plan_sha = c.read(root/"plan.json")
    driver = sha(root/"batch7.m")
    path = Path(plan["index"])
    if path == c.BASE/"real7/private/preview.json" and plan["preview"] and domain == "strict":
        ctx = dict(index=field.geometries(path), geometry="pilot", domain=domain, parents_sha=ph,
                   preview=True)
    else:
        ctx = geometry.binding(path, domain, ph, groups)
        c.require(plan["versions"]["receipt_sha"] == ctx["receipt_sha"] and
                  Path(plan["parents"]) == c.BASE/"weekend/private"/
                  (geometry.NAMES[ctx["geometry"]]+".json"), "plan_inventory")
    seed = {k: v for k, v in plan.items() if k not in ("groups", "failed", "run")}
    c.require(plan["status"] == c.STATUS and plan["run"] == root.name and plan["domain"] == domain
              and root.name == field.json_sha(seed)[:20] and plan["preview"] == ctx["preview"]
              and plan["parents_sha"] == ph and plan["index_sha"] == ctx["index"][1]
              and plan["versions"]["driver_sha"] == driver, "run_binding")
    available = {p["batch_id"] for family in groups.values() for p in family.values()}
    selected = plan["selection"]
    c.require(len(set(selected)) == len(selected) > 0 and set(selected) <= available
              and plan["group"] in ("real", "approx", None), "run_selection")
    scope = c.unique(((key, g["group"]), (g["requests"][key], g["rejections"][key]))
                     for g in plan["groups"] for key in g["batch_ids"])
    for r in plan["failed"]:
        key = (r["batch_id"], r["group"])
        c.require(key not in scope and r["key"] is None, "failed_scope")
        scope[key] = (None, field.json_sha([r]))
    c.require(set(scope) == {(k, g) for k in selected for g in ("real", "approx")
                            if plan["group"] in (None, g)}, "plan_scope")
    c.require(ctx["geometry"] != "real" or plan["group"] == "real", "real_only")
    return dict(ctx, driver=driver, plan_sha=plan_sha, scope=scope,
                adapter_sha=plan["versions"]["adapter_sha"])


def failed(e):
    return str(e) if type(e) is ValueError and re.fullmatch(r"[a-zA-Z0-9_.]+", str(e)) else type(e).__name__


def load_group(folder, parent, vi, group, ctx, expected, issue):
    domain = ctx["domain"]
    rejected = set()
    record = dict(batch_id=parent["batch_id"], group=group, domain=domain)
    ticket = ctx["scope"].get((parent["batch_id"], group))
    if ticket is None:
        return dict(record, status="outside_plan"), None
    qh, reject_sha = ticket
    if qh:
        q, _ = c.read(folder/"request.json", qh)
        if "adapter_sha" in ctx:
            c.require(q["adapter"] == ctx["adapter_sha"], "adapter_version")
        c.require(q["parents_sha"] == ctx["parents_sha"] and q["index_sha"] == ctx["index"][1]
                  and q["group"] == group and q["domain"] == domain
                  and q["parent_id"] == vi[0]["id"], "plan_request")
        field.protocol(q, parent)
        record.update(request_sha=qh, request_id=q["id"], parent_id=q["parent_id"])
    path = folder / "rejected.json"
    rows = []
    if path.exists():
        rows, record["rejected_sha"] = c.read(path)
        c.require(isinstance(rows, list), "rejected_format")
        for r in rows:
            key = r["key"]
            c.require(r["batch_id"] == parent["batch_id"] and r["group"] == group
                      and (key is None or key in expected) and r["stage"] and r["reason"],
                      "rejection_origin")
            rejected.add(key)
            issue(dict(batch_id=r["batch_id"], group=group, key=key, stage=r["stage"], reason=r["reason"]))
    present = (folder/"accepted.json").exists()
    if None not in rejected or qh is None:
        c.require(field.json_sha(rows) == reject_sha, "plan_rejections")
    c.require(not (None in rejected and present), "package_conflict")
    if qh and None not in rejected:
        field.request_states(q, parent, vi, group, ctx, expected, rejected)
        record["steps"] = len(q["steps"]) - int(domain == "expanded")
    if not present:
        return dict(record, status="rejected" if None in rejected else "pending"), None
    c.require(not ctx["preview"] and qh is not None and not (folder/"response.json.pending").exists(),
              "preview_response")
    data = field.verify(folder, parent, vi, group, q, qh)
    return dict(record, status="accepted", **data["meta"]), data


def package(root, parent, vi, ctx, pairs, expected, report, issue):
    batch_id = parent["batch_id"]
    groups, log = {}, {}
    for group in ("real", "approx"):
        folder = root/batch_id/group
        try:
            log[group], groups[group] = load_group(
                folder, parent, vi, group, ctx, expected[group], issue)
        except ISSUES as exc:
            issue(dict(batch_id=batch_id, group=group, stage="input", reason=failed(exc)))
            log[group] = dict(batch_id=batch_id, domain=ctx["domain"], group=group, status="invalid")
            groups[group] = None
    real = groups["real"]["states"] if groups["real"] else {}
    approx = {}
    if groups["approx"] and real:
        try:
            log["approx"]["common_ohm"] = field.common_zero(groups["real"], groups["approx"])
            models = groups["approx"]["states"]
            log["approx"]["identity_ohm"] = contrast.check_duplicates(pairs, real, models,
                                                                       parent["leads"])
            approx = models
        except ISSUES as exc:
            log["approx"]["status"] = "invalid"
            issue(dict(batch_id=batch_id, group="approx", stage="common", reason=failed(exc)))
    for row in log.values():
        report(row)
    return real, approx


def output(stack, out, counts):
    packages = writer(stack, out, "packages.csv",
                      "batch_id group domain status steps rejected_sha accepted_sha request_sha response_sha "
                      "request_id parent_id zero_shift_ohm max_common local_zero_sha region_sha "
                      "common_ohm identity_ohm")
    failures = writer(stack, out, "failures.csv", "batch_id group stage key reason")
    fields = "anchor set_id policy source domain pair lead variant kind "
    results = writer(stack, out, "responses.csv", fields + "batch_id level points real_mohm "
                     "real_sign real_dh_ml real_dh_error_ml model_mohm model_dh_ml model_dh_error_ml "
                     "error_mohm abs_error_mohm model_sign opposite overlap boundary")
    ranges = " ".join(f"{x}_{y}" for x in ("real", "model", "error")
                      for y in ("range_mohm", "mesh_mohm", "quad_mohm", "sign_stable"))
    repeats = writer(stack, out, "repeats.csv", fields + "n missing decision main_real_mohm "
                     "main_model_mohm main_error_mohm main_overlap " + ranges +
                     " overlap_stable spread_mohm above_spread threshold_clear")

    def report(row):
        packages(row)
        counts[row["group"]+"_"+row["status"]] += 1
        if "steps" in row:
            counts[row["group"]+"_requested_states"] += row["steps"]

    def issue(row):
        failures(row)
        counts["issues_"+row["stage"]] += 1

    return report, issue, results, repeats


def analyze(stack, out, groups, pairs, states, root, ctx, counts):
    report, issue, results, repeats = output(stack, out, counts)
    parents = writer(stack, out, "parents.csv", "batch_id request_sha accepted_sha response_sha parent_id")
    for (anchor, set_id, policy), family in sorted(groups.items()):
        selected = [p for p in pairs.values() if p["anchor"] == anchor]
        values = defaultdict(dict)
        for grid, parent in family.items():
            vi = field.parent_files(parent)
            parents(dict(batch_id=parent["batch_id"], request_sha=parent["request_sha"],
                         accepted_sha=parent["accepted_sha"], response_sha=vi[1], parent_id=vi[0]["id"]))
            counts["VI"] += 1
            if root is None:
                continue
            common = dict(anchor=anchor, set_id=set_id, policy=policy,
                          source=parent["source"], domain=ctx["domain"])
            real, approx = package(root, parent, vi, ctx, selected, states[anchor], report, issue)
            for lead in parent["leads"]:
                for row in contrast.contrasts(selected, real, approx, lead):
                    results(dict(common, batch_id=parent["batch_id"], level=grid[0], points=grid[1],
                                 **row))
                    counts["responses_"+row["kind"]] += 1
                    values[row["pair"], lead, row["variant"], row["kind"]][grid] = row
        for (pair, lead, variant, kind), rows in values.items():
            stability = contrast.numerical(rows)
            repeats(dict(common, pair=pair, lead=lead, variant=variant, kind=kind, **stability))
            counts["repeat_"+stability["decision"]] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", choices=("parents", "preview", "final"), default="parents")
    parser.add_argument("--run", help="Имя каталога готовой выдачи field7")
    parser.add_argument("--domain", choices=("strict", "expanded"))
    parser.add_argument("--geometry", choices=tuple(geometry.NAMES), help="Отдельная проверка описи real7")
    args = parser.parse_args()
    c.require(bool(args.run or args.geometry) == bool(args.domain), "run_and_domain")
    pairs, states = c.catalog()
    groups, ph = c.families(c.BASE/"weekend/private"/(args.parents+".json"), states)
    inputs = dict(checks=c.CHECKS, plan=c.PLAN, parents_sha=ph, parents=args.parents,
                  transitions=c.read(c.BASE/"transitions7/checks.json", c.CHECKS)[0]["tables"])
    root = ctx = None
    if args.run:
        c.require(re.fullmatch(r"[A-Za-z0-9_-]+", args.run), "run")
        root = c.BASE/"field7/private"/args.run
        ctx = plan_scope(root, args.domain, ph, groups)
        inputs.update(driver_sha=ctx["driver"], adapter_sha=ctx["adapter_sha"],
                      plan_sha=ctx["plan_sha"], run=args.run)
    elif args.geometry:
        name = "index" if args.domain == "strict" else "expanded"
        path = c.BASE/"real7/private"/args.geometry/(name+".json")
        ctx = geometry.binding(path, args.domain, ph, groups)
    if ctx:
        c.require(args.geometry in (None, ctx["geometry"]) and
                  geometry.NAMES.get(ctx["geometry"], "parents") == args.parents, "parent_scope")
        inputs.update(index_sha=ctx["index"][1], domain=args.domain, geometry=ctx["geometry"],
                      preview=ctx["preview"], receipt_sha=ctx.get("receipt_sha"),
                      program_sha=ctx.get("program_sha"))
    c.require(c.PRIVATE.resolve().parent == c.HERE, "private")
    c.PRIVATE.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=(args.domain or "catalog")+"_", dir=c.PRIVATE))
    with ExitStack() as stack:
        counts = lists(stack, out, pairs)
        counts["families"] = len(groups)
        counts["phases"] = sum(len(s["real"]) for s in states.values())
        if ctx and ctx["geometry"] != "pilot":
            emit = writer(stack, out, "geometry.csv", "anchor level points mesh_sha region_sha "
                          "zero_sha pair start_ok stop_ok available variants")
            geometry.coverage(ctx, states, pairs, groups, emit, counts)
        analyze(stack, out, groups, pairs, states, root, ctx, counts)
    versions = {file.name: sha(file) for file in c.HERE.glob("*.py")}
    summary = dict(status=c.STATUS, electrical_release=False, python=sys.version.split()[0],
                   inputs=inputs, code=versions, counts=counts,
                   files={f.name: sha(f) for f in out.glob("*.csv")})
    data = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False).encode()
    path = out/"summary.json"
    path.write_bytes(data)
    saved, h = c.read(path, c.digest(data))
    c.require(all(sha(out/name) == stamp for name, stamp in saved["files"].items()), "readback")
    print(json.dumps(dict(output=out.name, sha=h, counts=counts), sort_keys=True))
    return int(any(counts[k+"_invalid"] for k in ("real", "approx")))


if __name__ == "__main__":
    sys.exit(main())
