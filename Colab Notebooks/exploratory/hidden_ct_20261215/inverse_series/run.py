"""Offline Series V. Default: validate the plan only. No MATLAB or forward solver."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import io
import platform

from catalog import (GRID, HERE, SHAPES, STATUS, checksum, designs, require, stages, trials, verify)
from bounds import ablations, np, summary
from audit import archive, arithmetic
import transfer as iv
from transfer import queue
import scipy

PRIVATE = HERE / "private"
QUEUE = PRIVATE / "q"


def table(rows):
    stream = io.StringIO(newline="")
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = csv.DictWriter(stream, fieldnames=cols, lineterminator="\n")
    out.writeheader()
    for r in rows:
        out.writerow({k: format(x, ".12g") if isinstance(x, float) else x for k, x in r.items()})
    return stream.getvalue().encode()


def plan(digest=None):
    verify()
    doc = iv.load(digest) if digest else None
    tasks = [dict(id="math")]
    for rr in GRID:
        for shape in SHAPES:
            tasks.append(dict(id=f"rr{rr}_{shape}", rr=rr, shape=shape, after=["math"]))
    if doc:
        checks = [r["id"] for r in tasks]
        for j, name in enumerate(sorted(doc["setups"])):
            for i in range(len(iv.times(doc))):
                tasks.append(dict(id=f"v{j:02d}_{i}", setup=name, transition=i, after=checks))
    program = {f.name: checksum(f) for f in sorted(HERE.glob("*.py"))}
    return dict(status=STATUS, mode="IV" if doc else "verification", iv=digest,
                base_edges=iv.validate(doc) if doc else [], tasks=tasks,
                source=checksum(HERE / "inputs.sha256"), program=program,
                anchors=[iv.anchor_digest(k) for k in GRID], registry=iv.limits.SHA,
                python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__), doc


def accept(task, payload, doc):
    if task["id"] == "math":
        require(payload == dict(rows=48, nesting=72, triple_width=[1., 1.],
                                triple_hit=[1, 0], references=20, exchange_paths=28),
                "mathematical control")
        return
    if "setup" in task:
        name, i = task["setup"], task["transition"]
        rr, start, stop = iv.times(doc)[i]
        leads = doc["setups"][name]["channels"]
        expected = len(iv.supported(doc)) * 2**len(leads)
        require(len(payload["detail"]) == expected and
                all((r["setup"], r["rr"], r["start"], r["stop"]) == (name, rr, start, stop)
                    for r in payload["rows"]), "IV scope")
    else:
        n = len(GRID[task["rr"]])-1
        native = task["shape"] == "native"
        expected = n*(16 if native else 12)
        checks = payload["checks"]
        require(checks["coverage"] == 9*n and checks["kr1"] == (6*n if native else 0)
                and checks["omitted"] == (4*n if native else 0) and checks["max_error_ml"] <= 1e-7
                and payload["summary"] == list(summary(payload["rows"])), "archive controls")
    rows = payload["rows"]
    require(len(rows) == expected == len({(r["rr"], r["start"], r["stop"], r["stage"], r["keep"])
                                          for r in rows}), "incomplete design")
    for r in rows:
        require(r["status"] in ("ok", "empty", "numerical"), "status")
        if r["status"] != "ok":
            require("width_LV" not in r and not r["candidate"], "false estimate")
            continue
        require(r["high_H"] >= r["low_H"] and r["width_LV"] == (r["high_H"]-r["low_H"])/2,
                "width")
        require(not r["candidate"] or (r["hit_H"] and r["both"] and not r["edge"] and
                                      r["narrower"]), "false gain")


def execute(schedule, doc, root=QUEUE):
    def work(task, tmp, tick):
        if task["id"] == "math":
            return arithmetic()
        if "setup" in task:
            return iv.analyze(doc, task["setup"], task["transition"])
        return archive(task["rr"], task["shape"])

    require(root.resolve().is_relative_to(PRIVATE) and PRIVATE.resolve() == PRIVATE,
            "local queue only")
    out, state = queue.execute(root, schedule, work, lambda t, p: accept(t, p, doc),
                               attempts=2, limit_s=900)
    if set(state.values()) != {"ok"}:
        print({k: v for k, v in state.items() if v != "ok"})
        raise RuntimeError("incomplete verification: see local events.jsonl")
    require(plan(schedule["iv"])[0] == schedule, "changed inputs")
    return out


def payloads(schedule, out):
    version = queue.validate_plan(schedule)
    for t in schedule["tasks"]:
        r = queue.read(out / t["id"] / "accepted.json")
        require(r["id"] == t["id"] and r["version"] == version
                and r["sha256"] == queue.digest(queue.encode(r["payload"])), "invalid cache")
        yield t, r["payload"]


def report(schedule, out):
    audit, saved, live, controls = [], [], [], []
    for t, p in payloads(schedule, out):
        if "setup" in t:
            live.extend(p["rows"])
        elif "shape" in t:
            audit.append(dict(task=t["id"], **p["checks"]))
            saved.extend(p["summary"])
            controls.extend(p["rows"])
        else:
            print("math", p)
    tables = {"setups.csv": list(designs()), "stages.csv": list(stages()),
              "transitions.csv": list(trials()), "checks.csv": audit, "summary.csv": saved,
              "ablation.csv": list(ablations(controls))}
    print("controls", {k: sum(r[k] for r in audit) for k in ("coverage", "kr1", "omitted")},
          "max_ml", max(r["max_error_ml"] for r in audit))
    if live:
        rows = [dict(setup=name, **r) for name in sorted({r["setup"] for r in live})
                for r in summary([s for s in live if s["setup"] == name])]
        for name, items in (("analysis", live), ("summary", rows),
                            ("ablation", list(ablations(live))), ("pads", list(iv.contrasts(live)))):
            if items:
                queue.write(out / (name+".csv"), table(items))
        require(all(r["status"] != "numerical" and not r["hidden_failure"] for r in live),
                "numerical: inspect IV cases")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "replay", "iv"), default="plan", nargs="?")
    parser.add_argument("--iv-sha")
    parser.add_argument("--version")
    parser.add_argument("--create", action="store_true", help="create absent public control tables")
    args = parser.parse_args()
    require(not args.create or args.mode == "replay", "public output only for controls")
    require(args.mode != "iv" or args.iv_sha, "IV digest required")
    require(args.mode != "replay" or args.iv_sha is None, "replay excludes IV")
    schedule, doc = plan(args.iv_sha)
    version = queue.validate_plan(schedule)
    print(schedule["mode"], version, len(schedule["tasks"]))
    if args.mode == "plan":
        return
    if args.mode == "iv":
        require(args.version == version, "IV requires exact version")
        for name, items in (("setups.csv", designs()), ("stages.csv", stages()),
                            ("transitions.csv", trials())):
            require((HERE / name).read_bytes().replace(b"\r\n", b"\n") == table(list(items)),
                    "changed design")
    out = execute(schedule, doc)
    for name, rows in report(schedule, out).items():
        body = table(rows)
        f = HERE / name
        if args.create and not f.exists():
            with f.open("xb") as stream:
                stream.write(body)
        require(f.read_bytes().replace(b"\r\n", b"\n") == body, "changed table: "+name)
    print("verified")


if __name__ == "__main__":
    main()
