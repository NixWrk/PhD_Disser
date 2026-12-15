"""Geometry only. Prepare four grid groups with the existing single-writer queue."""
import argparse
import csv
import io
import platform

from grid import HERE, II, VERSION, LEVELS, OUT, FIXED, STATUS, np, plan, psutil, require, sha
from arm_data import MANIFEST, queue, read, normalized
from transfer_arms import build
from verify_shapes import check_grid
import scipy


def descriptor():
    plan()
    scripts = {k: sha(HERE / k) for k in ("release.py", "grid.py", "transfer_arms.py",
                                          "verify_shapes.py")}
    tasks = [dict(id=f"{s}_L{l}", subject=s, level=l, after=[] if l == 1 else [s + "_L1"])
             for s, l in LEVELS]
    return dict(tasks=tasks, kind="III_geometry_only", series_ii=VERSION, reference=MANIFEST,
                device="Scorpion", frequency_hz=100000, shapes=list(FIXED), status=STATUS,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                scripts=scripts)


def seals(task):
    name = task["id"]
    root = OUT / name
    meta = plan()[name + "_fresh"]
    grid = II / "mesh/private" / name
    pads = II / "pads/private" / name
    require(sha(grid / "ready.json") == meta["grid"] and sha(pads / "ready.json") == meta["pads"]
            and sha(grid / "mesh.mat") == meta["files"]["mesh"], "II grid or contact marker")
    for kind in ("support", "pads"):
        require(sha(pads / (kind + ".mat")) == meta["files"][kind], "contact source changed")
    result = {}
    for shape in FIXED:
        marker = root / (shape + ".json")
        d = read(marker)
        require(d["ok"] is True and d["shape"] == shape and d["subject"] == task["subject"]
                and d["level"] == task["level"] and d["series_ii"] == VERSION
                and d["root_manifest"] == MANIFEST and d["mesh_sha"] == meta["files"]["mesh"]
                and d["sha"] == sha(marker.with_suffix(".npz"))
                and d["nodes_sha"] == sha(marker.with_suffix(".mat")), "package identity")
        result[shape] = dict(marker=sha(marker), audit=sha(OUT / "checks" / name / marker.name))
    return result


def accept(task, payload):
    require(payload["files"] == seals(task), "changed output")
    t = payload["tables"]
    count = 16 if task["subject"] == "U1" else 20
    require(len(t["contacts"]) == count and len(t["levels"]) == 1
            and [r["shape"] for r in t["forms"]] == list(FIXED), "incomplete group")
    for rows in t.values():
        for r in rows:
            require(r["subject"] == task["subject"] and r["level"] == task["level"]
                    and r["status"] == STATUS, "wrong grid")
    for r in t["forms"]:
        require(r["contacts"] == count and r["contact_shift_mm"] == 0
                and r["ids"] == t["levels"][0]["ids"] and r["min_volume_ml"] > 0
                and r["max_fat_error_ml"] <= 1e-7 and r["tissue_error_ml"] <= 1e-10
                and r["p1_previous_mm"] < 1e-9 and r["hull_error"] < 1e-9, "QC")


def csv_data(rows):
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for r in rows:
        require(set(r) == set(out.fieldnames), "CSV columns")
        out.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in r.items()})
    return buf.getvalue().encode()


def run(prepare=False, export=False):
    recipe = descriptor()
    recipe["rebuild"] = prepare

    def work(task, directory, tick):
        s, l = task["subject"], task["level"]
        if prepare:
            build(s, l, FIXED)
        checks = check_grid(s, l)
        print(task["id"], "checked", len(checks["forms"]), flush=True)
        return dict(tables=checks, files=seals(task))

    with queue.lock(OUT):
        path, states = queue.execute(OUT / "q", recipe, work, accept)
        print("III geometry", path.name, states, flush=True)
        for key, state in states.items():
            if state == "rejected":
                print(key, read(path / key / "rejected.json")["reason"], flush=True)
        require(all(s == "ok" for s in states.values()), "incomplete geometry")
        require(dict(descriptor(), rebuild=prepare) == recipe, "code changed during verification")
        tables = {k: [] for k in ("levels", "forms", "contacts")}
        for task in recipe["tasks"]:
            rec = read(path / task["id"] / "accepted.json")
            require(rec["version"] == path.name and rec["id"] == task["id"] and
                    queue.digest(queue.encode(rec["payload"])) == rec["sha256"], "queue identity")
            for name in tables:
                tables[name].extend(rec["payload"]["tables"][name])
        outputs = {name + ".csv": csv_data(rows) for name, rows in tables.items()}
        for name, data in outputs.items():
            queue.write(path / name, data)
        summary = dict(version=path.name, status=STATUS, solutions=0,
                       products={name: queue.digest(data) for name, data in outputs.items()})
        queue.write(path / "summary.json", queue.encode(summary))
        if export:
            for name, data in outputs.items():
                target = HERE / name
                require(not target.exists() or normalized(target) == data, "conflicting CSV " + name)
            for name, data in outputs.items():
                if not (HERE / name).exists():
                    queue.write(HERE / name, data)
        print(summary, flush=True)
    mem = psutil.Process().memory_info()
    peak = max(getattr(mem, "peak_wset", mem.rss), getattr(mem, "peak_pagefile", 0))
    print("peak MiB", round(peak / 2**20, 1))
    require(peak < 5 * 2**30, "memory ceiling")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", action="store_true", help="prepare shapes before verification")
    cli.add_argument("--export", action="store_true", help="write the checked anonymous tables")
    args = cli.parse_args()
    run(args.prepare, args.export)
