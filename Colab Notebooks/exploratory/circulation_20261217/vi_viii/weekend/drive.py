"""Автономная выдача отдельных R–R. Без подкоманды run нет запуска MATLAB."""

import argparse
import concurrent.futures as cf
from contextlib import contextmanager
import datetime as dt
import json
import os
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path
import psutil
from parents import HERE, N, OUT, Z, read, sha, require, emit
from gates import cases, inspect

FIELD = N / "field7"
CHECK = N / "check7r"
FILES = ("parents.py", "layout.py", "gates.py", "drive.py")


def stamp():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def versions():
    paths = [HERE / f for f in FILES]
    for folder in (FIELD, CHECK, N / "real7", N / "inverse9"):
        paths.extend(
            f for f in folder.iterdir() if f.suffix in (".py", ".in", ".m", ".cpp")
        )
    return {f.relative_to(N).as_posix(): sha(f) for f in sorted(paths)}


def cli(args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return sp.run(
        [sys.executable, "-B", "-X", "utf8", *map(str, args)],
        cwd=N,
        env=env,
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )


def geometry(mode, domain, stage):
    base = N / "real7/private"
    if mode == "final":
        base = base / "final"
    elif stage == "real":
        base = base / "real"
    return base / ("expanded.json" if domain == "expanded" else "index.json")


def build(mode, domain, stage):
    parents = OUT / (mode + ".json")
    index = geometry(mode, domain, stage)
    args = ["-m", "field7.runner", "--parents", parents, "--index", index]
    if stage == "real":
        args.extend(["--group", "real"])
    init = json.loads(cli(args).stdout.strip().splitlines()[-1])
    run = init["run"]
    require(Path(run).name == run and run not in (".", ".."), "run")
    root = FIELD / "private" / run
    plan = root / "plan.json"
    require(sha(plan) == init["plan_sha"], "plan SHA")
    require(
        stage != "all" or any(g["group"] == "approx" for g in read(plan)["groups"]),
        "missing approximations",
    )
    data = read(parents)
    groups = read(plan)["groups"]
    units, blocked = cases(data, groups, stage)
    require(not blocked or mode == "preview", "unresolved groups in field plan " + run)
    folder = OUT / run
    folder.mkdir(exist_ok=True, parents=True)
    job = dict(
        run=run,
        stage=stage,
        mode=mode,
        domain=domain,
        parents=sha(parents),
        index=sha(index),
        plan=sha(plan),
        programs=versions(),
        units=units,
        blocked=blocked,
    )
    f = folder / "queue.json"
    emit(f, job, locked=True)
    print(
        dict(
            run=run,
            scheduled=len(units),
            rejected=len(blocked),
            approval_sha=sha(f),
            mode=mode,
        )
    )
    return job


def validate(folder, approved):
    f = folder / "queue.json"
    require(f.is_file() and sha(f) == approved, "queue SHA")
    job = read(f)
    require(
        job["mode"] in ("parents", "final") and job["run"] == folder.name,
        "not executable",
    )
    root = FIELD / "private" / job["run"]
    index = geometry(job["mode"], job["domain"], job["stage"])
    require(
        sha(index) == job["index"]
        and versions() == job["programs"]
        and sha(root / "plan.json") == job["plan"],
        "plan changed",
    )
    path = OUT / (job["mode"] + ".json")
    require(sha(path) == job["parents"], "source")
    parents = {x["batch_id"]: x for x in read(path)}
    return job, parents, root


def checkpoint(folder, idx):
    return folder / ("case%04d.json" % idx)


def preflight():
    require(not list((Z / "jobs").glob("*.err")), "retry errors")
    for f in Z.glob("worker*.json"):
        require(read(f)["stage"] in ("finished", "finished_with_holds"), "retry active")
    require(
        (Z / "complete.json").exists() and read(Z / "complete.json")["pending6"] == 0,
        "retry incomplete",
    )
    require(
        not any(
            (p.info["name"] or "").lower() == "matlab.exe"
            for p in psutil.process_iter(["name"])
        ),
        "MATLAB busy",
    )
    require(
        Path(os.environ["PROJECT_ARCHIVE"]).joinpath("README.md").is_file(), "archive"
    )


@contextmanager
def lock():
    import msvcrt

    with (OUT / "dispatch.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def execute(folder, job, parents, root, idx):
    item = job["units"][idx]
    start = stamp()
    for gid in item["jobs"]:
        if (folder / "STOP").exists():
            return None
        call = [
            "-m",
            "field7.runner",
            "--resume",
            job["run"],
            "--group-id",
            gid,
            "--solve",
            "--approve",
            job["plan"],
        ]
        try:
            cli(call)
        except sp.CalledProcessError as e:
            (folder / ("error%04d.log" % idx)).write_text(
                e.stdout + "\n" + e.stderr, encoding="utf-8"
            )
            raise
    receipt = inspect(root, item, parents)
    require(receipt["domain"] == job["domain"], "domain")
    emit(
        checkpoint(folder, idx),
        dict(start=start, finish=stamp(), **receipt),
        locked=True,
    )
    return receipt["passed"]


def restore(folder, job, parents, root):
    done = {}
    for idx, item in enumerate(job["units"]):
        f = checkpoint(folder, idx)
        if not f.exists():
            continue
        v = read(f)
        if v.get("skip"):
            require(item["group"] == "approx", "skip real")
            done[idx] = False
            continue
        new = inspect(root, item, parents)
        require(
            all(json.loads(json.dumps(new[key])) == v[key] for key in new),
            "changed result",
        )
        done[idx] = new["passed"]
    return done


def dispatch(folder, job, parents, root, workers):
    done = restore(folder, job, parents, root)
    units = job["units"]

    def mark(status, active=()):
        emit(
            folder / "status.json",
            dict(
                at=stamp(),
                stage=status,
                done=len(done),
                accepted=sum(done.values()),
                pending=len(units) - len(done),
                total=len(units),
                running=list(active),
            ),
        )

    real = {
        (x["set_id"], x["anchor"]): i
        for i, x in enumerate(units)
        if x["group"] == "real"
    }
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for stage in ("real", "approx"):
            for pilot in (True, False):
                batch = [
                    i
                    for i, t in enumerate(units)
                    if t["group"] == stage and t["control"] == pilot
                ]
                if not batch:
                    continue
                pending = [i for i in batch if i not in done]
                running = {}
                while pending or running:
                    if (folder / "STOP").exists():
                        mark("stopping", running.values())
                        return False
                    while pending and len(running) < workers:
                        # Запас памяти учитывает процессы, которые ещё только открывают MATLAB.
                        mem = psutil.virtual_memory().available / 2**30
                        if (
                            mem < 14 + 5 * len(running)
                            or shutil.disk_usage(folder).free < 30 * 2**30
                        ):
                            break
                        idx = pending.pop(0)
                        t = units[idx]
                        if (
                            stage == "approx"
                            and not done[real[t["set_id"], t["anchor"]]]
                        ):
                            emit(
                                checkpoint(folder, idx),
                                dict(skip="real", finish=stamp()),
                                locked=True,
                            )
                            done[idx] = False
                            continue
                        running[
                            pool.submit(execute, folder, job, parents, root, idx)
                        ] = idx
                    mark(stage + ("_control" if pilot else ""), running.values())
                    if not running:
                        if pending:
                            time.sleep(20)
                        continue
                    ready, _ = cf.wait(
                        running, timeout=20, return_when=cf.FIRST_COMPLETED
                    )
                    for future in ready:
                        idx = running.pop(future)
                        flag = future.result()
                        if flag is None:
                            return False
                        done[idx] = flag
                if pilot and not all(done[i] for i in batch):
                    mark(stage + "_control_failed")
                    return False
    mark("checked")
    return True


def analyze(folder, job):
    call = cli(
        [
            "check7r/prepare.py",
            "--parents",
            job["mode"],
            "--run",
            job["run"],
            "--domain",
            job["domain"],
        ]
    )
    audit = json.loads(call.stdout.splitlines()[-1])
    target = CHECK / "private" / audit["output"]
    require(sha(target / "summary.json") == audit["sha"], "independent audit")
    name = "ct_" + job["run"] + "_" + sha(folder / "queue.json")[:8]
    inv = N / "inverse9/private" / name
    if not inv.exists():
        cli(
            [
                "inverse9/prepare.py",
                "phases",
                name,
                job["run"],
                "--queue-sha",
                sha(folder / "queue.json"),
            ]
        )
    cli(["inverse9/prepare.py", "verify", name])
    result = read(inv / "receipt.json")
    require(
        result["detail"]["external"]["queue"] == sha(folder / "queue.json")
        and not any(
            k.startswith("invalid") and v
            for k, v in result["detail"]["external"]["units"].items()
        ),
        "inverse validation",
    )
    emit(folder / "analysis.json", dict(inverse=name, check=audit))
    return [
        (prefix + "/" + f.name, f)
        for prefix, d in (("analysis", target), ("inverse", inv))
        for f in d.iterdir()
        if f.is_file()
    ]


def archive(folder, job, root):
    sys.path.insert(0, str(N / "electric"))
    import export6

    items = [("results/" + f.name, f) for f in folder.glob("case*.json")]
    items.extend(
        [
            ("queue.json", folder / "queue.json"),
            ("plan.json", root / "plan.json"),
            ("parents.json", OUT / (job["mode"] + ".json")),
        ]
    )
    for u in job["units"]:
        for k in u["ids"]:
            d = root / k / u["group"]
            for name in (
                "accepted.json",
                "response.json",
                "request.json",
                "rejected.json",
            ):
                f = d / name
                if f.is_file():
                    items.append((f.relative_to(root).as_posix(), f))
    for path in job["programs"]:
        items.append(("code/" + path, N / path))
    result = export6.archive(folder, "CT4D_" + sha(folder / "queue.json")[:16], items)
    require(result["stored"] and result["sha256"] == result["storage_sha"], "archive")
    # При отказе независимой проверки исходные ответы остаются в архиве.
    emit(folder / "field_archive.json", result)
    tables = analyze(folder, job)
    tables.append(("analysis.json", folder / "analysis.json"))
    name = "CT4D_check_" + sha(folder / "queue.json")[:16]
    tables_digest = export6.archive(folder, name, tables)
    require(
        tables_digest["stored"]
        and tables_digest["sha256"] == tables_digest["storage_sha"],
        "analysis archive",
    )
    emit(
        folder / "finished.json",
        dict(at=stamp(), verified=result, analysis=tables_digest),
    )


def start(name, approval, workers):
    require(
        Path(name).name == name and name not in ("..", ".") and 1 <= workers <= 3,
        "scope",
    )
    folder = OUT / name
    with lock():
        job, parents, root = validate(folder, approval)
        require(not (folder / "finished.json").exists(), "already finished")
        preflight()
        try:
            if dispatch(folder, job, parents, root, workers):
                archive(folder, job, root)
        except Exception as e:
            emit(folder / "error.json", dict(at=stamp(), error=str(e)))
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    stage = sub.add_parser("prepare")
    stage.add_argument("mode", choices=["parents", "preview", "final"])
    stage.add_argument("domain", choices=["strict", "expanded"])
    stage.add_argument("scope", choices=["real", "all"])
    launch = sub.add_parser("run")
    launch.add_argument("name")
    launch.add_argument("approval")
    launch.add_argument("--workers", type=int, choices=[1, 2, 3], default=2)
    a = p.parse_args()
    try:
        if a.action == "prepare":
            build(a.mode, a.domain, a.scope)
        else:
            start(a.name, a.approval, a.workers)
    except sp.CalledProcessError as err:
        print(err.stderr[-1600:], file=sys.stderr)
        raise
