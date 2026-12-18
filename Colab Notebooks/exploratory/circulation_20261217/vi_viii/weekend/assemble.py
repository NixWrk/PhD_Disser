"""Пересобрать входы У1 и У2 после приёмки исправленных сеток. Без запуска поля."""

import sys
import time
import subprocess
from parents import N, Z, OUT, read, sha, emit, require, prepare, select
from drive import cli, lock, stamp, versions, build, validate, FIELD


def collect(wait=False):
    started = time.monotonic()
    pinned = versions()

    def state(status, **kw):
        emit(OUT / "assembly.json", dict(status=status, at=stamp(), **kw))

    with lock():
        while True:
            require(versions() == pinned, "updated programs")
            if (OUT / "STOP").exists():
                state("paused")
                return
            require(time.monotonic() - started < 36 * 3600, "time limit")
            geometry = N / "real7/private/preview/receipt.json"
            plan = read(Z / "plan.json")
            missing = [
                name
                for name in plan["groups"]
                if name.startswith("U1_")
                and not (Z / "jobs" / (name + ".json")).is_file()
            ]
            require(
                not any((Z / "jobs" / (key + ".err")).exists() for key in missing),
                "U1 error",
            )
            if not missing and geometry.is_file():
                break
            state("waiting", groups=len(missing), geometry=geometry.is_file())
            if not wait:
                return
            time.sleep(60)
        state("parents")
        prepare("final")
        _, info = select()
        state("geometry", scope=info)
        cli(["real7/prepare.py", "--parents", "final"])
        cli(["check7r/prepare.py","--parents","final","--geometry","final","--domain","expanded"])
        state("requests", scope=info)
        job = build("final", "expanded", "all")
        require(job["programs"] == pinned and not job["blocked"], "assembly")
        folder = OUT / job["run"]
        f = folder / "queue.json"
        h = sha(f)
        validate(folder, h)
        plan = read(FIELD / "private" / job["run"] / "plan.json")
        require(
            not plan["failed"]
            and not plan["preview"]
            and 4 * len(job["units"]) == len(read(OUT / "final.json")),
            "coverage",
        )
        for stage in ("real", "approx"):
            gid = next(t["jobs"][0] for t in job["units"] if t["group"] == stage)
            cli(["-m", "field7.runner", "--resume", job["run"], "--group-id", gid])
        state(
            "prepared",
            run=job["run"],
            sha256=h,
            scope=info,
            states=sum(g["states"] for g in plan["groups"]),
            units=len(job["units"]),
            solver_started=False,
        )


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["--wait"]), "preparation only")
    try:
        collect(bool(sys.argv[1:]))
    except Exception as exc:
        error = (
            exc.stderr if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        )
        emit(OUT / "assembly_error.json", dict(at=stamp(), message=error[-1800:]))
        raise
