"""Run independent IV requests concurrently. Accept them in the original order."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from statistics import median
import sys
import time
import uuid

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "electric"))
from autonomous4 import Series
from solve4 import Study, STATES, ROOT, record, read, write, encode, digest, sha, check, resources

VERSION = "3f913269fcf41f5cebe67b79f947c5beafd50283e7f3b13e09acfab99b6b7e03"
GIB = 2 ** 30


def match(first, second):
    return (first["level"] == 1 and second["level"] == 2 and
            first["id"].endswith(("_b07_L1", "_b08_L1", "_b09_L1")) and
            second["id"] == first["id"][:-1] + "2" and second["after"] == [first["id"]] and
            first["case"] == second["case"] and first["names"] == second["names"] and
            len(first["names"]) == 80 and not set(first["names"]).intersection(STATES))


def reference(study, case):
    totals = []
    for i in range(1, 7):
        pair = [f"{case}_b{i:02d}_L{n}" for n in (1, 2)]
        if all(len(study.jobs[k]["names"]) == 80 and (study.out/k/"accepted.json").is_file()
               for k in pair):
            totals.append(sum(record(study.out, k, study.version)["elapsed"] for k in pair))
    check(len(totals) >= 3 and min(totals) > 0, "missing matched serial controls")
    return totals


def faster(ratios, free):
    return bool(ratios) and free > 19 and median(ratios[-3:]) < 1


class Dual(Series):
    def __init__(self):
        super().__init__()
        check(self.version == VERSION and sha(self.out/"plan.json") == VERSION, "changed IV")
        tasks = self.plan["tasks"]
        self.pairs = {a["id"]: b for a,b in zip(tasks, tasks[1:]) if match(a,b)}
        self.controls = {b["case"]: reference(self,b["case"]) for b in self.pairs.values()}
        self.pending = self.sample = None
        self.ratios = []
        self.enabled = True
        self.folder = HERE/"private"/uuid.uuid4().hex[:12]
        self.driver = sha(Path(__file__))

    def event(self, stage, **kw):
        item = dict(stage=stage, time=time.time(), version=self.version, driver=self.driver, **kw)
        with (self.folder/"pairs.jsonl").open("ab") as f:
            f.write(encode(item))
        print(item, flush=True)

    def finish_pair(self):
        if self.sample is None:
            return
        stats, start = self.sample
        self.sample = None
        if not all((self.out/key/"accepted.json").exists() for key in stats["ids"]):
            self.enabled = False
            self.event("unaccepted", **stats)
            return
        # Next work call follows the standard acceptance and atomic commits.
        elapsed = time.monotonic() - start
        ratio = elapsed / stats["serial"]
        self.ratios.append(ratio)
        self.enabled = self.enabled and faster(self.ratios, stats["min_gib"])
        self.event("accepted", elapsed=elapsed, ratio=ratio, continue_dual=self.enabled, **stats)

    def take_second(self, job, tmp):
        key, src, future, stats, start = self.pending
        self.pending = None
        check(key == job["id"] and (self.out/job["after"][0]/"accepted.json").exists(), "unexpected L2")
        try:
            payload = future.result()
        except Exception as exc:
            self.enabled = False
            self.event("second_error", key=key, error=type(exc).__name__)
            raise  # Original retry or rejection policy.
        check(not payload["files"] and sha(src/"response.json") == payload["sha"] and
              sha(src/"input.json") == digest(encode(self.request(job))), "changed L2")
        for name in ("input.json", "response.json", "matlab.log"):
            if (src/name).exists():
                write(tmp/name, (src/name).read_bytes())
        self.sample = stats, start
        return dict(payload, attempt=tmp.name)

    def work(self, job, tmp, tick):
        self.finish_pair()
        if self.pending is not None:
            return self.take_second(job,tmp)
        key = job["id"]
        b = self.pairs.get(key)
        free = psutil.virtual_memory().available/GIB
        if (not self.enabled or b is None or tmp.name != "try1" or free <= 30 or
                (self.out/b["id"]).exists() or resources(ROOT) or (ROOT/"STOP").exists()):
            return super().work(job,tmp,tick)
        start = time.monotonic()
        stats = dict(ids=[key,b["id"]], serial=median(self.controls[job["case"]]), min_gib=free)
        src = self.folder/b["id"]/"try1"
        src.mkdir(parents=True)
        self.event("start", **stats)

        def beat():
            stats["min_gib"] = min(stats["min_gib"],psutil.virtual_memory().available/GIB)
            tick()

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(Study.work,self,b,src,lambda: None)
            try:
                payload = super().work(job,tmp,beat)
            except Exception:
                self.enabled = False
                raise
            finally:
                while not wait([future], timeout=12).done:
                    beat()
        beat()
        self.pending = b["id"],src,future,stats,start
        return payload

    def execute(self):
        self.folder.mkdir(parents=True)
        self.event("ready", controls=self.controls)
        try:
            self.unattended()
        finally:
            self.finish_pair()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("plan","run"))
    cli.add_argument("--version",required=True)
    cli.add_argument("--driver",required=True)
    args = cli.parse_args()
    check(args.version == VERSION and args.driver == sha(Path(__file__)), "revision")
    study = Dual()
    print(study.version, len(study.pairs), "eligible pairs", study.folder.name, flush=True)
    if args.action == "run":
        study.execute()
