"""Время по фактическим длительностям заданий. Без запуска MATLAB."""

from parents import Z, BASE, N, read, require
from statistics import median
import collections
import sys


def durations():
    samples = collections.defaultdict(list)
    for f in (Z / "w").glob("*/elapsed.json"):
        bundle = read(f.parent / "bundle.json")
        k = len(bundle["jobs"])
        if k <= 1:
            continue
        kind = bundle["version"].split(".")[0]
        if kind == "VII":
            k //= 4
        require(kind in ("VI", "VII") and k in (4, 8), "timing")
        samples[k, kind].append(read(f)["seconds"])
    return samples


def estimate():
    rates = durations()
    plan = read(Z / "plan.json")
    backlog = collections.Counter()
    count = collections.Counter()
    seconds = 0
    workers = 0
    for f in Z.glob("worker*.json"):
        workers += read(f)["stage"] in ("running", "waiting")
    for group, ks in plan["groups"].items():
        by6 = Z / "jobs" / (group + ".json")
        n = len(ks) // 2
        if by6.exists():
            h = read(by6)["held"]
            count["VI"] += len(ks)
            count["held"] += len(h)
        else:
            h = []
            backlog[n, "VI"] += 2
        for level in (1, 2):
            by7 = Z / "jobs" / (group + "_v7_" + str(level) + ".json")
            if by7.exists():
                count["VII"] += len(read(by7)["answers"])
            elif len(h) < len(ks):
                backlog[n, "VII"] += 1
    for (n, kind), groups in backlog.items():
        obs = rates[n, kind]
        if not obs:
            obs = [s * (n / 8) for s in rates[8, kind]]
        seconds += groups * (median(obs) + (18 if kind == "VI" else 10))
    print("counts", dict(count), "workers", workers, "remaining", dict(backlog))
    print(
        "median seconds", [(k, len(v), round(median(v))) for k, v in rates.items() if v]
    )
    # Незаконченные группы считаем полностью. Ещё не проверенные варианты считаем допущенными.
    print(
        "remaining CPU queue minutes",
        round(seconds / 60),
        "ideal share",
        round(seconds / (60 * workers)) if workers else None,
    )
    if list((Z / "jobs").glob("*.err")) or any(
        read(s)["stage"] == "failed" for s in Z.glob("*/state.json")
    ):
        print("technical failure: estimate incomplete")


def from_series():
    folder = next((N / "electric/private/series7").glob("abef5640b759d242"))
    pairs = collections.defaultdict(list)
    for six in BASE.glob("g???.json"):
        a = read(six)
        b = read(folder / six.name)
        if len(a["receipts"]) != 8 or set(a["receipts"]) != set(b["receipts"]):
            continue
        batch = next(iter(a["receipts"]))
        person = batch[:2]
        if person in ("U1", "U2"):
            count = len(read(BASE.parents[1] / batch / "request.json")["leads"])
            pairs[person, count].append((a["seconds"], b["seconds"]))
    for label, values in sorted(pairs.items()):
        print(label, len(values), "VI/VII", *(round(median(x)) for x in zip(*values)))
    return pairs


if __name__ == "__main__":
    estimate()
    if "bench" in sys.argv:
        from_series()
