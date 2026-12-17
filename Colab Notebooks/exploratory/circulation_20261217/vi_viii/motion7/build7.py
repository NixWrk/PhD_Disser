"""VII. Подготовка по одной маске за раз. Электрический расчёт не вызывается."""
import argparse
from time import perf_counter, process_time

from api7 import (PRIVATE, HERE, VI, BLOCKS, states, p, PINS, check, validate_counts, prepare7)
from geometry7 import Motion, d, np, loadmat
from threadpoolctl import threadpool_limits
import psutil


def resources():
    proc = psutil.Process()
    mem = proc.memory_info().peak_wset
    check(mem < 5_000_000_000, "memory_limit")
    check(sum(f.stat().st_size for f in PRIVATE.rglob("*") if f.is_file()) < 8_000_000_000, "disk_limit")
    return round(mem/1.e6)


def evaluate(model, spec, root, baseline):
    by_q = {}
    for q, counts, metrics in model.evaluate7(spec):
        path = root / f"{spec['key']}_{q}.mat"
        metrics["sha"] = d.mat(path, counts=counts)
        verify = loadmat(path)["counts"]
        check(np.array_equal(verify, counts), "readback")
        if spec["key"] == "zero":
            baseline[q] = (metrics["ml"], counts[:, 0, 2].copy())
        old, bone = baseline[q]
        actual = validate_counts(verify, model.region, q, bone)
        check(abs(actual-metrics["ml"]) < 1.e-8, "volume_readback")
        metrics["actual_ml"] = float(actual-old) if spec["key"] != "zero" else 0.
        if spec["key"] == "zero" or spec["key"].startswith("h") and spec["z_mm"] == 0:
            check(all(metrics["sha"] == g["vi"][q][int(spec["dh_ml"])]
                      for g in model.grids.values()), "mismatch_VI")
        by_q[q] = metrics
    print(spec["key"], round(by_q[4096]["actual_ml"], 6), "ml", resources(), "MB", flush=True)
    return dict(spec=spec, by_q=by_q)


def build(anchor, blocks):
    start = perf_counter()
    cpu = process_time()
    root = PRIVATE / anchor
    root.mkdir(exist_ok=True, parents=True)
    check(psutil.virtual_memory().available > 5_000_000_000, "free_memory")
    check(p.sha(VI / "protocol.json") == PINS["protocol.json"], "protocol6")
    model = Motion(anchor, root)
    info = dict(anchor=anchor, status=p.STATUS, protocol=PINS, grids=model.grids,
                policies=p.POLICIES, geometry_sha=model.geometry_sha, serial=model.dll,
                generator=p.sha(HERE / "build7.py"), geometry7=p.sha(HERE / "geometry7.py"))
    baseline, completed, rejected = {}, {}, {}
    for block in blocks:
        steps = []
        for spec in states(block):
            key = spec["key"]
            if key not in completed:
                try:
                    completed[key] = evaluate(model, spec, root, baseline)
                except ValueError as exc:
                    if key == "zero" or str(exc) not in (
                            "outside_CT", "outside_VI_support", "possible_bone",
                            "possible_outside", "domain_conflict", "integration6"):
                        raise
                    rejected[key] = str(exc)
                    print(anchor, key, "REFUSED", str(exc), flush=True)
                    continue
            steps.append(completed[key])
        failed = {s["key"]: rejected[s["key"]] for s in states(block) if s["key"] in rejected}
        payload = dict(info, block=block, steps=steps, rejected=failed)
        d.write(root / (block + ".json"), p.encode(dict(payload=payload, sha=p.digest(payload))),
                replace=True)
        if not failed:
            for tag in model.grids:
                for q in p.POINTS:
                    prepare7(anchor, int(tag[1]), tag[3:], q, block)
        print(anchor, block, len(steps), "accepted", len(failed), "refused",
              round(perf_counter()-start, 2), "s", round(process_time()-cpu, 2), "CPU s",
              resources(), "MB peak", flush=True)
    return not rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=p.ANCHORS, nargs="+")
    parser.add_argument("--blocks", nargs="+", choices=BLOCKS, default=["z6"])
    args = parser.parse_args()
    passed = True
    with d.q.lock(PRIVATE), threadpool_limits(limits=1):
        for anchor in args.anchor:
            passed &= build(anchor, args.blocks)
    if not passed:
        raise SystemExit("rejected_geometry")


if __name__ == "__main__":
    main()
