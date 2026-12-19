"""Разбор контрольных проверок без повторного запуска решателя."""
import sys
from pathlib import Path
import numpy as np
from probe import FIELD, LEDGER, OUT, PILOTS, QUEUE, approved, make_driver, read


def metrics(x):
    assemble, cg, recover, qc, local = x[:, 6:11].mean(axis=0)
    old = assemble + cg + recover + qc
    new = assemble + cg + local
    return [assemble, cg, recover, qc, local, old, new, old/new, (recover+qc)/local]


def results(name):
    job = read(LEDGER/"queue.json", QUEUE)
    plan = read(FIELD/"plan.json", job["plan"])
    groups = {v["id"]: v for v in plan["groups"]}
    root = OUT/name
    if (root/"bench.m").read_text(encoding="utf-8") != make_driver():
        raise ValueError("driver changed")
    for i in PILOTS:
        unit = job["units"][i]
        for gid in sorted(unit["jobs"], key=lambda k: groups[k]["level"]):
            control = read(approved(i, gid, unit))
            expected = []
            for k, item in enumerate(control["jobs"], 1):
                req = read(Path(item["file"]), item["sha"])
                nj = [1, 2]
                for suffix in ("__native_VTRD", "__ellipsoid_VTRD", "__sphere_VT"):
                    candidates = [s for s, step in enumerate(req["steps"], 1) if step["key"].endswith(suffix)]
                    nj.extend(candidates[:1])
                expected += [(k, j, len(req["leads"])*2) for j in nj]
            lines = (root/gid/"trace.txt").read_text(errors="ignore").splitlines()
            start = [float(s.split()[1][:-1]) for s in lines if s.startswith("FACTORED ")]
            x = np.asarray([list(map(float, s.split()[1:])) for s in lines if s.startswith("CHECK ")])
            if (lines.count("DONE") != 1 or len(start) != 1 or x.shape != (len(expected), 16)
                    or not np.array_equal(x[:, :3], expected) or not np.isfinite(x).all()
                    or np.any(x[:, 6:11] <= 0.) or np.max(np.abs(x[:, 11:])) >= 1.e-7):
                raise ValueError("control failed or incomplete")
            yield unit["set_id"], groups[gid]["level"], start[0], x


def report(name):
    all_rows = []
    print("set mesh count setup_s assembly_s cg_s recover_s qc_s local_s before_s after_s ratio readout_ratio")
    for label, level, setup, x in results(name):
        all_rows.append(x)
        rows = x[x[:, 1] > 2]
        print(label, level, len(rows), setup, *[f"{v:.5f}" for v in metrics(rows)])
    x = np.vstack(all_rows)
    print("max errors full/local, saved, delta, residual_full, residual_local", x[:, 11:].max(axis=0))
    print("different iterations", np.sum(x[:, 4] != x[:, 5]))
    for label, mask in (("all", x[:, 1] > 0), ("variants", x[:, 1] > 2),
                        ("one", (x[:, 1] > 2) & (x[:, 2] == 2)),
                        ("three", (x[:, 1] > 2) & (x[:, 2] == 6))):
        rows = x[mask]
        print(label, len(rows), *[f"{v:.5f}" for v in metrics(rows)])


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isalnum():
        raise ValueError("run name")
    report(sys.argv[1])
