"""Независимая арифметическая сверка обоих дополнительных наборов У1."""
import csv
from math import fsum

from xy7 import prepare_xy7, ROOT
from extended7 import load_extended7, ANCHORS
from api7 import HERE, PRIVATE, p, prepare7, check, np, loadmat
from threadpoolctl import threadpool_limits


def measure(packet):
    vol = loadmat(packet["region"]["path"])["volume"].ravel()
    q = packet["points"]
    for row in packet["steps"]:
        counts = loadmat(row["path"])["counts"]
        ml = fsum(vol*counts[:, 0, 3])/q
        yield row, counts, ml


def compare(anchor, q):
    detail = p.read(ROOT / anchor / "small.json")["payload"]["steps"]
    old_xy = p.read(PRIVATE / anchor / "xy.json")["payload"]
    pairs = [prepare_xy7(anchor, level, "all", q, scale_mm=.25) for level in (1, 2)]
    wide = [load_extended7(anchor, level, "all", q) for level in (1, 2)]
    for packets in (pairs, wide):
        one, two = packets
        check(one["steps"] == two["steps"] and
              one["region"]["sha"] == two["region"]["sha"], "grid_check")
    original = loadmat(pairs[0]["region"]["path"])
    extended = loadmat(wide[0]["region"]["path"])
    n = len(original["elem"])
    for k in ("elem", "original", "parent", "volume"):
        prior, new = original[k], extended[k]
        check(np.array_equal(prior.ravel(), new.ravel()[:prior.size]), "changed_prefix")
    check(np.unique(extended["parent"]).size == extended["parent"].size, "repeat_parent")
    for level in (1, 2):
        vi = prepare7(anchor, level, "all", q, "z6")
        check(vi["region"]["sha"] == pairs[level-1]["region"]["sha"] and
              vi["steps"][0]["sha"] == pairs[level-1]["steps"][0]["sha"], "small_baseline")
    reference = {s["spec"]["key"]: s for s in old_xy["steps"]}
    previous = {}
    for step, counts, ml in measure(wide[0]):
        k = step["key"]
        if k in reference:
            ctrl = reference[k]["by_q"][str(q)]
            file = PRIVATE / anchor / f"{k}_{q}.mat"
            check(p.sha(file) == ctrl["sha"] and
                  np.array_equal(loadmat(file)["counts"], counts[:n]), "full_prefix")
            check(abs(ml-ctrl["ml"]) < 1.e-8, "common_volume")
            previous[step["x_mm"], step["y_mm"]] = (ctrl["sha"], counts[:n])
        if k == "zero":
            extra = counts[n:]/q-extended["original"][n:, None, :]
            print(anchor, q, "extra_baseline_fraction", float(abs(extra).max()))
    for i, (s, counts, ml) in enumerate(measure(pairs[0])):
        x, y = s["x_mm"], s["y_mm"]
        error = np.array(detail[i]["by_q"][str(q)]["center_error"])
        if i == 0:
            baseline, origin = ml, error
        drift = error - origin
        check(abs(ml-baseline-s["actual_ml"]) < 1.e-8, "small_volume")
        shared = (x, y) in previous
        if shared:
            sha, arr = previous[x, y]
            check(sha == s["sha"] and np.array_equal(arr, counts), "common_half")
        check(shared == (max(abs(x), abs(y)) != .25), "shared_count")
        yield dict(anchor=anchor, points=q, key=s["key"], scale_mm=.25, x_mm=x, y_mm=y,
                   actual_x_mm=x+drift[0], actual_y_mm=y+drift[1], max_error_mm=max(abs(drift)),
                   volume_ml=ml, actual_ml=ml-baseline, shared_sha=int(shared))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        table = [s for anchor in ANCHORS for q in p.POINTS for s in compare(anchor, q)]
        with (HERE / "small.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        for q in p.POINTS:
            by = [s for s in table if s["points"] == q]
            print(q, len(by), max(abs(s["actual_ml"]) for s in by), max(s["max_error_mm"] for s in by))
