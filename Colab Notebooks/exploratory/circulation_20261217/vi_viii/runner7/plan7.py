"""СКТ3 / КР5.1. Приоритеты VII по принятому составу VI. Запуска и разрешений нет."""
import csv
from collections import Counter
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SHA = {
    "sets.csv": "bd85606aec076590ced18ae99caef08333c519b95a50a27561ff16ec65f55643",
    "readiness.csv": "de24c6854df5c31a5b65f9e3ca0573edfff8682afb16ea957c9bc4d22fc7d4b8",
    "batches.csv": "a342bca0cf268c4ad76a08ed96ef90a8c9f638fac9a3a2085f352c63e8716118",
    "controls.csv": "b6cb0524d990353ad33646a9f5e634423c5bf651f6db05ac27e59e914341a0df",
    "mesh_checks.csv": "85b4da1173ac66906846390af5d2c42244959ffaaa69204324c231039cdbbc96",
    "../gpt_review/robustness.csv": "49ab3d40017f85a6090dca0c62cf40f87d87e516bff6f4cc9c39b2855c35f0b5",
    "../sensitivity.csv": "a54dce71c5579239f604d63408ace150963f7fda94e6e953493c299e2f74f600",
}


def table(name):
    data = (BASE/name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SHA[name]:
        raise ValueError("version:" + name)
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def priorities():
    return {frozenset(r["setup"].split("_")[1:]): r["setup"] for r in
            table("../gpt_review/robustness.csv") if r["axes"] == "z"}


def plan7():
    """Каждый batch_id встречается один раз, включая отказы и особые контроли."""
    prior = priorities()
    status = {r["set_id"]: r for r in table("readiness.csv")}
    out = []
    for b in table("batches.csv") + table("controls.csv"):
        r = status[b["set_id"]]
        group = "all" if b["level"] == "1" else r["group_L2"]
        if b["role"] == "overlap":
            group = "lateral"
        person, leads = r["person"], r["leads"]
        ref = prior.get(frozenset(leads.split("+")), "")
        if r["geometry"] != "checked":
            rank = 9
        elif person == "U1" and leads == "T4+R100":
            rank = 0
        elif person == "U1" and leads == "A+T4+R200":
            rank = 1
        elif ref:
            rank = {"U1": 2, "U2": 3, "U3": 4}[person]
        else:
            rank = 5
        out.append(dict(b, person=person, leads=leads, priority=rank, group=group,
                        level=int(b["level"]), points=int(b["points"]), prior_leads=ref,
                        block="z6", geometry6=r["geometry"], reason=r["reason"],
                        status="hold" if rank == 9 else "needs_accepted_VI_and_motion7"))
    if len({r["batch_id"] for r in out}) != len(out):
        raise ValueError("duplicate_batch")
    return sorted(out, key=lambda x: (x["priority"], x["role"] != "main", x["set_id"],
                                      x["policy"] != "nearest", x["anchor"],
                                      -x["points"], -x["level"], x["batch_id"]))


def identify6(req):
    """Проверка состава, группы сетки и связи с сеансом без доступа к очереди."""
    names = [s for s in table("sets.csv") if s["person"] == req["subject"]
             and s["leads"].split("+") == req["leads"]
             and (s["record_id"] or None) == req["record_id"]]
    if len(names) != 1:
        raise ValueError("unknown_set")
    match = [r for r in table("mesh_checks.csv")
             if r["anchor"] == req["anchor"] and int(r["level"]) == req["level"]
             and int(r["points"]) == req["points"] and int(r["nodes"]) == req["nodes"]
             and all(r[k+"_sha"] == req["files"][k]["sha"] for k in ("mesh","parts","region"))]
    if len(match) != 1:
        raise ValueError("unknown_grid")
    passive = len(req["ports"]) - 4*len(req["leads"])
    choices = [b for b in plan7() if b["set_id"] == names[0]["set_id"]
               and all(b[k] == req[k] for k in ("level", "points", "anchor", "policy"))
               and b["group"] == match[0]["group"] and b["geometry6"] == "checked"
               and passive == (4 if b["role"] == "passive" else 0)]
    if len(choices) != 1:
        raise ValueError("unavailable_batch")
    return choices[0]


def save(name, rows):
    with (HERE/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary():
    counts = Counter((b["priority"], b["person"], b["role"], b["geometry6"]) for b in plan7())
    return [dict(priority=i, person=u, role=r, geometry6=g, batches=n, z6_states=15*n if i != 9 else "")
            for (i,u,r,g), n in sorted(counts.items())]


if __name__ == "__main__":
    save("plan.csv", summary())
    for name in sorted(priorities().values()):
        matches = {b["set_id"] for b in plan7() if b["person"] == "U1"
                   and b["prior_leads"] == name and b["geometry6"] == "checked"}
        print(name, len(matches))
