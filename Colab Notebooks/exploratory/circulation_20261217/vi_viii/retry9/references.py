"""Опорные отклики IX из пересчёта VI и VII. Только чтение."""
import json
import sys
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from check7r import catalog as c, field
from check7r.catalog import require
from inverse9 import evaluate, phases, source as src
from runner7 import adapter7, contrast7
from size import kernel

ROOT = BASE/"electric/retry18/private"
PLAN = "50436dc48ea06a1cb022cbb9496024dddc987c79154624573a03528e97b31b8a"
COMPLETE = "445997bef2fa5ebf35cfeb1f4e8f19a4251dbc5cbd9afe39f383e6e8350c8c10"
BLOCKS = {"z6", "xy", "rot", "deform"}


def manifest(folder, receipt, name):
    """Архив и рабочие файлы сверяем с одной описью, без распаковки."""
    require(receipt["local"] == name and receipt["stored"] is True
            and receipt["storage_sha"] == receipt["sha256"], "archive_receipt")
    with ZipFile(src.checked(folder/name, receipt["sha256"])) as archive:
        hashes = json.loads(archive.read("SHA256.json"), object_pairs_hook=c.unique)
        require(len(archive.namelist()) == receipt["files"] == len(hashes)+1
                and set(archive.namelist()) == set(hashes) | {"SHA256.json"}, "archive_scope")
    return hashes


def check_protocol(protocol):
    require(protocol["device"] == "Scorpion" and protocol["frequency_hz"] == 100000
            and c.number(protocol["observation_tolerance_mohm"]) == evaluate.TAU == 1., "tolerance")


def inventory(parents):
    from weekend.parents import verify_retry
    done, _ = c.read(ROOT/"complete.json", COMPLETE)
    require(done["pending6"] == done["pending7"] == 0, "unfinished_retry")
    hashes = manifest(ROOT, done["archive"], "VI_VII_20261218_"+PLAN[:12]+".zip")
    plan, _ = c.read(ROOT/"plan.json", PLAN)
    require(hashes["plan.json"] == PLAN and plan["VI"] == src.VI and plan["VII"] == src.VII,
            "retry_plan")
    home = phases.original_home()
    original = home/"full"/src.VI
    p6 = src.read(original/"plan.json", src.VI)
    summary = src.read(original/"summary.json", src.SUM6)
    require(summary["scope"] == p6["scope"] == home.name, "vi_scope")
    permits = src.read(home/"scope.json", summary["scope"])["permits"]
    proof = src.read(home/"verified.json", p6["inventory"])["packets"]
    keys = [k for group in plan["groups"].values() for k in group]
    require(len(keys) == len(set(keys)) == done["VI"] and set(keys) == set(summary["held"]),
            "retry_held")
    wanted = {k for k in keys if k[:2] in ("U1", "U2")}
    require(wanted == set(parents) and len(wanted) == 304, "retry_selection")
    protocol = src.read(BASE/"protocol.json", src.PROTOCOL)
    check_protocol(protocol)
    setups = c.table(BASE/"sets.csv", protocol["digests"]["sets.csv"], lambda r: r["set_id"])
    src.checked(BASE/"links.csv", protocol["digests"]["links.csv"])
    src.checked(BASE.parent/"records.csv", protocol["source"]["records.csv"])
    answers, checks = {}, {}
    for name, ks in plan["groups"].items():
        if not wanted.intersection(ks):
            continue
        def job(suffix):
            rel = "jobs/"+name+suffix+".json"
            return c.read(ROOT/rel, hashes[rel])[0]
        six = job("")
        require(verify_retry(name, ks, six) == set(ks) <= wanted, "retry_not_accepted")
        for r in six["checks"]:
            checks[r["first"], r["second"]] = r
        for level in (1, 2):
            seven = job("_v7_"+str(level))
            require(seven["stage"] == level and seven["key"] == six["key"]
                    and seven["name"] == six["name"] and set(seven["answers"]) ==
                    {k for k in ks if parents[k]["level"] == level}, "retry_level")
            for k, blocks in seven["answers"].items():
                require(set(blocks) == BLOCKS and parents[k]["accepted_sha"] == six["answers"][k]
                        == hashes[f"six/{k}/accepted.json"] and all(
                            h == hashes[f"seven/{k}/{b}/accepted.json"] for b, h in blocks.items()),
                        "retry_receipts")
                answers[k] = blocks["z6"]
    require(answers.keys() == parents.keys() and len(checks) == len(parents), "retry_jobs")
    return dict(hashes=hashes, files=plan["files"], answers=answers, checks=checks,
                home=home, permits=permits, proof=proof, setups=setups)


def origin(p, book):
    k = p["batch_id"]
    d = ROOT/"six"/k
    require(p["source"] == "retry" and Path(p["folder"]).resolve() == d.resolve()
            and p["request_sha"] == book["hashes"][f"six/{k}/request.json"], "retry_folder")
    grant = book["permits"][k]
    require(grant["batch_id"] == k and grant["scope"] == "VI"
            and all(grant[f] is True for f in ("shown", "approved", "release"))
            and grant["leads"] == p["leads"] and grant["record"] == p["record_id"], "permit")
    vi = field.parent_files(p)
    q, rh, _ = vi
    previous = book["proof"][k]["input"]
    old, _ = c.read(book["home"]/k/"request.json", previous)
    require(q.keys() == old.keys() and q["id"] != old["id"]
            and all(q[t] == old[t] for t in old.keys()-{"nodes", "files", "id"}), "changed_parent")
    a, _ = c.read(d/"accepted.json", p["accepted_sha"])
    r, _ = c.read(d/"response.json", book["hashes"][f"six/{k}/response.json"])
    steps, sh = c.read(d/"steps.json", book["hashes"][f"six/{k}/steps.json"])
    require(a["steps"] == sh and rh == a["response"] == book["hashes"][f"six/{k}/response.json"]
            and [s["step_ml"] for s in steps] == q["steps"] and not any(s["reasons"] for s in steps)
            and kernel.decode(q, r) == a["rows"], "vi_steps")
    quality(r, a, book["files"]["batch6.m"], len(p["leads"]))
    return vi, r, a["rows"], {x["step_ml"]: x["realized_ml"] for x in steps}, old["id"]


def quality(response, receipt, driver, n):
    require(response["group_sha"] == driver and response["shared"] is True, "driver")
    for row in response["rows"]:
        field.matrix(row, 2*n)
    for k, name in (("residual", "system_relative_residual"), ("reciprocity", "reciprocity_ohm")):
        require(receipt[k] == max(x["qc"][name] for x in response["rows"]), "quality_max")


def check_steps(q6, volumes, q7):
    field.match(q7, q6, ("ports", "nodes", "geometry"), "parent_geometry")
    field.match(q7["files"], q6["files"], ("mesh", "parts", "pads", "region"), "mesh")
    shared = set()
    for i, step in enumerate(q7["steps"]):
        h, z = step["dh_ml"], step["z_mm"]
        require(step["shared6"] is (z == 0) and all(step[t] == 0 for t in
                ("x_mm", "y_mm", "rx_rad", "ry_rad", "rz_rad", "log_strain")), "z6_axis")
        c.close(step["volume_ml"]-volumes[0], step["actual_ml"], "actual_ml")
        if z == 0:
            shared.add(h)
            c.close(step["volume_ml"], volumes[h], "shared_volume")
            j = q6["steps"].index(h)
            require(q7["files"][f"step{i}"]["sha"] == q6["files"][f"step{j}"]["sha"], "shared_sha")
    require(shared == set(src.H), "shared_steps")


def packet(p, book):
    k = p["batch_id"]
    vi, r6, rows6, volumes, old_id = origin(p, book)
    q6, rh, _ = vi
    folder = ROOT/"seven"/k/"z6"
    def archived(name):
        return c.read(folder/name, book["hashes"][f"seven/{k}/z6/{name}"])
    q, qh = archived("request.json")
    r, digest = archived("response.json")
    a, ah = archived("accepted.json")
    field.protocol(q, p)
    field.match(q, p, field.LINK, "z6_binding")
    require(q["group"] == book["permits"][k]["group"] and a["batch"] == k
            and q["block"] == a["block"] == "z6" and a["parent"] == rh
            and q["input6_sha"] == p["request_sha"] and a["input"] == qh
            and digest == a["response"] and ah == book["answers"][k], "z6_receipt")
    transfer, th = c.read(ROOT/"six"/k/"transfer.json", book["hashes"][f"six/{k}/transfer.json"])
    rem = q["remesh7"]
    field.match(rem, transfer, ("area_error", "centre_error", "region"), "transfer")
    require(0 <= transfer["area_error"] < 1e-4 and 0 <= transfer["centre_error"] < 1e-5
            and rem["verified"] == th and rem["corrected_id"] == q6["id"]
            and rem["corrected_sha"] == p["request_sha"] and rem["original_id"] == old_id
            and rem["original_sha"] == book["proof"][k]["input"]
            and rem["code"] == book["files"]["queue18.py"]
            and rem["program"] == book["files"]["adapter7.py"], "remesh")
    check_steps(q6, volumes, q)
    quality(r, a, book["files"]["batch7.m"], len(p["leads"]))
    common = adapter7.compare6(q6, r6, q, r)
    require(len(common) == 3 and a["max_common"] == max(t["max_error_ohm"] for t in common)
            and 0 <= a["max_common"] < field.EPS, "common")
    rows7 = adapter7.decode7(q, r)
    channels, gaps = contrast7.contrast7(rows7, evaluate.TAU)
    require((rows7, channels, gaps) == (a["rows"], a["channels"], a["gaps"]), "z6_replay")
    leads = tuple(p["leads"])
    values, actual = src.grid(channels, leads)
    for row in rows6:
        if row["step_ml"] in src.H:
            c.close(values[row["lead"]][row["step_ml"], 0], row["dz_mohm"], "common_dz")
    meta = {f: str(p[f]) for f in field.LINK}
    meta.update(source="retry", setup=book["setups"][p["set_id"]]["role"],
                request_sha=p["request_sha"], z6_sha=qh, accepted7_sha=ah,
                record_id=p["record_id"] or "", group=q["group"])
    model = src.Packet(meta, leads, values, actual, {})
    return model, vi, q, rows6, rows7
