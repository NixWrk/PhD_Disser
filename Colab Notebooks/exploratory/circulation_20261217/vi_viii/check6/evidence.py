"""СКТ3. Независимое чтение манифестов VI. Без импорта программ очереди."""
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
VI = HERE.parent
EXP = VI.parents[1]
ROOT = EXP.parents[1]
NESTED = VI / "private/nested"
RUNS = VI / "electric/private/runs"
CORE = ROOT / "MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m"
CORE_SHA = "3ec838f002014fd8f813d40c4ddeaec85f724c391d08354d1ba36b01c47d43b4"
V_TABLE = EXP / "critical_review_20261217/two_sided.csv"
V_SHA = "605d96a09da396a0a268032a80c4b5c3a0a17f8e46880a465a62b2c284920e09"
FIELD = "91ea3713aa10fb51abb73d933a989e8cd05757e341e481e8bcb5a54ce6fe4a26"
HISTORY = EXP / "hidden_ct_20261215/inverse_series/electric/private/runs" / FIELD
STATUS = "exploratory_hypothesis_not_validated"
STEPS = (0, -3, 3, -6, 6, -12, 12, -24, 24)
RULE = {"soft": 1, "nearest": 2}
RHO = [2.763585998155971] * 5 + [
    9.315252924705511, 48.09767352557847, 4.648809057547718, 23.040605218284004]
ANCHORS = {"U1_R1": [0, 14, 822], "U1_R2": [9, 1, 787],
           "U2_R1": [0, 23, 491], "U2_R2": [8, 3, 1159], "U3_static": [None] * 3}
PAIR = "U1_M_T4_R100"
TRIPLE = "U1_M_A_T4_R200"
ARMS = "U2_S_A"
CHEST = "U2_P_2026-10-05_unspecified_014"
SIDE = "U3_P_2026-10-22_unmarked_007"
V_CASES = {(PAIR, "U1_R1", "nearest"): "U1_T4_R100",
           (TRIPLE, "U1_R2", "soft"): "U1_A_T4_R200"}
PILOTS = (
    PAIR + "_R1_L2_nearest_Q4096", TRIPLE + "_R2_L2_soft_Q4096",
    ARMS + "_R1_L2_nearest_Q4096", ARMS + "_R1_L2_nearest_Q4096_overlap",
    SIDE + "_static_L2_nearest_Q4096", SIDE + "_static_L2_nearest_Q4096_passive",
    PAIR + "_R1_L1_nearest_Q4096", PAIR + "_R1_L2_nearest_Q1024",
    TRIPLE + "_R2_L1_soft_Q4096", CHEST + "_R1_L2_nearest_Q4096",
    SIDE + "_static_L1_nearest_Q4096")
PINS = {
    "protocol.json": "5d4d30b4f11eb8dded71ff652643d67cd09bf01da1da1e036e4c298945bfd73b",
    "controls.csv": "b6cb0524d990353ad33646a9f5e634423c5bf651f6db05ac27e59e914341a0df",
    "mesh_checks.csv": "85b4da1173ac66906846390af5d2c42244959ffaaa69204324c231039cdbbc96",
    "readiness.csv": "de24c6854df5c31a5b65f9e3ca0573edfff8682afb16ea957c9bc4d22fc7d4b8",
    "size/anchors6.csv": "2d56b4f06a413f44434a50a642be81d8e89649d6f329c7122bf359abbffce874",
    "size/size6.m": "b23da74034676244ff26a4150cfb519e1f0ae155b219a6e3ab8f1c6c0b8df827",
    "size/kernel.py": "7c9a589ffa7987c2224ae77e2086a584f0740854a8f5daa1a8b30a3da7cdad56",
    "queue6.py": "641398fa7334e696663a5a4d07ae667fe444444955d02859c7a9a8b573b9f2e4",
    "contacts12/status.csv": "95b40782a0fba42ac86d25114bb815bb1acc56162f747c9198b9fc2575ed1585",
    "contacts3/status.csv": "0964de7f066f0d4f2ded4bfe58c99562a9a8c8f25275e391f1c52ca6cb3907e2",
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    s = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256((s + "\n").encode()).hexdigest()


def unique(items):
    result = dict(items)
    require(len(items) == len(result), "повтор ключа JSON")
    return result


def read(path, expected=None):
    data = path.read_bytes()
    if expected:
        require(hashlib.sha256(data).hexdigest() == expected, "версия JSON")
    return json.loads(data, object_pairs_hook=unique)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_out(path, data):
    if not data:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def historical(case, rr, policy, expected):
    plan = read(HISTORY / "plan.json", FIELD)
    require(plan["rho"] == RHO and plan["edges"] == ["bound_active", ["heart"]], "ρ V")
    task, = [t for t in plan["tasks"] if t["case"] == case and t["rr"] == rr and t["level"] == 2
             and t["policy"] == policy and t["tests"]]
    directory = HISTORY / task["id"]
    receipt = read(directory / "accepted.json")
    require(receipt["version"] == FIELD and receipt["id"] == task["id"], "принятый ответ V")
    attempt = directory / receipt["payload"]["attempt"]
    answer = read(attempt / "response.json", receipt["payload"]["sha"])
    req = read(attempt / "input.json", answer["input_sha"])
    require(req["id"] == answer["id"] == task["id"] and req["version"] == answer["version"] == FIELD
            and req["kernel"] == CORE_SHA and req["variant"] == "fresh" and req["tests"] == task["tests"]
            and all(req[k] == expected[k] for k in ("column", "leads", "rho", "frequency", "device", "level", "subject")),
            "условия V")
    return plan, req, answer


def expected_ports(count, passive=False):
    a = [[0] * (2 * count) for _ in range(4 * count + 4 * int(passive))]
    for j in range(count):
        for i, (ix, sign) in enumerate(((0, 1), (1, 1), (1, -1), (0, -1))):
            a[j * 4 + i][j * 2 + ix] = sign
    return a


def inventory():
    for name, h in PINS.items():
        require(sha(VI / name) == h, "версия " + name)
    protocol = read(VI / "protocol.json")
    require(protocol["anchors"] == ANCHORS and protocol["steps_ml"] == list(STEPS)
            and protocol["stage"] == "VI" and protocol["frequency_hz"] == 100000
            and protocol["device"] == "Scorpion" and protocol["observation_tolerance_mohm"] == 1,
            "протокол")
    for name, h in protocol["digests"].items():
        require(sha(VI / name) == h, "версия плана")
    for name, h in protocol["source"].items():
        raw = (VI.parent / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == h, "исходный перечень")
    sets = {r["set_id"]: r for r in rows(VI / "sets.csv")}
    status = {(r["person"], r["lead"]): r["status"] for d in ("contacts12", "contacts3")
              for r in rows(VI / d / "status.csv")}
    records = {"/".join((r["person"], r["date"], r["posture"] or "unmarked", r["record"])): r
               for r in rows(VI.parent / "records.csv")}
    ready = {r["set_id"]: r for r in rows(VI / "readiness.csv")}
    require(len(sets) == 144 and len(status) == 78 and len(records) == 58, "состав")
    for key, s in sets.items():
        leads = s["leads"].split("+")
        p = ready[key]
        evidence = [status[s["person"], a] for a in leads]
        allowed = set(evidence) <= {"prior", "proposal"} and s["role"] != "pair_pending"
        require(allowed == (p["geometry"] == "checked") and p["evidence"] == "+".join(evidence)
                and p["leads"] == s["leads"] and p["person"] == s["person"], "исключения")
        if s["record_id"]:
            r = records[s["record_id"]]
            require(s["person"] == r["person"] and leads == [r["BEI1"].rstrip("?"), r["BEI2"]]
                    and ("?" not in r["BEI1"] + r["BEI2"] or not allowed), "каналы записи")
        else:
            require(s["role"] in ("single", "model_only"), "источник пары")
    batches = {}
    for b in rows(VI / "batches.csv") + rows(VI / "controls.csv"):
        key = b["set_id"]
        if ready[key]["geometry"] != "checked":
            continue
        b["level"], b["points"] = int(b["level"]), int(b["points"])
        n = b["batch_id"]
        require(n not in batches and b["anchor"].startswith(sets[key]["person"] + "_")
                and b["anchor"] in ANCHORS and b["policy"] in RULE
                and b["level"] in (1, 2) and b["points"] in (1024, 4096), "пакет")
        require((b["role"] != "passive" or key == SIDE)
                and (b["role"] != "overlap" or (key == ARMS and b["level"] == 2)), "вариант")
        batches[n] = b
    require(len(batches) == 1728 and set(PILOTS) <= batches.keys(), "охват")
    return protocol, sets, ready, batches


class Evidence:
    def __init__(self):
        protocol, self.sets, self.ready, self.batches = inventory()
        self.plan = read(VI / "private/checked.json")
        self.tickets = self.plan["tickets"]
        require(self.plan["design"] == digest(protocol) and self.plan["driver"] == PINS["size/size6.m"]
                and self.plan["kernel"] == PINS["size/kernel.py"] and sha(CORE) == CORE_SHA
                and self.plan["adapter"] == PINS["queue6.py"] and self.tickets.keys() == self.batches.keys(),
                "реестр подготовки")
        self.meshes = {(r["anchor"], r["group"], int(r["level"]), int(r["points"])): r
                       for r in rows(VI / "mesh_checks.csv")}
        self.sources = {r["anchor"]: r["geometry_sha256"] for r in rows(VI / "size/anchors6.csv")}

    @lru_cache(maxsize=32)
    def grid(self, anchor, group, level, points):
        folder = NESTED / f"{anchor[:2]}_{group}_L{level}"
        public = self.meshes[anchor, group, level, points]
        parts = read(folder / "parts.json")
        require(parts["mesh_sha"] == public["mesh_sha"] and parts["parts_sha"] == public["parts_sha"]
                and parts["nodes"] == int(public["nodes"]) and parts["ready"] is True
                and parts["subject"] == anchor[:2] and parts["level"] == level
                and parts["variant"] == "fresh" and parts["builder"] == sha(VI / "materials6.py")
                and parts["remap_program"] == sha(VI / "remap6.py"), "паспорт сетки")
        k = parts["keys"][anchor]
        remap = read(folder / anchor / k / "remap.json", parts["supports"][anchor])
        tag = remap["identity"]
        require(digest(tag) == k and tag["anchor"] == anchor and tag["mesh"] == parts["mesh_sha"]
                and tag["geometry"] == self.sources[anchor] and tag["program"] == parts["remap_program"]
                and remap["region_sha"] == public["region_sha"], "перенос геометрии")
        source = VI / "size/private" / anchor / tag["key"]
        original = read(source / "geometry.json", self.sources[anchor])
        require(original["key"] == digest(original["info"]) == tag["key"]
                and original["info"]["static"]["mesh"] == parts["parent_sha"]
                and original["info"]["static"]["fractions"] == parts["source"]
                and original["region_sha"] == tag["baseline"], "исходная опора")
        local = folder / anchor / k if remap["split"] else source
        require(Path(remap["folder"]) == local, "область")
        files = {f: {"path": str(folder / (f + ".mat")), "sha": parts[f + "_sha"]}
                 for f in ("mesh", "parts")}
        files["region"] = dict(path=str(local / "region.mat"), sha=remap["region_sha"])
        steps = []
        for j, (h, spec) in enumerate(zip(STEPS, remap["steps"], strict=True)):
            q, = [x for x in spec["integrations"] if x["points"] == points]
            require(h == spec["step_ml"] and not spec["reasons"] and q["outside"] == q["bone"] == 0
                    and max(spec["exact_ml"][2], spec["exact_ml"][5]) <= 1e-9
                    and abs(q["ml"] - spec["target_ml"]) < 2 and 0 <= q["drift_mm"] < .5,
                    "геометрия шага")
            files["step" + str(j)] = dict(path=str(local / q["file"]), sha=q["sha"])
            steps.append(dict(step_ml=h, realized_ml=q["ml"], target_ml=spec["target_ml"], reasons=[]))
        return folder, parts, files, steps, tag["key"], sha(folder / "parts.json")

    @lru_cache(maxsize=8)
    def pads(self, folder):
        report = read(folder / "pads/report.json")
        require(report["program"] == sha(VI / "pack6.py"), "программа площадок")
        if folder.name.startswith("U3_"):
            extra = read(folder / "pads/passive.json")
            require(extra["source"] == report["sets"][SIDE]["sha"] and extra["passive"] == 4
                    and extra["program"] == sha(VI / "passive6.py"), "пассивные площадки")
            report["sets"][SIDE + "_passive"] = extra
        return report["sets"]

    def expected(self, batch_id):
        b = self.batches[batch_id]
        a, level, points = b["anchor"], b["level"], b["points"]
        s = self.sets[b["set_id"]]
        group = "all" if level == 1 else self.ready[b["set_id"]]["group_L2"]
        if b["role"] == "overlap":
            group = "lateral"
        passive = b["role"] == "passive"
        use = b["set_id"] + ("_passive" if passive else "")
        folder, parts, common, steps, key, fingerprint = self.grid(a, group, level, points)
        pad = self.pads(folder)[use]
        ticket = self.tickets[batch_id]
        require(ticket == dict(batch=b, group=group, placement=use, program=self.plan["design"],
                               parts=fingerprint, pad=digest(pad)), "связь с реестром")
        leads = s["leads"].split("+")
        ports = expected_ports(len(leads), passive)
        require(pad["verified"] is True and pad["subject"] == a[:2] and pad["level"] == level
                and pad["mesh_sha"] == parts["mesh_sha"] and pad["ports"] == ports
                and pad["leads"] == leads and pad["record_id"] == (s["record_id"] or None)
                and pad["device"] == "Scorpion" and pad["frequency"] == 100000, "подключение")
        files = dict(common, pads=dict(path=pad["path"], sha=pad["sha"]))
        r = dict(anchor=a, subject=a[:2], level=level, policy=b["policy"], points=points,
                 column=RULE[b["policy"]], device="Scorpion", frequency=100000, study="VI",
                 status=STATUS, record_id=pad["record_id"], nodes=parts["nodes"], leads=leads,
                 ports=ports, rho=RHO, files=files, steps=list(STEPS), geometry=key, root=str(ROOT),
                 confirmed=True, kernel=CORE_SHA, driver=self.plan["driver"], adapter=self.plan["kernel"])
        r["id"] = digest(r)
        return r, steps
