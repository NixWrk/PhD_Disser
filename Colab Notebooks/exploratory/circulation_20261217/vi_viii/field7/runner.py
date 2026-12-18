"""СКТ3.5. Подготовка без решения или возобновление одной явно допущенной выдачи."""
# ruff: noqa: E402
# Ограничения на вычислительные потоки задаются до импорта численных библиотек.
import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PRIVATE = HERE / "private"
REAL7 = BASE / "real7/private"
NAMES = {"real": "parents.json", "final": "final.json", "preview": "preview.json"}
BASE_RECEIPT = "7f10180739ee9815d4f980ce607d422b0489ddf98dc164dd08716e20edf120e5"
MASK_CODE = ("states", "Envelope", "base_data", "support", "actual_cells", "verify_grids",
             "setup", "library", "integral", "classify", "Sampling", "integrate", "compute")
sys.dont_write_bytecode = True
sys.path[:0] = [str(BASE), str(BASE / "electric")]
for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import psutil
from scipy.io import loadmat
from size import kernel as k, protocol6 as p
from runner7 import adapter7 as a
from size.protocol6 import check, digest, encode, read, sha
from weekend import parents as vi

TOL = a.QC_EPS
GROUPS = ("real", "approx")
TABLES = {
    "frames": "3dd6e4177001ef878ea7194c7aa7063d099bca3198f13d870627f85d01f9837a",
    "screen": "02711527c58f0d2cf195830833242bc4168cc5e727e14f4f4cfeed695752072d",
    "transitions": "2b2731f76bda284f6e6c3d37aff47ec2e65d52b40942b640f9d408c07a3a282c",
}
SOURCE7 = "3656d4f97d4b1867d08a8fc56c0313500dffe9e44373b67e6b7410f2e93ced56"
PINS = {
    "motion7/api7.py": "cce65e7a67ad4d8c28a08592b549a0d39ec2451cb7dea6b32d11074f44b05e52",
    "runner7/adapter7.py": "4d43479d7948e1fa90721d850d4271d4a7e462c110c911563f92eebfe7004f74",
    "runner7/driver7.m": "f7a55916d139c6e7b4ed9fd9585536efc30bec95bacb659e71750fbd823f7a24",
    "size/inputs6.py": "f89c68be1f093297e74cea718ad45f35ae4953004740bd91a057940073542cfc",
    "size/protocol6.py": "fe74c82c3d2456f53b800179fa0d5c8fcddd5727e291b4ce4123b75cf4dcb1cd",
    "size/kernel.py": "7c9a589ffa7987c2224ae77e2086a584f0740854a8f5daa1a8b30a3da7cdad56",
    "electric/group7.py": "86fab6e4d4368a3c001ede0643ea4e4d66a097683adbffa2cc13d886dcc9edb7",
}
META = ("batch_id", "set_id", "role", "subject", "anchor", "policy", "level", "points", "source")
STEP = ("key", "pair", "variant", "pct", "index", "actual_ml", "target_ml")
ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError, AssertionError)


def h(data):
    return hashlib.sha256(data).hexdigest()


def mask_stamp(raw):
    """Воспроизводим real7.source_stamp без исполнения архивного кода."""
    src = raw.decode("utf-8-sig").replace("\r\n", "\n")
    lines = src.splitlines(keepends=True)
    methods = {}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in MASK_CODE:
            check(node.name not in methods, "duplicate_method")
            first = min([node.lineno] + [v.lineno for v in node.decorator_list])
            methods[node.name] = "".join(lines[first-1:node.end_lineno])
    check(len(methods) == len(MASK_CODE), "missing_method")
    return h("".join(methods[key] for key in MASK_CODE).encode())


def verify_methods(note):
    program = note["program"]
    check(re.fullmatch("[0-9a-f]{64}", program), "real7_program")
    current = (BASE / "real7/prepare.py").read_bytes()
    path = REAL7 / "versions" / (program + ".py")
    archived = path.read_bytes() if path.exists() or h(current) != program else current
    check(h(archived) == program and mask_stamp(archived) == note["methods"] == mask_stamp(current),
          "real7_methods")


def snapshot(path, expected=None):
    raw = Path(path).read_bytes()
    check(expected is None or h(raw) == expected, "changed_json")
    return json.loads(raw), h(raw)


def write_once(path, value):
    """Публикуем готовый файл без замены прежнего, в том числе при гонке."""
    check(path.resolve().is_relative_to(PRIVATE.resolve()) and PRIVATE.resolve().parent == HERE,
          "output_scope")
    raw = value if isinstance(value, bytes) else encode(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_name(uuid.uuid4().hex + ".tmp")
        try:
            with tmp.open("xb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
        finally:
            tmp.unlink(missing_ok=True)
    check(path.read_bytes() == raw, "immutable_output")


def driver():
    """Берём генератор VII. Не меняем сборку CEM, факторизацию, итерации и проверки."""
    check(all(sha(BASE / f) == stamp for f, stamp in PINS.items()) and
          sha(p.CORE) == p.CORE_SHA, "core_version")
    import group7
    raw = group7.source7()
    check(h(raw) == SOURCE7, "group7_version")
    src = raw.decode()
    edits = [
        ("maxNumCompThreads(4);", "maxNumCompThreads(1);"),
        ("assert(strcmp(state.version,'VII.group.1'));",
         "assert(strcmp(state.version,'field7.1') && state.authorized);"),
        ("cache=containers.Map", """assert(strcmp(trkg4_file_sha256(state.plan),state.approved_sha));
cache=containers.Map"""),
        ('["U1","U2","U3"]', '["U1","U2"]'),
        ("'ports','leads','record_id','rho'", "'ports','leads','record_id','rho','anchor','domain','group','set_id'"),
        ('["z6","xy","rot","deform"]', '["real","approx"]'),
        ("p.steps(1).dh_ml==0 && p.steps(1).z_mm==0", "p.steps(1).volume_ml>0"),
        ("assert(isequal(bone,fractions(:,3)));", """assert(isequal(bone,fractions(:,3)));
        if j==1 && strcmp(p.domain,'expanded')
            assert(strcmp(p.steps(j).key,'VI_control') && p.steps(2).zero);
            assert(strcmp(f.sha,p.files.step1.sha));
            added=(p.base_cells+1):size(fractions,1);
            if p.points==4096,assert(isequal(fractions(added,:),region.original(added,:)));end
            fractions(added,:)=region.original(added,:);
        end"""),
        ("old{counter}=D;", "slot=1+mod(counter-1,16); old{slot}=D;"),
        ("solutions{counter}=", "solutions{slot}="),
        ("found=counter;", "found=slot;"),
    ]
    for old, new in edits:
        check(src.count(old) == 1, "driver_fragment")
        src = src.replace(old, new)
    return src.encode()


def inventory():
    """Допустимые фазы, соседние переходы и геометрические отказы из transitions7."""
    data = {}
    for name, stamp in TABLES.items():
        path = BASE / "transitions7" / (name + ".csv")
        check(sha(path) == stamp, "table_version")
        data[name] = vi.rows(path)
    states = defaultdict(dict)
    frames, targets = {}, {}
    for x in data["frames"]:
        anchor = x["subject"] + "_R" + x["rr"]
        pct, index = int(x["pct"]), int(x["index"])
        frames[anchor, pct] = index
        targets[anchor, pct] = float(x["H_ml"])
        states[anchor, "real"][f"{anchor}_{pct}"] = (pct, index, None, "native", x["native_screen"],
                                                     targets[anchor, pct])
    screen = {x["pair"]: x for x in data["screen"]}
    for x in data["transitions"]:
        if int(x["steps"]) != 1:
            continue
        anchor = x["subject"] + "_R" + x["rr"]
        pair, pct = x["pair"], int(x["stop"])
        for variant, status in screen[pair].items():
            if variant not in ("pair", "status"):
                states[anchor, "approx"][pair + "__" + variant] = (
                    pct, frames[anchor, pct], pair, variant, status,
                    targets[anchor, pct if "V" in variant.split("_")[1] else int(x["start"])])
    return states


def grid_id(g):
    return (g["anchor"], g["level"], g["points"], g["mesh_sha"],
            g.get("base_region_sha", g["region"]["sha"]), g["zero_sha"])


def validate_keys(g, expected, preview=False):
    check(g["status"] == p.STATUS and g["group"] in GROUPS and not g.get("reasons")
          and g["subject"] in ("U1", "U2") and type(g["rr"]) is int
          and g["anchor"] == f'{g["subject"]}_R{g["rr"]}' and g["anchor"] in p.ANCHORS,
          "cycle")
    seen = set()
    for s in g["steps"]:
        key = s["key"]
        check(key in expected and key not in seen and not s.get("reasons")
              and type(s["pct"]) is int and type(s["index"]) is int
              and (s["pct"], s["index"], s["pair"], s["variant"], "clear") == expected[key][:5],
              "state_identity")
        seen.add(key)
        check(abs(a._number(s["actual_ml"]) - a._number(s["target_ml"])) < 2
              and abs(s["target_ml"] - expected[key][5]) < a.VOLUME_EPS
              and min(s["actual_ml"], s["target_ml"]) > 0, "volume_target")
        if "drift_mm" in s or not preview:
            check(0 <= a._number(s["drift_mm"]) < .5, "centre")
    if g["group"] == "real":
        order = [s["index"] for s in g["steps"]]
        check(order == sorted(order) and order and order[0] == p.ANCHORS[g["anchor"]][0],
              "zero_first")
    for x in g["rejected"]:
        check(x["key"] in expected and x["key"] not in seen and isinstance(x["reasons"], list)
              and x["reasons"] and all(isinstance(t, str) and t for t in x["reasons"]), "rejection")
        pct, index, pair, variant, flag, _ = expected[x["key"]]
        check(all(x.get(name, value) == value for name, value in
                  (("pct",pct), ("index",index), ("pair",pair), ("variant",variant)))
              and (flag == "clear" or flag in x["reasons"]), "rejection_origin")
        seen.add(x["key"])
    check(preview or seen == set(expected), "missing_state")


def grouped(req):
    # Оба правила и обе квадратуры могут использовать одно и то же разложение.
    return digest({**{f: req[f] for f in ("group", "domain", "source", "set_id", "subject",
                  "anchor", "level", "nodes", "ports", "leads", "record_id", "rho", "root")},
                   "common": [req["files"][f] for f in ("mesh", "parts", "pads", "region")]})


class Inputs:
    """Общие описи читаются один раз. В память не накапливаются матрицы долей."""

    def __init__(self, parents, index):
        self.parents = Path(parents).resolve(strict=True)
        self.index = Path(index).resolve(strict=True)
        check(self.parents.drive == self.index.drive == BASE.drive, "local_inputs")
        items, self.parents_sha = snapshot(self.parents)
        records, self.index_sha = snapshot(self.index)
        check(isinstance(items, list) and items and isinstance(records, list) and records, "empty")
        self.items = {x["batch_id"]: x for x in items}
        check(len(self.items) == len(items) and all(re.fullmatch(r"U[12]_[A-Za-z0-9_-]+", key)
              for key in self.items), "batch_ids")
        self.geometry = {(grid_id(g), g["group"]): g for g in records}
        check(len(self.geometry) == len(records), "duplicate_geometry")
        self.domain = "expanded" if self.index.name == "expanded.json" else "strict"
        self.preview = self.index.name not in ("expanded.json", "index.json") or self.parents.name == "preview.json"
        receipt_sha = None
        if self.index.name in ("expanded.json", "index.json"):
            note, receipt_sha = snapshot(self.index.with_name("receipt.json"))
            branch = self.index.parent.name
            check(branch in NAMES and self.index.parent == REAL7 / branch
                  and self.parents == vi.OUT / NAMES[branch], "source_pair")
            check(branch != "real" or receipt_sha == BASE_RECEIPT, "base_receipt")
            verify_methods(note)
            check(note["parents_sha"] == self.parents_sha and note["files"][self.index.stem] == self.index_sha
                  and note["count"] == len(items) and note["status"] == p.STATUS
                  and note["release"] == "389dce95b06c5677f86d950fd0023d3e79b7958fccabea252a1f2477ce0be838"
                  and note["serial"] == "75b01a979ed56513fce66143ba6eb5194b0e36ecba0130e49c1fda2344832772",
                  "real7_receipt")
        self.states = inventory()
        self.stamps, self.blocks, self.regions = {}, {}, set()
        self.code = driver()
        self.versions = dict(driver_sha=h(self.code), adapter_sha=sha(__file__),
                             selector_sha=sha(vi.__file__), core_sha=p.CORE_SHA, receipt_sha=receipt_sha)
        summary = p.pinned(vi.BASE / "summary.json", vi.SUMMARY)
        plan = p.pinned(vi.BASE / "plan.json", vi.VI)
        self.retry = p.pinned(vi.Z / "plan.json", vi.RETRY)
        self.scope = p.pinned(vi.HOME / "scope.json", summary["scope"])
        self.proof = p.pinned(vi.HOME / "verified.json", plan["inventory"])["packets"]
        check(sha(vi.BASE / "index.csv") == summary["tables"]["index.csv"]
              and self.retry["files"]["batch7.m"] == SOURCE7, "VI_inventory")
        self.original = {x["batch_id"]: x for x in vi.rows(vi.BASE / "index.csv")}
        self.retry_checks = {}
        self.matlab_sha = plan["matlab"]
        self.driver6 = plan["driver"]

    def file(self, info):
        path = Path(info["path"])
        check(path.is_absolute() and path.drive == BASE.drive and
              path.resolve(strict=True).drive == BASE.drive, "file_scope")
        stat = path.stat()
        marker = stat.st_size, stat.st_mtime_ns, stat.st_ino
        if self.stamps.get(path, (None,))[0] != marker:
            self.stamps[path] = marker, sha(path)
        check(self.stamps[path][1] == info["sha"], "file_digest")
        return {"path": str(path), "sha": info["sha"]}

    def parent(self, key):
        item, ref = self.items[key], self.original[key]
        check(item["subject"] == key[:2] and item["role"] in ("main", "numerical_control")
              and all(item[f] == ref[f] for f in ("anchor", "set_id", "role", "policy"))
              and all(type(item[f]) is int and item[f] == int(ref[f]) for f in ("level", "points")),
              "parent_identity")
        d = Path(item["folder"])
        retry = item["source"] == "retry"
        check(item["source"] in ("original", "retry") and ref["held"] == str(int(retry))
              and d == (vi.Z / "six" if retry else vi.HOME) / key, "parent_source")
        r, _ = snapshot(d / "request.json", item["request_sha"])
        receipt, _ = snapshot(d / "accepted.json", item["accepted_sha"])
        a._identity(r, "VI")
        permit = self.scope["permits"][key]
        check(permit["scope"] == "VI" and permit["batch_id"] == key
              and all(permit[f] is True for f in ("shown", "approved", "release"))
              and r["leads"] == permit["leads"] and r["record_id"] == permit["record"]
              and all(r[f] == item[f] for f in ("anchor", "subject", "policy", "level", "points"))
              and not (r["subject"] == "U1" and "T3" in r["leads"])
              and r["root"] == str(p.ROOT) and r["adapter"] == PINS["size/kernel.py"]
              and r["driver"] == sha(k.DRIVER) == self.scope["inputs"]["size/size6.m"],
              "parent_permit")
        check(receipt["input"] == digest(r) == item["request_sha"]
              and receipt["steps"] == sha(d / "steps.json"), "parent_binding")
        if retry:
            name = item["set_id"]
            if name not in self.retry_checks:
                report = read(vi.Z / "jobs" / (name + ".json"))
                valid = vi.verify_retry(name, self.retry["groups"][name], report)
                self.retry_checks[name] = {v: report["answers"][v] for v in valid}
            old, _ = snapshot(vi.HOME / key / "request.json", self.proof[key]["input"])
            proof = read(d / "transfer.json")
            check(self.retry_checks[name].get(key) == item["accepted_sha"] and
                  old.keys() == r.keys() and all(old[f] == r[f] for f in old.keys()-{"nodes","id","files"})
                  and 0 <= proof["area_error"] < 1e-4 and 0 <= proof["centre_error"] < 1e-5,
                  "retry_receipt")
        else:
            check(ref["request"] == self.proof[key]["input"] == receipt["input"]
                  and self.proof[key]["steps"] == receipt["steps"]
                  and ref["response"] == receipt["response"], "original_receipt")
        ans, _ = snapshot(d / "response.json", receipt["response"])
        rows = k.decode(r, ans)
        check(rows == receipt["rows"] and all(receipt[name] == max(t["qc"][field] for t in ans["rows"])
              for name, field in (("residual", "system_relative_residual"), ("reciprocity", "reciprocity_ohm"))),
              "parent_acceptance")
        if retry or ref["direct_control"] != "1":
            check(ans["group_sha"] == self.driver6 and ans["shared"] is True and
                  all(x["qc"]["shared"] is True and 0 <= x["qc"]["identity"] < TOL
                      for x in ans["rows"]), "parent_solver")
        check(set(r["files"]) == {"mesh","parts","pads","region"} |
              {f"step{i}" for i in range(len(p.STEPS))}, "parent_files")
        for info in r["files"].values():
            self.file(info)
        return r, ans, receipt

    def region(self, r, g):
        base = r["files"]["region"]
        info = self.file(g["region"])
        reg = loadmat(info["path"])
        v, f = reg["volume"].ravel(), reg["original"]
        n = g["base_cells"]
        check(type(n) is int and 0 < n <= len(v) and np.isfinite(v).all() and (v > 0).all()
              and f.shape == (len(v), 5) and (f >= 0).all() and (f.sum(1) == 1).all()
              and reg["elem"].shape == (len(v), 4) and reg["parent"].size == len(v)
              and len(v) == g.get("cells", len(v)) and self.file(g["base_region"]) == base
              and g["base_region_sha"] == base["sha"],
              "region_origin")
        if self.domain == "strict":
            check(info["sha"] == base["sha"] and n == len(v) and g["zero_sha"] == g["new_zero_sha"],
                  "strict_region")
        else:
            check(Path(info["path"]).resolve().is_relative_to(REAL7), "expanded_path")
            marker = (g["mesh_sha"], info["sha"], base["sha"], n)
            if marker not in self.regions:
                original = loadmat(base["path"])
                check(np.array_equal(reg["elem"][:n], original["elem"])
                      and np.array_equal(f[:n], original["original"])
                      and not f[n:, 3].any(), "base_cells")
                for name in ("volume", "parent", "child"):
                    if name in original:
                        check(np.array_equal(reg[name].ravel()[:n], original[name].ravel()),
                              "base_" + name)
                if n < len(v):
                    expanded_cells(r, reg, n)
                self.regions.add(marker)
        return reg

    def geometry_for(self, r, group):
        from motion7.api7 import validate_counts
        fs = r["files"]
        grid = (r["anchor"], r["level"], r["points"], fs["mesh"]["sha"],
                fs["region"]["sha"], fs["step0"]["sha"])
        if (grid, group) in self.blocks:
            return self.blocks[grid, group]
        real = self.geometry.get((grid, "real"))
        g = self.geometry.get((grid, group))
        check(g is not None and real is not None, "geometry_missing")
        for record in (real, g) if group == "approx" else (real,):
            validate_keys(record, self.states[r["anchor"], record["group"]], self.index.name == "preview.json")
        check(all(real[f] == g[f] for f in ("region", "base_cells", "base_region_sha",
              "new_zero_sha", "zero_sha")) and real["steps"][0]["sha"] == g["new_zero_sha"],
              "different_zero")
        reg = self.region(r, g)
        n, q = g["base_cells"], r["points"]
        check(g["steps"], "no_eligible_state")
        items = g["steps"] if group == "real" else real["steps"][:1] + g["steps"]
        steps, files = [], {"region": self.file(g["region"])}
        bone = None
        for i, item in enumerate(items):
            info = self.file(item)
            check(self.index.name == "preview.json" or Path(info["path"]).resolve().is_relative_to(REAL7),
                  "real7_state_path")
            counts = loadmat(info["path"], variable_names=["counts"])["counts"]
            value = validate_counts(counts, reg, q, bone)
            check(abs(value - item["actual_ml"]) < a.VOLUME_EPS, "integral")
            tail = counts[n:, 0, 3]
            check((i or not tail.any()) and int(tail.sum()) == item.get("extra_hits", 0)
                  and np.count_nonzero(tail) == item.get("extra_cells", 0)
                  and abs(float(reg["volume"].ravel()[n:] @ tail / q) - item.get("extra_ml", 0)) < a.VOLUME_EPS,
                  "support")
            step = dict({name: item[name] for name in STEP}, volume_ml=value, zero=(i == 0))
            if i == 0:
                prior = loadmat(fs["step0"]["path"], variable_names=["counts"])["counts"]
                check(prior.dtype == np.uint16 and np.array_equal(counts[:n], prior), "zero6")
                bone = counts[:, 0, 2].copy()
                if self.domain == "expanded":
                    extra = float(np.max(np.abs(counts[n:]/q-reg["original"][n:, None, :]), initial=0))
                    check(extra == g["extra_zero_fraction"], "extra_zero_fraction")
                    if q == 4096:
                        check((counts[n:] == reg["original"][n:, None, :] * q).all(),
                              "added_composition")
                    control = float(reg["volume"].ravel()[:n] @ prior[:, 0, 3] / q)
                    steps.append(dict(step, zero=False, key="VI_control", variant="VI_control",
                                      volume_ml=control, actual_ml=control))
                    files["step0"] = info
            files[f"step{len(steps)}"] = info
            steps.append(step)
        self.blocks[grid, group] = (g, files, steps)
        return g, files, steps

    def request(self, key, group, parent):
        r, _, receipt = parent
        item = self.items[key]
        g, geometry, steps = self.geometry_for(r, group)
        files = {f: r["files"][f] for f in ("mesh", "parts", "pads")}
        files.update(geometry)
        req = dict(r, **{name: item[name] for name in META}, study="VII", group=group, block=group,
                   domain=self.domain, rr=g["rr"], parent_id=r["id"], parent_request_sha=item["request_sha"],
                   parent_response_sha=receipt["response"], parent_accepted_sha=item["accepted_sha"],
                   parents_sha=self.parents_sha, index_sha=self.index_sha, driver6=r["driver"],
                   driver=sha(a.DRIVER), adapter=self.versions["adapter_sha"],
                   driver_sha=self.versions["driver_sha"], files=files, steps=steps,
                   base_cells=g["base_cells"], base_region_sha=g["base_region_sha"],
                   zero_sha=g["zero_sha"], local_zero_sha=g["new_zero_sha"],
                   **{f + "_sha": files[f]["sha"] for f in ("mesh","parts","pads","region")})
        del req["id"]
        req["id"] = digest(req)
        rejected = [dict(batch_id=key, group=group, stage="geometry", key=x["key"],
                         reason=",".join(x["reasons"])) for x in g["rejected"]]
        return req, rejected


@lru_cache(maxsize=2)
def static_file(subject):
    sys.path.insert(0, str(BASE / "size"))
    try:
        from size.inputs6 import static
        _, folder, _, proof, _ = static(subject)
    finally:
        sys.path.remove(str(BASE / "size"))
    return folder / "fractions_q4096.mat", proof["fractions"]


def expanded_cells(r, reg, n):
    """Проверяем добавленные строки по сетке, включая детей разделённых тетраэдров."""
    path = r["files"]["mesh"]["path"]
    ids = reg["parent"].ravel()
    check(ids.dtype.kind in "iu" and ids.min() > 0 and not np.intersect1d(ids[:n], ids[n:]).size,
          "parent_overlap")
    parent = loadmat(path, variable_names=["parent"])["parent"].ravel()
    pick = np.flatnonzero(np.isin(parent, ids))
    if "child" in reg:
        child = reg["child"].ravel()
        check(child.dtype.kind in "iu" and np.array_equal(np.sort(child), pick+1), "child_coverage")
        pick = child.astype(np.int64)-1
    else:
        check(len(np.unique(ids)) == len(ids) == len(pick), "need_child")
        pick = pick[np.argsort(parent[pick])[np.argsort(np.argsort(ids))]]
    check(np.array_equal(parent[pick], ids), "parent_order")
    del parent
    elem = loadmat(path, variable_names=["elems"])["elems"][pick]
    check(np.array_equal(reg["elem"], elem), "cell_order")
    xyz = loadmat(path, variable_names=["nodes_mm"])["nodes_mm"][elem-1]
    volumes = np.linalg.det(xyz[:, 1:] - xyz[:, :1]) / 6000.
    check(np.max(np.abs(volumes-reg["volume"].ravel())) < 1e-10, "cell_volume")
    del xyz
    f, expected = static_file(r["subject"])
    check(sha(f) == expected, "static_fractions")
    frac = loadmat(f, variable_names=["fractions"])["fractions"][ids[n:]-1]
    changed = loadmat(path, variable_names=["changed"])["changed"].ravel()
    _, i, j = np.intersect1d(pick[n:]+1, changed, return_indices=True)
    if len(i):
        frac[i] = loadmat(path, variable_names=["frac"])["frac"][j]
    check(np.array_equal(frac, reg["original"][n:]), "cell_material")


def reason(exc):
    return str(exc) if type(exc) is ValueError else type(exc).__name__


def rejection(key, group, stage, error):
    return dict(batch_id=key, group=group, stage=stage, key=None, reason=reason(error))


def stopped(home):
    return any((d / "STOP").exists() for d in (PRIVATE, home, BASE/"weekend/private", BASE/"electric/private"))


def memory_check():
    info = psutil.Process().memory_info()
    if getattr(info, "peak_wset", info.rss) >= 1536 * 2**20 or psutil.virtual_memory().available < 3*2**30:
        raise MemoryError("preparation_limit")


def prepare(parents, index, batch_ids=None, group=None):
    """Подготовка всей выборки. В плане нет разрешения запускать решатель."""
    src = Inputs(parents, index)
    if src.index.parent == REAL7 / "real":
        check(group in (None, "real"), "real_only")
        group = "real"
    keys = sorted(src.items if batch_ids is None else batch_ids)
    check(keys and len(keys) == len(set(keys)) and set(keys) <= src.items.keys()
          and group in (None, *GROUPS), "selection")
    plan = dict(parents=str(src.parents), index=str(src.index), parents_sha=src.parents_sha,
                index_sha=src.index_sha, versions=src.versions, domain=src.domain, preview=src.preview,
                selection=keys, group=group, status=p.STATUS)
    run = digest(plan)[:20]
    home = PRIVATE / run
    write_once(home / "batch7.m", src.code)
    blocks, failed = {}, []
    for key in keys:
        memory_check()
        if stopped(home):
            raise InterruptedError("STOP")
        try:
            parent = src.parent(key)
        except ERRORS as exc:
            parent = None
            problem = exc
        for name in (group,) if group else GROUPS:
            dest = home / key / name
            try:
                if parent is None:
                    raise problem
                req, refused = src.request(key, name, parent)
            except ERRORS as exc:
                err = rejection(key, name, "parent" if parent is None else "geometry", exc)
                write_once(dest / "rejected.json", [err])
                failed.append(err)
                continue
            if refused:
                write_once(dest / "rejected.json", refused)
            write_once(dest / "request.json", req)
            identity = grouped(req)
            b = blocks.setdefault(identity, dict(id=identity[:20], group=name, states=0,
                                  set_id=req["set_id"], anchor=req["anchor"], level=req["level"],
                                  batch_ids=[], requests={}, rejections={}, excluded={}))
            b["batch_ids"].append(key)
            b["requests"][key] = digest(req)
            b["rejections"][key] = digest(refused)
            b["excluded"][key] = len(refused)
            b["states"] += len(req["steps"])
    groups = sorted(blocks.values(), key=lambda b: (GROUPS.index(b["group"]), b["set_id"],
                                                    b["anchor"], b["level"]))
    check(len({b["id"] for b in groups}) == len(groups) and sha(src.parents) == src.parents_sha
          and sha(src.index) == src.index_sha and sha(__file__) == src.versions["adapter_sha"],
          "plan_changed")
    plan.update(groups=groups, failed=failed, run=run)
    write_once(home / "plan.json", plan)
    return dict(run=run, plan_sha=digest(plan), groups=len(groups),
                prepared=sum(len(b["batch_ids"]) for b in groups), blocked=len(failed), accepted=0)

BIND = ("parent_id", "parent_request_sha", "parent_response_sha", "parent_accepted_sha",
        "driver_sha", "index_sha", "parents_sha", "mesh_sha", "parts_sha", "pads_sha",
        "region_sha", "domain", "base_region_sha", "base_cells", "zero_sha", "local_zero_sha")


def distance(x, y):
    x, y = np.asarray(x), np.asarray(y)
    check(x.shape == y.shape, "matrix_size")
    return float(np.max(np.abs(x-y)))


def decode(req, answer, parent, response_sha, reference=None):
    """Проверяем полную матрицу, затем извлекаем только одноимённые каналы."""
    a._identity(req, "VII")
    r, original, receipt = parent
    check(req["parent_id"] == r["id"] and req["parent_request_sha"] == digest(r)
          and req["parent_response_sha"] == receipt["response"]
          and all(req[f] == r[f] for f in ("ports", "leads", "record_id", "subject", "anchor",
                                            "policy", "points", "level", "nodes", "rho"))
          and all(req["files"][f] == r["files"][f] for f in ("mesh","parts","pads")),
          "parent_link")
    check(answer["id"] == req["id"] and answer["input_sha"] == digest(req)
          and answer["group_sha"] == req["driver_sha"] and answer["shared"] is True,
          "answer_binding")
    steps, data = req["steps"], answer["rows"]
    local = int(req["domain"] == "expanded")
    check(isinstance(data, list) and len(steps) == len(data) > local
          and (not local or steps[0]["key"] == "VI_control")
          and len({s["key"] for s in steps}) == len(steps), "answer_length")
    context = {f: req[f] for f in (*META, "rr", "group", "domain", "parent_id", "status")}
    rows = []
    for i, (step, t) in enumerate(zip(steps, data, strict=True)):
        check(step["zero"] is (i == local) and t["key"] == step["key"]
              and abs(a._number(t["volume_ml"]) - step["volume_ml"]) < a.VOLUME_EPS, "answer_state")
        z = a._transfer(t, 2*len(r["leads"]))
        qc = t["qc"]
        check(qc["shared"] is True and 0 <= a._number(qc["identity"]) < TOL
              and type(qc["iterations"]) is int and 1 <= qc["iterations"] <= 100
              and type(qc["operator"]) is int and qc["operator"] > 0
              and type(qc["factorizations"]) is int and type(qc["right_hand_sides"]) is int,
              "group_quality")
        if i == 0:
            control = t["T"]
            common = distance(control, original["rows"][0]["T"])
            check(common < TOL, "VI_control")
        if i < local:
            continue
        if i == local:
            baseline = z
            shift = distance(control, t["T"])
            check((local and req["points"] == 1024) or shift < TOL, "zero_shift")
            if reference is not None:
                check(distance(reference, t["T"]) < TOL, "group_zero")
        for lead, value, delta in zip(r["leads"], z, 1000*(z-baseline), strict=True):
            rows.append(dict(**context, **step, phase=step["pct"], request_id=req["id"],
                             lead=lead, z_ohm=float(value), dz_mohm=float(delta)))
    return dict({name: req[name] for name in (*META, *BIND)}, status=p.STATUS,
                group=req["group"], request_id=req["id"], request_sha=digest(req),
                response_sha=response_sha, max_common=common, zero_shift_ohm=shift, rows=rows,
                residual=max(t["qc"]["system_relative_residual"] for t in data),
                reciprocity=max(t["qc"]["reciprocity_ohm"] for t in data),
                identity=max(t["qc"]["identity"] for t in data))


def recheck(d, req, parent, reference=None):
    """Принятый ответ никогда не заменяем. Все вычисляемые строки строим заново."""
    check(sha(d / "request.json") == digest(req) and not (d / "response.json.pending").exists(),
          "request_or_pending")
    ans, stamp = snapshot(d / "response.json")
    result = decode(req, ans, parent, stamp, reference)
    check(sha(d / "accepted.json") == digest(result), "acceptance_changed")
    return ans["rows"][int(req["domain"] == "expanded")]["T"]


@contextmanager
def lock(path):
    check(path.resolve().is_relative_to(PRIVATE.resolve()), "lock_scope")
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_NB | fcntl.LOCK_EX)
        yield


def authorize(home, plan, approval, group_id):
    check(approval and approval == digest(plan) == sha(home / "plan.json")
          and not plan["preview"] and plan["run"] == home.name
          and home == PRIVATE / home.name and home.resolve() == home
          and Path(plan["parents"]) in (vi.OUT / "parents.json", vi.OUT / "final.json")
          and Path(plan["index"]) == REAL7 / ("real" if Path(plan["parents"]).name == "parents.json" else "final") /
              ("expanded.json" if plan["domain"] == "expanded" else "index.json")
          and any(b["id"] == group_id for b in plan["groups"]), "release_required")
    check(not stopped(home) and not (BASE / "weekend/private" / home.name / "STOP").exists(), "STOP")
    check(all(read(f)["stage"] in ("finished", "finished_with_holds")
              for f in vi.Z.glob("worker*.json")) and (vi.Z / "complete.json").is_file()
          and read(vi.Z / "complete.json")["pending6"] == 0, "retry_active")


def launch(home, plan, group_id, approval, requests, matlab_sha):
    """Единственное место запуска MATLAB. Только запросы из подписанной выдачи."""
    authorize(home, plan, approval, group_id)
    block, = [b for b in plan["groups"] if b["id"] == group_id]
    check(requests and all(block["batch_ids"].count(key) == 1 for key in requests), "empty_group")
    exe = shutil.which("matlab")
    code = home / "batch7.m"
    check(exe and sha(exe) == matlab_sha and sha(code) == plan["versions"]["driver_sha"]
          and code.read_bytes() == driver(), "matlab_version")
    check(psutil.virtual_memory().available >= 10*2**30 and shutil.disk_usage(home).free > 20*2**30,
          "resources")
    work = home / "_jobs" / group_id / uuid.uuid4().hex[:12]
    check(work.resolve().is_relative_to(home), "work_scope")
    jobs, files = [], {}
    for key, req in requests.items():
        check(key in block["batch_ids"] and block["requests"][key] == digest(req)
              and grouped(req)[:20] == group_id, "unauthorized_job")
        f = work / str(len(files)) / "request.json"
        write_once(f, req)
        files[key] = f
        jobs.append(dict(file=str(f), sha=digest(req)))
    bundle = work / "bundle.json"
    spec = dict(jobs=jobs, code=sha(code), core=p.CORE_SHA, driver=sha(a.DRIVER), driver6=sha(k.DRIVER),
                root=str(p.ROOT), version="field7.1", plan=str(home / "plan.json"),
                authorized=True, approved_sha=approval)
    write_once(bundle, spec)
    env = dict(os.environ)
    for name in ("MATLAB_PREFDIR", "TEMP", "TMP"):
        d = work / name
        d.mkdir()
        env[name] = str(d)
    def quote(path):
        return "'" + str(path).replace("'", "''") + "'"
    line = f"addpath({quote(home)});batch7({quote(bundle)});"
    args = [exe, "-wait", "-singleCompThread", "-logfile", str(work / "matlab.log"), "-batch", line]
    start = time.monotonic()
    with (work / "console.log").open("xb") as log:
        proc = subprocess.Popen(args, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            while proc.poll() is None:
                check(time.monotonic()-start < 10800, "timeout")
                if psutil.pid_exists(proc.pid):
                    try:
                        owner = psutil.Process(proc.pid)
                        used = sum(x.memory_info().rss for x in [owner, *owner.children(recursive=True)])
                        check(used < 14*2**30 and psutil.virtual_memory().available > 3*2**30, "memory")
                    except psutil.NoSuchProcess:
                        pass
                time.sleep(2)
        except BaseException:
            if proc.poll() is None:
                try:
                    children = psutil.Process(proc.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    children = []
                for child in reversed(children):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                proc.terminate()
                proc.wait(timeout=30)
            raise
    check(proc.returncode == 0 and sha(bundle) == digest(spec) and sha(code) == spec["code"]
          and sha(home / "plan.json") == approval and all(sha(j["file"]) == j["sha"] for j in jobs),
          "matlab_or_bundle")
    return {key: file.parent / "response.json" for key, file in files.items()}


def resume(run, group_id, solve=False, approve=None):
    check(re.fullmatch("[0-9a-f]{20}", run) and re.fullmatch("[0-9a-f]{20}", group_id)
          and type(solve) is bool and solve == bool(approve), "resume_options")
    home = PRIVATE / run
    plan, stamp = snapshot(home / "plan.json", approve)
    check(home.resolve() == home and plan["run"] == run and digest(plan) == stamp and
          digest({k: v for k, v in plan.items() if k not in ("groups","failed","run")})[:20] == run,
          "plan_identity")
    if solve:
        authorize(home, plan, approve, group_id)
    block, = [b for b in plan["groups"] if b["id"] == group_id]
    name = block["group"]
    keys = block["batch_ids"]
    check(name in GROUPS and keys and len(keys) == len(set(keys)) and set(keys) <= set(plan["selection"]),
          "group_members")
    src = Inputs(plan["parents"], plan["index"])
    check(src.versions == plan["versions"] and src.parents_sha == plan["parents_sha"]
          and src.index_sha == plan["index_sha"] and src.domain == plan["domain"]
          and src.preview is plan["preview"] and sha(home / "batch7.m") == src.versions["driver_sha"],
          "resume_source")
    jobs, parents, references = {}, {}, {}
    accepted = 0
    with lock(home / (group_id + ".lock")):
        for key in keys:
            memory_check()
            parent = parents[key] = src.parent(key)
            req, rejected = src.request(key, name, parent)
            dest = home / key / name
            reject = dest / "rejected.json"
            check(block["requests"][key] == digest(req) == sha(dest / "request.json")
                  and grouped(req)[:20] == group_id and block["rejections"][key] == digest(rejected)
                  and (sha(reject) == digest(rejected) if rejected else not reject.exists()),
                  "prepared_request_changed")
            if name == "approx" and (solve or (dest / "accepted.json").exists()):
                sibling, _ = src.request(key, "real", parent)
                references[key] = recheck(home / key / "real", sibling, parent)
            check(not (dest / "response.json.pending").exists(), "pending")
            if (dest / "accepted.json").exists():
                recheck(dest, req, parent, references.get(key))
                accepted += 1
            elif (dest / "response.json").exists():
                # Сбой между публикацией ответа и записью приёмки.
                ans, response_sha = snapshot(dest / "response.json")
                result = decode(req, ans, parent, response_sha, references.get(key))
                if solve:
                    write_once(dest / "accepted.json", result)
                    accepted += 1
            else:
                jobs[key] = req
        if solve and jobs:
            try:
                responses = launch(home, plan, group_id, approve, jobs, src.matlab_sha)
            except Exception as exc:
                write_once(home / "_jobs" / group_id / (uuid.uuid4().hex + ".json"),
                           [rejection(key, name, "solver", exc) for key in jobs])
                raise
            check(sha(src.parents) == src.parents_sha and sha(src.index) == src.index_sha and
                  sha(__file__) == src.versions["adapter_sha"], "source_changed")
            results = {}
            for key, req in jobs.items():
                try:
                    ans, response_sha = snapshot(responses[key])
                    results[key] = decode(req, ans, parents[key], response_sha, references.get(key))
                except ERRORS as exc:
                    write_once(responses[key].with_name("rejected.json"),
                               [rejection(key, name, "field", exc)])
                    raise
                check(sha(home/key/name/"request.json") == digest(req) and
                      src.parent(key)[2] == parents[key][2], "source_changed")
                for f in req["files"].values():
                    src.file(f)
            for key, result in results.items():
                dest = home / key / name
                raw = responses[key].read_bytes()
                check(h(raw) == result["response_sha"], "response_changed")
                write_once(dest / "response.json", raw)
                write_once(dest / "accepted.json", result)
                recheck(dest, jobs[key], parents[key], references.get(key))
                accepted += 1
    return dict(run=run, plan_sha=stamp, groups=1, prepared=len(keys), blocked=0, accepted=accepted)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--parents", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--batch-id", action="append")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--resume")
    parser.add_argument("--group-id")
    parser.add_argument("--solve", action="store_true")
    parser.add_argument("--approve")
    args = parser.parse_args(argv)
    if args.resume:
        check(args.group_id and not any((args.parents,args.index,args.batch_id,args.group)), "resume_flags")
        result = resume(args.resume, args.group_id, args.solve, args.approve)
    else:
        check(args.parents and args.index and not (args.solve or args.approve or args.group_id), "prepare_only")
        result = prepare(args.parents, args.index, args.batch_id, args.group)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (*ERRORS, MemoryError) as exc:
        print(json.dumps(dict(error=reason(exc)), ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
