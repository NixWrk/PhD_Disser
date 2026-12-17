"""VII. Приёмка одного блока на площадках VI. MATLAB вызывает только общая очередь."""
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from size import kernel as k, protocol6 as p
from . import plan7

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "driver7.m"
check = p.check
VOLUME_EPS = 1.e-7  # мл, сверка двух сумм одних и тех же долей
QC_EPS = 1.e-7     # как в size/kernel.py
AXES = {"xy": ("x_mm", "y_mm"), "rot": ("rx_rad", "ry_rad", "rz_rad"),
        "deform": ("log_strain",)}


def _block(g):
    # prepare7 может передать только region и steps. Восстанавливаем блок по его осям.
    kinds = {b for b, axes in AXES.items() if any(
        s.get(axis, 0) != 0 for s in g["steps"] for axis in axes)}
    if any(s.get("dh_ml", 0) or s.get("z_mm", 0) for s in g["steps"]):
        kinds.add("z6")
    block = g.get("block", next(iter(kinds), "z6"))
    check(isinstance(block, str) and block.strip() and
          (not kinds or kinds == {block}), "mixed_block")
    return block


def _identity(r, stage):
    check(isinstance(r, dict) and r.get("study") == stage and r.get("confirmed") is True
          and r.get("status") == p.STATUS and r.get("device") == "Scorpion"
          and r.get("frequency") == 100000 and r.get("rho") == k.RHO, "protocol")
    check(r.get("id") == p.digest({key: value for key, value in r.items() if key != "id"}),
          "request_id")
    check(r["anchor"] in p.ANCHORS and r["subject"] == r["anchor"][:2]
          and r["policy"] in p.POLICIES and p.POLICIES.index(r["policy"])+1 == r["column"]
          and r["points"] in p.POINTS and type(r["level"]) is int and r["level"] in (1, 2)
          and r["kernel"] == p.CORE_SHA, "conditions")
    ports = k.check_ports(r["leads"], r["ports"])
    k.check_session(r["subject"], r["leads"], r["record_id"])
    matrix = np.kron(np.eye(len(r["leads"])), [[1, 0], [0, 1], [0, -1], [-1, 0]])
    check(np.array_equal(ports[:len(matrix)], matrix) and not ports[len(matrix):].any(),
          "pole_order")


def _pad_receipt(r, batch):
    """Привязка файла площадок к показанному набору, в том числе к пассивному контролю."""
    folder = Path(r["files"]["mesh"]["path"]).parent / "pads"
    if batch["role"] == "passive":
        pad = p.read(folder / "passive.json")
        check(pad["parent_set"] == batch["set_id"], "passive_origin")
    else:
        pad = p.read(folder / "report.json")["sets"][batch["set_id"]]
    ticket = p.read(plan7.BASE / "private/checked.json")["tickets"][batch["batch_id"]]
    check(ticket["pad"] == p.digest(pad) and ticket["group"] == batch["group"], "pad_receipt")
    return pad


def _parent(r):
    _identity(r, "VI")
    check(r["steps"] == list(p.STEPS) and Path(r["root"]) == p.ROOT
          and r["adapter"] == p.sha(k.__file__) and r["driver"] == p.sha(k.DRIVER)
          and p.sha(p.CORE) == p.CORE_SHA, "parent_version")
    check(set(r["files"]) == {"mesh", "parts", "pads", "region"} |
          {f"step{i}" for i in range(len(p.STEPS))}, "parent_files")
    batch = plan7.identify6(r)
    pad = _pad_receipt(r, batch)
    check(pad["verified"] is True and pad["mesh_sha"] == r["files"]["mesh"]["sha"]
          and all(pad[key] == r[key] for key in ("subject", "level", "leads", "ports",
                                                 "record_id", "device", "frequency"))
          and r["files"]["pads"] == _file(pad), "pad_set")
    return batch


def _file(f):
    check(isinstance(f, dict) and isinstance(f.get("path"), str) and f.get("sha"),
          "missing_geometry_file")
    try:
        return k.file_info(f["path"], f["sha"])
    except OSError:
        raise ValueError("unavailable_geometry_file") from None


def _region(r, info):
    original = _file(r["files"]["region"])
    region = loadmat(info["path"])
    # Разрешена повторная упаковка тех же ячеек. Новая область требует отдельной приёмки.
    if info["sha"] != original["sha"]:
        prior = loadmat(original["path"])
        for name in ("elem", "volume", "original", "parent", "child"):
            if name in prior or name in region:
                check(name in prior and name in region and
                      np.array_equal(prior[name], region[name]), "region6_mismatch")
    v = region["volume"].ravel()
    f = region["original"]
    check(len(v) and np.isfinite(v).all() and (v > 0).all() and f.shape == (len(v), 5)
          and (f >= 0).all() and (f.sum(1) == 1).all()
          and region["elem"].shape == (len(v), 4), "region7")
    return v, f[:, 2]


def _number(value):
    check(type(value) in (float, int) and math.isfinite(value), "invalid_number")
    return float(value)


def _states(r, g, files, block):
    volumes, original_bone = _region(r, files["region"])
    points, seen, out = r["points"], set(), []
    for i, item in enumerate(g["steps"]):
        check(isinstance(item, dict) and not item.get("reasons"), "rejected_step")
        key = item.get("key")
        check(isinstance(key, str) and key.strip() and key not in seen, "state_key")
        seen.add(key)
        h, z, actual = (_number(item.get(a)) for a in ("dh_ml", "z_mm", "actual_ml"))
        coords = {axis: _number(item.get(axis, 0)) for axes in AXES.values() for axis in axes}
        check((i == 0) == (h == z == 0 and not any(coords.values())), "zero_first")
        info = files[f"step{i}"] = _file(item)
        counts = loadmat(info["path"], variable_names=["counts"]).get("counts")
        check(isinstance(counts, np.ndarray) and counts.dtype == np.uint16
              and counts.shape == (len(volumes), 2, 5) and (counts.sum(2) == points).all()
              and np.array_equal(counts[:, 0, 3], counts[:, 1, 3]), "counts")
        if i == 0:
            bone = counts[:, 0, 2].copy()
            if points == 4096:
                check(np.array_equal(bone, original_bone*points), "bone6")
        check((counts[:, :, 2] == bone[:, None]).all(), "bone_change")
        volume = float(volumes @ counts[:, 0, 3] / points)
        if i == 0:
            reference = volume
        dh = volume - reference
        check(volume > 0 and abs(actual - dh) < VOLUME_EPS,
              "actual_ml")
        # Движение по x/y или поворот тоже могут иметь h=z=0. Их не приравниваем к нулю.
        shared = i == 0 or (block == "z6" and z == 0 and h in p.STEPS)
        if shared:
            base = _file(r["files"][f"step{p.STEPS.index(h)}"])
            if base["sha"] != info["sha"]:
                check(np.array_equal(counts, loadmat(base["path"], variable_names=["counts"])["counts"]),
                      "state6_mismatch")
        out.append(dict(key=key, dh_ml=h, z_mm=z, actual_ml=actual, volume_ml=volume,
                        **coords, shared6=shared))
    return out


def make7(request6, geometry7):
    """На входе именно packet['request']. Возвращает dict. Любой отказ прерывает подготовку."""
    check(isinstance(geometry7, dict) and geometry7.get("region") and
          isinstance(geometry7.get("steps"), list) and geometry7["steps"]
          and not geometry7.get("reasons") and geometry7.get("status") not in ("blocked", "hold"),
          "geometry_missing_or_blocked")
    b = _parent(request6)
    for field in ("anchor", "level", "points", "group"):
        check(geometry7.get(field, b[field]) == b[field], "geometry_" + field)
    check(geometry7.get("mesh_sha", request6["files"]["mesh"]["sha"]) ==
          request6["files"]["mesh"]["sha"], "geometry_mesh")
    block = _block(geometry7)
    inherited = ("mesh", "parts", "pads")
    files = {a: deepcopy(request6["files"][a]) for a in inherited}
    files["region"] = _file(geometry7["region"])
    steps = _states(request6, geometry7, files, block)
    r = deepcopy(request6)
    r.update(study="VII", parent_id=r.pop("id"), input6_sha=p.digest(request6),
             batch_id=b["batch_id"], group=b["group"], set_id=b["set_id"], role=b["role"],
             block=block, files=files, steps=steps, driver6=r["driver"], adapter6=r["adapter"],
             driver=p.sha(DRIVER), adapter=p.sha(__file__), plan_sha=p.sha(plan7.__file__))
    r["id"] = p.digest(r)
    return r


def _transfer(row, n):
    t = np.asarray(row["T"])
    qc = row["qc"]
    check(t.shape == (n, n) and t.dtype.kind in "iuf" and np.isfinite(t).all()
          and (np.diag(t) > 0).all() and np.max(np.abs(t-t.T)) < QC_EPS
          and 0 <= _number(qc["system_relative_residual"]) < QC_EPS
          and 0 <= _number(qc["reciprocity_ohm"]) < QC_EPS
          and _number(qc["right_hand_sides"]) == n
          and _number(qc["factorizations"]) == 1, "transfer_qc")
    return np.diag(t[1::2, ::2]).astype(float)


def decode7(request7, answer7):
    """Проверка всего ответа до возврата плоских строк. Сравнение с ответом VI в compare6."""
    r, a = request7, answer7
    _identity(r, "VII")
    check(r["driver"] == p.sha(DRIVER) and r["adapter"] == p.sha(__file__)
          and r["driver6"] == p.sha(k.DRIVER) and r["adapter6"] == p.sha(k.__file__)
          and r["plan_sha"] == p.sha(plan7.__file__), "versions")
    check(a["id"] == r["id"] and a["input_sha"] == p.digest(r), "answer_origin")
    check(isinstance(a["rows"], list) and len(a["rows"]) == len(r["steps"]) > 0, "row_count")
    context = {name: r[name] for name in ("batch_id", "set_id", "role", "anchor", "level",
               "group", "policy", "points", "block", "status")}
    out = []
    for i, (s, row) in enumerate(zip(r["steps"], a["rows"], strict=True)):
        check(s["key"] == row["key"] and
              abs(_number(row["volume_ml"]) - s["volume_ml"]) < VOLUME_EPS, "answer_state")
        z = _transfer(row, 2*len(r["leads"]))
        if i == 0:
            baseline = z
        for lead, value, delta in zip(r["leads"], z, 1000*(z-baseline), strict=True):
            out.append(dict(**context, **s, request_id=r["id"], lead=lead,
                            z_ohm=float(value), dz_mohm=float(delta)))
    return out


def compare6(request6, answer6, request7, answer7):
    """Обязательная приёмка перед анализом. Сличаем все элементы T, включая взаимные."""
    k.decode(request6, answer6)
    decode7(request7, answer7)
    check(request7["parent_id"] == request6["id"] and
          request7["input6_sha"] == p.digest(request6), "different_parent")
    checks = []
    for s, row in zip(request7["steps"], answer7["rows"], strict=True):
        if s["shared6"]:
            base = answer6["rows"][p.STEPS.index(s["dh_ml"])]
            error = float(np.max(np.abs(np.asarray(row["T"]) - np.asarray(base["T"]))))
            check(error < QC_EPS, "transfer6_mismatch:" + s["key"])
            checks.append(dict(key=s["key"], dh_ml=s["dh_ml"], max_error_ohm=error))
    check(checks and checks[0]["dh_ml"] == 0, "zero_missing")
    return checks
