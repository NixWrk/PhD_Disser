"""VI. Приёмка одной опоры и одного набора площадок. Автозапуска нет."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat, whosmat
from scipy.sparse import issparse

if __package__:
    from . import protocol6 as p
else:
    import protocol6 as p

ANCHORS, STEPS = p.ANCHORS, p.STEPS
check = p.check
RHO = [2.763585998155971]*5 + [9.315252924705511, 48.09767352557847,
                               4.648809057547718, 23.040605218284004]
RECORDS = "4708a5bb73955bb07abf81b6ab8c5f6b145d0b749abaf1f4435dbd5cde957e6e"
DRIVER = p.HERE / "size6.m"


def file_info(path, expected):
    path = Path(path).resolve(strict=True)
    check(path.drive.lower() == p.ROOT.drive.lower() and path.is_file(), "nonlocal_file")
    check(p.sha(path) == expected, "file_digest")
    return dict(path=str(path), sha=expected)


def geometry(anchor):
    check(anchor in ANCHORS, "anchor")
    folder = p.PRIVATE / anchor
    index = p.read(folder / "index.json")
    key = index["key"]
    check(isinstance(key, str) and len(key) == 64 and
          all(c in "0123456789abcdef" for c in key), "geometry_key")
    folder /= key
    record = p.pinned(folder / "geometry.json", index["sha"])
    info = record["info"]
    check(info["anchor"] == anchor and info["subject"] == anchor[:2] and
          p.digest(info) == record["key"] == key and info["programs"] == p.geom_version()
          and record["status"] == p.STATUS, "geometry_version")
    check([row["step_ml"] for row in record["steps"]] == list(STEPS), "step_sequence")
    for level, grid in record["grids"].items():
        check(info["grids"][level] == {k: v for k, v in grid.items() if k not in ("mesh", "parts")},
              "grid_receipt")
    return folder, record


def check_ports(leads, ports):
    check(isinstance(leads, list) and len(leads) and
          all(isinstance(s, str) and s.strip() and "?" not in s for s in leads) and
          len(set(leads)) == len(leads), "leads")
    a = np.asarray(ports)
    check(a.ndim == 2 and a.shape[1] == 2*len(leads) and a.dtype.kind in "if" and
          np.isin(a, [-1, 0, 1]).all() and (np.sum(a == 1, axis=0) == 1).all() and
          (np.sum(a == -1, axis=0) == 1).all() and
          not np.any(a[:, ::2]*a[:, 1::2]), "polarity")
    return a.astype(int)


def check_session(subject, leads, record):
    if record is None:
        return
    check(isinstance(record, str) and record.startswith(subject + "/"), "record_id")
    path = p.HERE.parents[1] / "records.csv"
    check(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
          == RECORDS, "records_version")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        match = [r for r in csv.DictReader(stream)
                 if "/".join([r["person"], r["date"], r["posture"] or "unmarked", r["record"]]) == record]
    check(len(match) == 1 and leads == [match[0][k] for k in ("BEI1", "BEI2") if match[0][k]],
          "session_channels")


def check_pads(pads, boundary, nports):
    """Матрицы уже заданы поставщиком. Интегрирование площадок здесь не выполняется."""
    zc = np.asarray(pads["zc"]).item()
    terminals = np.asarray(pads["terminal"]).ravel()
    areas = np.asarray(pads["area_mm2"]).ravel()
    check(zc == .01 and len(areas) == len(terminals) and np.isfinite(areas).all() and
          (areas > 0).all() and np.array_equal(np.unique(terminals), np.arange(1, nports+1)),
          "pad_metadata")
    used = set()
    for k, area in enumerate(areas, 1):
        ids = np.asarray(pads[f"nodes{k}"]).ravel()
        mat = pads[f"mass{k}"]
        mat = mat.toarray() if issparse(mat) else np.asarray(mat)
        check(len(ids) >= 3 and np.isrealobj(ids) and np.isfinite(ids).all() and
              len(np.unique(ids)) == len(ids) and not used.intersection(ids) and
              np.isin(ids, boundary).all(), "pad_support")
        used.update(ids)
        check(mat.shape == (len(ids),)*2 and np.isrealobj(mat) and np.isfinite(mat).all() and
              np.max(np.abs(mat-mat.T)) < 1.e-12 and mat.min() >= -1.e-14 and
              np.linalg.eigvalsh(mat).min() >= -1.e-14 and (mat.sum(1) > 0).all() and
              abs(mat.sum()*zc*1.e6-area) < 1.e-4, "pad_mass")


def compatible(region, mesh, reference_nodes, nodes):
    """Каждый выбранный родитель L0 сохранился однократно с теми же узлами."""
    parent = mesh["parent"].ravel()
    elem = mesh["elems"]
    x = mesh["nodes_mm"]
    check(x.shape == (nodes, 3) and np.isfinite(x).all() and
          parent.dtype.kind in "iu" and parent.min() >= 1 and
          elem.shape == (len(parent), 4) and elem.dtype.kind in "iu" and
          1 <= elem.min() <= elem.max() <= nodes, "mesh_indices")
    ids = region["parent"].ravel()
    check(len(np.unique(ids)) == len(ids) and ids.min() > 0 and
          np.all(np.bincount(parent.astype(np.int64), minlength=int(ids.max())+1)[ids] == 1),
          "changed_cardiac_support")
    selected = np.flatnonzero(np.isin(parent, ids))
    selected = selected[np.argsort(parent[selected])]
    order = np.argsort(ids)
    check(np.array_equal(elem[selected], region["elem"][order]), "cardiac_elements")
    used = np.unique(region["elem"])-1
    check(np.array_equal(x[used], reference_nodes[used]), "cardiac_nodes")
    changed = mesh["changed"].ravel()
    check(changed.dtype.kind in "iu" and np.all((changed > 0) & (changed <= len(parent))) and
          len(np.unique(changed)) == len(changed) and mesh["frac"].shape == (len(changed), 5),
          "changed_fractions")
    _, i, j = np.intersect1d(selected+1, changed, return_indices=True)
    check(np.array_equal(mesh["frac"][j], region["original"][order[i]]) and
          np.all(mesh["frac"][~np.isin(changed, selected+1), 3] == 0), "cardiac_fractions")


def grid_files(grid, region, record, external):
    mesh = file_info(grid["mesh"], grid["mesh_sha"])
    parts = file_info(grid["parts"], grid["parts_sha"])
    n = grid["nodes"]
    inventory = {k: (shape, kind) for k, shape, kind in whosmat(parts["path"])}
    check(all(inventory.get(f"k{i}") == ((n, n), "sparse") for i in range(1, 10)), "parts_layout")
    keys = ["boundary", "nodes_mm"]
    if external:
        keys += ["elems", "parent", "changed", "frac"]
    data = loadmat(mesh["path"], variable_names=keys)
    check(data["nodes_mm"].shape == (n, 3) and data["boundary"].shape[1] == 3 and
          1 <= data["boundary"].min() <= data["boundary"].max() <= n, "boundary")
    if external:
        prior = next(iter(record["grids"].values()))
        ref = file_info(prior["mesh"], prior["mesh_sha"])
        original = loadmat(ref["path"], variable_names=["nodes_mm"])["nodes_mm"]
        actual = loadmat(region["path"])
        if "child" in actual:
            from remap6 import mapping
            anchor = record["info"]["anchor"]
            base, before = geometry(anchor)
            parent_file = file_info(base / "region.mat", before["region_sha"])
            prior_cells = loadmat(parent_file["path"])
            used = np.unique(prior_cells["elem"])-1
            check(np.array_equal(original[used], data["nodes_mm"][used]), "parent_nodes")
            child = np.flatnonzero(np.isin(data["parent"].ravel(), prior_cells["parent"].ravel()))
            check(np.array_equal(child+1, actual["child"].ravel()) and
                  np.array_equal(data["elems"][child], actual["elem"]) and
                  np.array_equal(data["parent"].ravel()[child], actual["parent"].ravel()), "child_cells")
            _, moving, _, volumes, fractions = mapping(prior_cells, data, child)
            check(moving.any() and np.array_equal(fractions, actual["original"]) and
                  np.allclose(volumes, actual["volume"].ravel(), rtol=0, atol=1.e-10), "child_support")
        else:
            compatible(actual, data, original, n)
    return dict(mesh=mesh, parts=parts, region=region), np.unique(data["boundary"])


def select_grid(record, level, external):
    if external is None:
        check(str(level) in record["grids"], "missing_refined_grid")
        return record["grids"][str(level)]
    check(external["ready"] is True and external["subject"] == record["info"]["subject"] and
          external["level"] == level and external["variant"] == "fresh" and
          external["parent_sha"] == record["info"]["static"]["mesh"], "external_grid_origin")
    return external


def describe(rows, points):
    numbers = []
    issues = []
    for row in rows:
        item, = [v for v in row["integrations"] if v["points"] == points]
        reasons = list(row["reasons"])
        if item["bone"] or item["outside"]:
            reasons.append("domain_conflict")
        if row["exact_ml"][2] > 1.e-9 or row["exact_ml"][5] > 1.e-9:
            reasons.append("voxel_conflict")
        if not reasons:
            check(abs(item["ml"]-row["target_ml"]) < 2 and
                  0 <= item["drift_mm"] < .5, "integration")
        numbers.append(dict(step_ml=row["step_ml"], target_ml=row["target_ml"],
                            realized_ml=None if reasons else item["ml"], reasons=reasons))
        issues.extend(f"{reason}:{row['step_ml']}" for reason in reasons)
    if not issues:
        ref = numbers[0]
        check(all(abs(r["target_ml"]-ref["target_ml"]-r["step_ml"]) < 1.e-8 for r in numbers),
              "target_steps")
        check(np.all(np.diff([r["realized_ml"] for r in sorted(numbers, key=lambda x:x["step_ml"])]) > 0),
              "step_order")
    return numbers, issues


def resolve(anchor, level, external_grid):
    folder, record = geometry(anchor)
    grid = select_grid(record, level, external_grid)
    if external_grid is not None and "supports" in grid:
        from remap6 import validate
        path = Path(grid["mesh"]).parent / anchor / grid["keys"][anchor] / "remap.json"
        info = p.pinned(path, grid["supports"][anchor])
        check(info["identity"]["geometry"] == p.sha(folder / "geometry.json") and
              p.digest(info["identity"]) == grid["keys"][anchor], "remap_source")
        folder, record = validate(record, grid, info, anchor)
    return folder, record, grid


def prepare(anchor, level, policy, contacts, *, points=4096, external_grid=None):
    """Только подготовка. При любом отказе отсутствуют вход решателя и оценка ΔZ."""
    result = dict(status="blocked", reasons=[], steps=[], request=None)
    try:
        check(type(level) is int and level in (1, 2), "level")
        check(type(points) is int and points in p.POINTS and policy in p.POLICIES, "rule")
        folder, record = geometry(anchor)
        result["steps"], reasons = describe(record["steps"], points)
        result["reasons"].extend(reasons)
        if contacts is None:
            result["reasons"].append("contacts_missing")
        folder, record, grid = resolve(anchor, level, external_grid)
        if external_grid is not None and "supports" in grid:
            result["steps"], reasons = describe(record["steps"], points)
            result["reasons"].extend(r for r in reasons if r not in result["reasons"])
        if result["reasons"]:
            return result
        subject = anchor[:2]
        check(contacts["subject"] == subject and contacts["level"] == level and
              contacts["mesh_sha"] == grid["mesh_sha"], "contact_origin")
        check(contacts["device"] == "Scorpion" and contacts["frequency"] == 100000, "device")
        check(all(contacts.get(k) is True for k in ("shown", "approved", "verified")),
              "contacts_unconfirmed")
        leads = contacts["leads"]
        ports = check_ports(leads, contacts["ports"])
        check_session(subject, leads, contacts["record_id"])
        check(subject != "U1" or "T3" not in leads or contacts.get("cut_resolved") is True,
              "unresolved_cut")
        region = file_info(folder / "region.mat", record["region_sha"])
        files, surface = grid_files(grid, region, record, external_grid is not None)
        files["pads"] = file_info(contacts["path"], contacts["sha"])
        check_pads(loadmat(files["pads"]["path"]), surface, len(ports))
        for i, row in enumerate(record["steps"]):
            s, = [v for v in row["integrations"] if v["points"] == points]
            files[f"step{i}"] = file_info(folder / s["file"], s["sha"])
        check(p.sha(p.CORE) == p.CORE_SHA, "core_version")
        request = dict(anchor=anchor, subject=subject, level=level, policy=policy, points=points,
                       column=p.POLICIES.index(policy)+1, device="Scorpion", frequency=100000,
                       study="VI", status=p.STATUS, record_id=contacts["record_id"], nodes=grid["nodes"],
                       leads=leads, ports=ports.tolist(), rho=RHO.copy(), files=files,
                       steps=list(STEPS), geometry=record["key"], root=str(p.ROOT),
                       confirmed=True, kernel=p.CORE_SHA, driver=p.sha(DRIVER),
                       adapter=p.sha(Path(__file__)))
        request["id"] = p.digest(request)
        result.update(status="ready", request=request)
    except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError, AssertionError) as error:
        result["reasons"].append(str(error) if type(error) is ValueError else type(error).__name__)
    return result


def decode(request, answer):
    """Проверка всех состояний перед возвратом передаточных сопротивлений, Ом и мОм."""
    check(request["id"] == p.digest({k: v for k, v in request.items() if k != "id"})
          == answer["id"] and answer["input_sha"] == p.digest(request), "answer_origin")
    check(request["device"] == "Scorpion" and request["frequency"] == 100000 and
          request["rho"] == RHO and request["confirmed"] is True and
          request["steps"] == list(STEPS) and len(answer["rows"]) == len(STEPS), "answer_protocol")
    leads = request["leads"]
    n = 2*len(leads)
    records = []
    for step, row in zip(STEPS, answer["rows"], strict=True):
        t = np.asarray(row["T"], dtype=float)
        qc = row["qc"]
        check(row["step_ml"] == step and t.shape == (n, n) and np.isfinite(t).all() and
              np.all(np.diag(t) > 0) and np.max(np.abs(t-t.T)) < 1.e-7 and
              0 <= qc["system_relative_residual"] < 1.e-7 and 0 <= qc["reciprocity_ohm"] < 1.e-7
              and qc["right_hand_sides"] == n and qc["factorizations"] == 1, "transfer_qc")
        z = np.diag(t[1::2, ::2])
        if step == 0:
            baseline = z
        for lead, value, delta in zip(leads, z, 1000*(z-baseline), strict=True):
            records.append(dict(lead=lead, step_ml=step, z_ohm=float(value), dz_mohm=float(delta)))
    return records
