"""VII. Перенос проверенных состояний на дополнительную сетку без вычисления поля."""
from copy import deepcopy
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.io import loadmat, savemat

from size import protocol6 as p
from runner7 import adapter7 as base
from motion7 import api7, xy7

HERE = Path(__file__).resolve().parent
VI = HERE.parent
PRIVATE = HERE / "private"
DRIVER = base.DRIVER
check = p.check
FAMILY = {"U1": "back100", "U3": "side60"}
PINS = {"bind6.py": "4ce144330ddac145392536022b49776122cbf08eb7f4e535d2a125e74347f49f",
        "nested6.py": "bd8fec841f3ccc13eb72053fd5d7462881b8feb4ff106b2ea97611e7e0bee6d1"}
CONNECTED = "5c354a3f0b4cf4b9ead8657120d97fffb7e861e44fb8c16db14a26b57fc0935c"


def _connected(src):
    return src["subject"] == "U3" and src["leads"] == ["B60", "A22"]


def _pad_manifest(src):
    if _connected(src):
        return "connected.json"
    if len(src["ports"]) > 4*len(src["leads"]):
        return "passive.json"
    return "report.json"


def _connected_pad(src, root, proposals):
    # pair() может записывать файлы поставщика. Здесь только чтение готового паспорта.
    pad = p.read(root/"pads/connected.json")
    check(src["record_id"] and src["record_id"].endswith("/006")
          and pad["program"] == CONNECTED and pad["verified"] is True
          and pad["subject"] == "U3" and pad["mesh_sha"] == p.read(root/"ready.json")["sha"]
          and pad["contacts"] == p.digest({key:proposals[key] for key in src["leads"]})
          and Path(pad["path"]) == root/"pads/connected.mat"
          and all(src[key]==pad[key] for key in ("leads","record_id","ports","device",
                                                 "frequency","level")), "connected_origin")
    base._file(pad)
    return pad


def _scope(src, dst):
    for r in (src, dst):
        base._identity(r, "VI")
    check((src["subject"]=="U1" and "R100" in src["leads"]) or
          (src["subject"]=="U3" and "B60" in src["leads"]), "remesh_subject")
    changed = {"nodes", "files", "id"}
    check(set(src) == set(dst) and all(src[k] == dst[k] for k in src.keys() - changed)
          and src["files"].keys() == dst["files"].keys(), "changed_conditions")
    family = FAMILY[src["subject"]]
    root = VI / "focus6/private" / family / f"L{src['level']}"
    check(all(Path(dst["files"][k]["path"]) == root / (k + ".mat")
              for k in ("mesh", "parts")) and src["id"] != dst["id"], "wrong_focus")
    return family, root


def _positions(r, xyz):
    data = loadmat(r["files"]["pads"]["path"])
    terms = data["terminal"].ravel()
    check(data["zc"].item() == .01, "contact_impedance")
    area, centre = [], []
    for j in range(1, len(terms)+1):
        ids = data[f"nodes{j}"].ravel()
        mat = data[f"mass{j}"]
        weights = np.asarray(mat.sum(axis=1)).ravel()
        check(ids.min() > 0 and ids.max() <= len(xyz) and
              len(ids) == len(weights) and np.all(weights > 0), "contact_support")
        area.append(weights.sum() * 1.e4)
        centre.append(xyz[ids-1].T @ weights / weights.sum())
    area = np.array(area)
    check(np.max(abs(area-data["area_mm2"].ravel())) < 1.e-4, "contact_area")
    return terms, area, np.array(centre)


def _mapping(old, new, x, y):
    """Индекс исходной строки для каждой строки новой области, без интерполяции."""
    n = len(old["elem"])
    check(n > 0 and old["elem"].shape == new["elem"].shape == (n,4), "split_region")

    def coords(region, xyz):
        t = region["elem"]
        check(t.dtype.kind in "iu" and t.min() > 1 and t.max() <= len(xyz), "region_indices")
        points = xyz[t-1]
        check(np.isfinite(points).all(), "region_coordinates")
        # Порядок вершин определяет, куда попадают точки квадратуры.
        return np.ascontiguousarray(points, dtype="<f8").reshape(n,12).view("V96").ravel()

    a, b = coords(old,x), coords(new,y)
    check(len(np.unique(a)) == len(np.unique(b)) == n, "duplicate_cells")
    if np.array_equal(a,b):
        order = np.arange(n)
    else:
        _, target, source = np.intersect1d(b,a,assume_unique=True,return_indices=True)
        check(len(target) == n, "changed_cells")
        order = np.empty(n, dtype=np.int64)
        order[target] = source
    check(np.array_equal(a[order], b) and
          np.array_equal(old["parent"].ravel()[order], new["parent"].ravel())
          and np.array_equal(old["original"][order], new["original"])
          and np.allclose(old["volume"].ravel()[order], new["volume"].ravel(),
                          atol=1.e-10, rtol=0), "changed_region")
    return order


def _counts(f):
    return loadmat(f["path"], variable_names=["counts"])["counts"]


def _state_files_match(src, dst, order):
    identity = np.array_equal(order, np.arange(len(order)))
    for j in range(len(p.STEPS)):
        a,b = (r["files"][f"step{j}"] for r in (src, dst))
        if not identity or a["sha"] != b["sha"]:
            old,new = _counts(a),_counts(b)
            check(old.dtype == new.dtype == np.uint16 and
                  np.array_equal(old[order], new), "changed_VI_counts")
    return identity


def _fingerprint(src, dst, root):
    # Проверки больших MAT повторяются при смене файлов. MATLAB независимо проверяет SHA.
    paths = {Path(f["path"]) for r in (src,dst) for f in r["files"].values()}
    paths.update(root / name for name in ("ready.json","parts.json","pads/report.json"))
    paths.add(root/"pads"/_pad_manifest(src))
    if _connected(src):
        paths.update((VI/"contacts3/private/patches.json", VI/"focus6/connected6.py"))
    parts = p.read(root/"parts.json")
    anchor = src["anchor"]
    paths.add(root/anchor/parts["keys"][anchor]/"remap.json")
    parent = (VI/"private/nested"/(src["subject"]+"_all_L1") if src["level"] == 1
              else root.parent / "L1")
    paths.update((parent/"mesh.mat", parent/"ready.json"))
    return tuple((str(path), s.st_size, s.st_mtime_ns, s.st_ino)
                 for path in sorted(paths) for s in (path.stat(),))


@lru_cache(maxsize=32)
def _bind(original_bytes, corrected_bytes, signature):
    from focus6 import bind6
    src, dst = json.loads(original_bytes), json.loads(corrected_bytes)
    family, root = _scope(src, dst)
    check(p.sha(bind6.__file__) == PINS["bind6.py"] and
          p.sha(bind6.geom.__file__) == PINS["nested6.py"], "focus_version")
    if _connected(src):
        from focus6 import connected6
        check(p.sha(connected6.__file__) == CONNECTED, "connected_version")
        pad = _connected_pad(src, root, bind6.pack6.proposals("U3"))
        rebuilt, _ = connected6.connected(src,pad)
    else:
        check(set(src["leads"]) <= set(bind6.geom.FAMILIES[family][1]), "focus_leads")
        rebuilt, _ = bind6.corrected(src,family)
    check(p.encode(rebuilt) == corrected_bytes, "corrected_request_mismatch")
    for f in src["files"].values():
        base._file(f)
    x,y = (loadmat(r["files"]["mesh"]["path"], variable_names=["nodes_mm"])["nodes_mm"]
           for r in (src,dst))
    old,new = (loadmat(r["files"]["region"]["path"]) for r in (src,dst))
    order = _mapping(old,new,x,y)
    same = _state_files_match(src,dst,order)
    t0,a0,c0 = _positions(src,x)
    t1,a1,c1 = _positions(dst,y)
    check(np.array_equal(t0,t1), "changed_terminals")
    da = float(np.max(np.abs(a0-a1)))
    dc = float(np.max(np.linalg.norm(c0-c1,axis=1)))
    check(da < 1.e-4 and dc < 1.e-5, "changed_contacts")
    check(signature == _fingerprint(src,dst,root), "files_changed")
    meta = dict(family=family, cells=len(order), reordered=int(np.count_nonzero(order!=np.arange(len(order)))),
                order_sha=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
                contacts=len(t0), area_error_mm2=da, centre_error_mm=dc,
                verified_steps=len(p.STEPS), grid_sha=p.sha(root/"ready.json"),
                parts_sha=p.sha(root/"parts.json"), pad_manifest=_pad_manifest(src),
                pads_sha=p.sha(root/"pads"/_pad_manifest(src)))
    return None if same else order, meta


def _store(counts):
    # Детерминированный MAT без метки времени. Существующий файл не заменяется.
    stream = BytesIO()
    savemat(stream, {"counts":counts})
    raw = b"MATLAB 5.0 MAT-file, VII reordered counts".ljust(116,b" ") + stream.getvalue()[116:]
    digest = hashlib.sha256(raw).hexdigest()
    PRIVATE.mkdir(exist_ok=True, parents=True)
    file = PRIVATE / (digest+".mat")
    if not file.exists():
        with NamedTemporaryFile(dir=PRIVATE,delete=False) as tmp:
            tmp.write(raw)
        temp = Path(tmp.name)
        try:
            file.hardlink_to(temp)
        except FileExistsError:
            pass
        finally:
            temp.unlink(missing_ok=True)
    check(p.sha(file)==digest and np.array_equal(counts, _counts(dict(path=str(file)))),
          "remap_readback")
    return dict(path=str(file),sha=digest)


def _geometry(src, geo):
    check(isinstance(geo,dict) and geo.get("block") in api7.BLOCKS, "missing_motion")
    args = (src["anchor"],src["level"],"all",src["points"])
    block = geo["block"]
    expected = (xy7.prepare_xy7(*args,.25) if block=="xy" and src["subject"]=="U1"
                else api7.prepare7(*args,block))
    check(p.digest(geo) == p.digest(expected), "motion_origin")
    return expected


def make7(original_request6, corrected_request6, geometry7):
    """Исходный VI, проверенный дополнительный VI и исходная геометрия group7.geometry."""
    src, dst = original_request6, corrected_request6
    _, root = _scope(src,dst)
    geo = _geometry(src,geometry7)
    r = base.make7(src,geo)
    check(r["group"]=="all" and all(p.sha(VI/"focus6"/name)==h for name,h in PINS.items()),
          "scope_version")
    order, proof = _bind(p.encode(src),p.encode(dst),_fingerprint(src,dst,root))
    files = {k:deepcopy(dst["files"][k]) for k in ("mesh","parts","pads","region")}
    for j,step in enumerate(r["steps"]):
        f = r["files"][f"step{j}"]
        if step["shared6"]:
            f = deepcopy(dst["files"][f"step{p.STEPS.index(step['dh_ml'])}"])
        elif order is not None:
            f = _store(_counts(f)[order])
        files[f"step{j}"] = f
    remapped = [dict(step,**files[f"step{i}"]) for i,step in enumerate(geo["steps"])]
    steps = base._states(dst, dict(steps=remapped), files, geo["block"])
    check(len(steps)==len(r["steps"]) and all(
        a["key"]==b["key"] and abs(a["volume_ml"]-b["volume_ml"]) < base.VOLUME_EPS
        for a,b in zip(steps,r["steps"],strict=True)), "motion_volume")
    source_id = r.pop("id")
    r.update(files=files, steps=steps, nodes=dst["nodes"], parent_id=dst["id"],
             input6_sha=p.digest(dst), remesh7=dict(proof, program=p.sha(__file__),
             original_id=src["id"],original_sha=p.digest(src), original7_id=source_id,
             motion_sha=p.digest(geo), corrected_id=dst["id"], corrected_sha=p.digest(dst)))
    r["id"] = p.digest(r)
    return r


def _receipt(r):
    meta = r.get("remesh7")
    check(meta and meta["family"]==FAMILY.get(r["subject"]) and meta["program"]==p.sha(__file__)
          and meta["corrected_id"]==r["parent_id"] and meta["corrected_sha"]==r["input6_sha"]
          and meta["original_id"]!=r["parent_id"], "remesh_origin")


def decode7(request7, result):
    """Плоские строки в формате runner7.adapter7.decode7."""
    _receipt(request7)
    return base.decode7(request7,result)


def compare6(request6, answer6, request7, answer7):
    """Сверка с ответом на дополнительной сетке VI, включая все элементы T."""
    _receipt(request7)
    check(all(request6[k]==request7[k] for k in ("anchor","level","nodes","leads","record_id",
          "ports","policy","points","geometry")) and all(request6["files"][k]==request7["files"][k]
          for k in ("mesh","parts","pads","region")), "not_corrected_parent")
    return base.compare6(request6,answer6,request7,answer7)
