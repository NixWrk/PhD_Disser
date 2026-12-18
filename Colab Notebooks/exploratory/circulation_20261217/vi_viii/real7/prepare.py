"""СКТ3.5. Доли тканей по 4D-КТ для статической модели VI, без расчёта поля."""
# ruff: noqa: E402
import argparse
import ctypes
import os
import platform
import sys
import time
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
VI = HERE.parent
OUT = HERE / "private"
PARENTS = VI / "weekend/private/parents.json"
TRANS = VI / "transitions7"
sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
sys.path[:0] = [str(TRANS), str(VI / "size"), str(VI)]
import inputs7 as src
import geometry7 as geo
import geometry6 as six
import psutil
from threadpoolctl import threadpool_limits
from scipy.io import loadmat
from size import kernel
from motion7.api7 import validate_counts
from inputs7 import check, close, np, nib, sha, read, encode, digest, STATUS

p, d = kernel.p, six.d
POINTS = p.POINTS
ANCHORS = tuple(k for k in p.ANCHORS if k.startswith(("U1_", "U2_")))
RELEASE = "389dce95b06c5677f86d950fd0023d3e79b7958fccabea252a1f2477ce0be838"
LIB = VI / "motion7/private/occupancy7.dll"
SERIAL = "75b01a979ed56513fce66143ba6eb5194b0e36ecba0130e49c1fda2344832772"
check(src.HERE == TRANS and Path(geo.__file__) == TRANS / "geometry7.py" and
      Path(six.__file__) == VI / "size/geometry6.py", "imports")


def budget():
    proc = psutil.Process()
    mem = proc.memory_info()
    peak = getattr(mem, "peak_wset", mem.rss)
    check(peak < 4_000_000_000 and psutil.virtual_memory().available > 5_000_000_000,
          "memory_limit")
    return round(peak / 1e6)


def library():
    check(sha(LIB) == SERIAL and b"vcomp" not in LIB.read_bytes().lower(), "serial_dll")
    lib = ctypes.CDLL(str(LIB))
    for f in (lib.sample, lib.atlas):
        f.argtypes = [ctypes.c_int] + [ctypes.c_void_p]*7
        f.restype = None
    return lib


def inventory(parents=PARENTS):
    """Запросы подтверждают происхождение геометрии. Сигналы не читаются."""
    stamp = sha(parents)
    rows = p.pinned(parents, stamp)
    check(rows and len({r["batch_id"] for r in rows}) == len(rows), "batch_ids")
    grids = {a: {} for a in ANCHORS}
    for r in rows:
        folder = Path(r["folder"]).resolve(strict=True)
        check(folder.is_relative_to(VI), "nonlocal_parent")
        req = p.pinned(folder / "request.json", r["request_sha"])
        accepted = p.pinned(folder / "accepted.json", r["accepted_sha"])
        check(accepted["input"] == r["request_sha"] == digest(req) and
              req["id"] == digest({k: v for k, v in req.items() if k != "id"}), "parent_id")
        anchor, q, lev = req["anchor"], req["points"], req["level"]
        check(anchor in ANCHORS and anchor[:2] == req["subject"] and
              all(req[k] == r[k] for k in ("subject", "anchor", "points", "level", "policy"))
              and lev in (1, 2) and q in POINTS and req["policy"] in p.POLICIES and
              req["column"] == p.POLICIES.index(req["policy"])+1 and req["study"] == "VI"
              and req["device"] == "Scorpion" and req["frequency"] == 100000 and
              req["confirmed"] is True and req["steps"] == list(p.STEPS)
              and req["status"] == STATUS and req["kernel"] == p.CORE_SHA, "parent_protocol")
        files = req["files"]
        mesh = files["mesh"]
        key = (lev, mesh["sha"], q)
        spec = dict(mesh=mesh, region=files["region"], zero=files["step0"], geometry=req["geometry"])
        check(grids[anchor].setdefault(key, spec) == spec, "mixed_geometry")
    check(all({k[2] for k in g} == set(POINTS) for g in grids.values()), "missing_points")
    return grids, stamp, len(rows)


def cycles():
    pub = p.pinned(TRANS / "checks.json", RELEASE)
    data = p.pinned(TRANS / "private/frames.json", pub["frames_sha"])
    check(pub["status"] == data["status"] == STATUS and
          sha(src.__file__) == data["reader"] == pub["reader_sha"] and
          sha(geo.__file__) == pub["geometry_sha"] and
          pub["input_digest"] == data["input_digest"] == digest(data["sources"]) and
          src.verify_prior() == data["dependencies"] and
          all(sha(TRANS / k) == pub["tables"][k] for k in ("frames.csv", "screen.csv", "transitions.csv")),
          "transitions_release")
    frames = data["frames"]
    check(len(frames) == 27 and set(data["anchors"]) == set(ANCHORS), "phase_count")
    return data, pub


def states(anchor, data, pub):
    """Фиксируем одну привязку к статической КТ на весь фрагмент R–R."""
    a = data["anchors"][anchor]
    group = [r for r in data["frames"] if f"{r['subject']}_R{r['rr']}" == anchor]
    ref = group[0]
    idx, pct, interval = p.ANCHORS[anchor]
    check((ref["index"], ref["pct"]) == (idx, pct) and ref["sha"] == a["phase"]["mask"] and
          abs(interval-ref["rr_ms"]) < .0001, "anchor_phase")
    screen = {r["pair"]: r for r in src.ph.read(TRANS / "screen.csv")}
    pairs = {r["pair"] for r in src.ph.read(TRANS / "transitions.csv")
             if r["pair"].startswith(anchor+"_") and int(r["steps"]) == 1}
    real, approx = [], []
    for left, right in zip(group, group[1:]):
        pair = geo.token(left["subject"], left["rr"], left["pct"], right["pct"])
        items = geo.batch(left, right, a["center"]+geo.diff(ref, left))
        check(pair in pairs and right["index"] == left["index"]+1 and
              digest(items) == pub["packets"][pair] and len(items) == 38, "pair_digest")
        pairs.remove(pair)
        for frame, variant in ((left, "native_0"), (right, "native_VTRD")):
            item = items[variant]
            close(item["center_mm"], a["center"]+geo.diff(ref, frame))
            close(np.array(item["source_lps_to_static_lps"])[:3, 3], np.subtract(a["center"], ref["center"]))
            check(screen[pair][variant] == "clear" and frame["sha"] == item["source_sha256"],
                  "real_phase_conflict")
            if frame is right or not real:
                real.append((dict(key=f"{anchor}_{frame['pct']}", index=frame["index"], pct=frame["pct"],
                                  pair=None, variant="native"), item, "clear"))
        for variant, item in items.items():
            meta = dict(key=pair+"__"+variant, pair=pair, variant=variant,
                        index=right["index"], pct=right["pct"])
            approx.append((meta, item, screen[pair][variant]))
    check(not pairs and len(real) == len(group), "adjacency")
    return group, real, approx


class Envelope(d.Domain):
    """Ограничивающие полупространства IV для всех допустимых состояний R–R."""
    def __init__(self, group, rows):
        self.masks = {r["index"]: src.mask_data(r) for r in group}
        self.items = {meta["key"]: (0, None, item) for meta, item, flag in rows if flag == "clear"}
        self.vertices = {}
        for i, (mask, _) in self.masks.items():
            surface = np.argwhere(mask & ~six.ndimage.binary_erosion(mask))
            self.vertices[i] = surface[six.ConvexHull(surface).vertices]

    def hull(self, index):
        return self.vertices[index]

    def transform(self, rr, item):
        return np.array(item["source_lps_to_static_lps"]) @ self.masks[item["source"]][1]


def base_data(subject):
    paths, folder, _, proof, _ = six.src.static(subject)
    zones = p.pinned(d.two.base.WORK / "zones.local.json", d.two.base.ZONES)
    job, = [r for r in zones["jobs"] if r["subject"] == subject]
    check(job["mesh_sha"] == proof["mesh"] and job["frac_sha"] == proof["fractions"] and
          sha(job["zones"]) == job["zones_sha"], "static_identity")
    old = loadmat(folder / "fractions_q4096.mat", variable_names=["fractions"])["fractions"]
    zone = loadmat(job["zones"], variable_names=["zone"])["zone"].ravel()
    mesh = folder / "mesh.mat"
    return proof, paths, mesh, old, zone


def support(model, reg, mesh, old, zone):
    """L0. Прежние строки VI, затем все дополнительные кандидаты в порядке родителей."""
    xyz, fractions, elem, parents = six.l0_support(mesh, model.box, old)
    ids = reg["parent"].ravel()-1
    extra_ids = np.flatnonzero(~np.isin(parents, ids))
    extra = parents[extra_ids]
    check(not np.any(zone[extra]) and not np.any(fractions[extra_ids, 3]), "extra_zone")
    ref = loadmat(mesh, variable_names=["nodes_mm"])["nodes_mm"]
    check(np.array_equal(reg["original"], old[ids]), "original6")
    vertices = d.array(np.concatenate([ref[reg["elem"]-1], xyz[extra_ids]]))
    volume = np.linalg.det(vertices[:, 1:]-vertices[:, :1])/6000
    check(volume.min() > 0, "orientation")
    n = len(ids)
    close(volume[:n], reg["volume"].ravel(), 1.e-10)
    ext = dict(elem=np.vstack((reg["elem"], elem[extra_ids]+1)),
               original=np.vstack((reg["original"], fractions[extra_ids])),
               volume=np.r_[reg["volume"].ravel(), volume[n:]], parent=np.r_[ids, extra]+1)
    return ext, vertices, ref


def actual_cells(mesh, ext, ref, n):
    """Проверяем все потомки L0, в том числе за пределами исходной области VI."""
    from remap6 import mapping
    pick = np.flatnonzero(np.isin(mesh["parent"].ravel(), ext["parent"]))
    old, split, xyz, volumes, original = mapping(ext, mesh, pick)
    used = np.unique(ext["elem"])-1
    check(np.array_equal(ref[used], mesh["nodes_mm"][used]) and not (old[split] < n).any(),
          "base_cells_changed")
    order = np.lexsort((*xyz.mean(1).T, old))
    close(volumes[order[:n]], ext["volume"][:n], 1.e-10)
    volumes[order[:n]] = ext["volume"][:n]
    reg = dict(parent=ext["parent"][old[order]], volume=volumes[order], original=original[order])
    check(not reg["original"][n:, 3].any(), "additional_static_heart")
    return reg, d.array(xyz[order]), dict(elem=mesh["elems"][pick[order]], child=pick[order]+1)


def verify_grids(grids, base, rec, extended, ref):
    """Сверка каждой сетки до объединения одинаковых геометрических задач."""
    mappings = {}
    common = None
    for (lev, stamp, q), spec in grids.items():
        check(spec["region"]["sha"] == rec["region_sha"] == sha(spec["region"]["path"]) and
              spec["geometry"] == rec["key"], "region_link")
        zero = rec["steps"][0]["integrations"][POINTS.index(q)]
        check(sha(spec["zero"]["path"]) == zero["sha"] == spec["zero"]["sha"] ==
              sha(base / zero["file"]), "zero_link")
        if stamp not in mappings:
            path = Path(spec["mesh"]["path"]).resolve(strict=True)
            check(path.is_relative_to(VI) and sha(path) == stamp, "mesh_digest")
            mesh = loadmat(path, variable_names=["nodes_mm", "elems", "parent", "changed", "frac"])
            region, xyz, mapping = actual_cells(mesh, extended, ref, rec["support_count"])
            del mesh
            if common is None:
                common, coords = region, xyz
            else:
                check(np.array_equal(coords, xyz) and all(np.array_equal(region[k], common[k])
                      for k in region), "different_coverage")
            mappings[stamp] = mapping
            budget()
    return common, coords, mappings


def setup(anchor, data, pub, grids):
    print(anchor, "Подготовка области", flush=True)
    base, rec = kernel.geometry(anchor)
    info = rec["info"]
    a = data["anchors"][anchor]
    check(sha(base / "geometry.json") == a["sha"] and sha(base / "region.mat") == rec["region_sha"]
          and info["phase"] == a["phase"] and info["dependencies"] == six.src.sources() and
          info["versions"] == pub["versions"] == dict(python=platform.python_version(),
          numpy=np.__version__, scipy=six.scipy.__version__, nibabel=nib.__version__), "geometry6")
    group, real, approx = states(anchor, data, pub)
    model = Envelope(group, real+approx)
    reg = loadmat(base / "region.mat")
    proof, paths, mesh, old, zone = base_data(anchor[:2])
    check(proof == info["static"] and proof["masks"] == a["static"], "static6")
    ext, xyz, ref = support(model, reg, mesh, old, zone)
    del old, zone
    print(anchor, len(reg["elem"]), len(xyz), "ячеек, пик", budget(), "МБ", flush=True)
    ext, xyz, mapping = verify_grids(grids, base, rec, ext, ref)
    del ref
    static = six.m.static_map(paths)
    close(static["center"], a["center"])
    print(anchor, "Сетки проверены, пик", budget(), "МБ", flush=True)
    return model, ext, xyz, static, real, approx, mapping, rec

def integral(mask):
    """Таблица числа занятых вокселей для точной отсечки пустых и полных ячеек."""
    a = np.zeros(np.add(mask.shape, 1), np.int32)
    a[1:, 1:, 1:] = mask
    for ax in range(3):
        a.cumsum(ax, dtype=np.int32, out=a)
    return a


def classify(coords, table):
    """Пограничные ячейки всегда остаются для прямой квадратуры."""
    if table is None:
        full = (np.sum(coords**2, axis=2).max(1) < 1-1.e-10)
        # Отделяющая плоскость нормальна к вектору из начала в центр ячейки.
        v = coords.mean(1)
        partial = (np.einsum("nik,nk->ni", coords, v).min(1) <= np.linalg.norm(v, axis=1)+1.e-10)
        return full, partial & ~full
    lo = np.floor(coords.min(1)+.5-1.e-8).astype(int)
    hi = np.floor(coords.max(1)+.5+1.e-8).astype(int)+1
    limit = np.subtract(table.shape, 1)
    x, y, z = np.clip(lo, 0, limit).T
    i, j, k = np.clip(hi, 0, limit).T
    n = (table[i, j, k] - table[x, j, k] - table[i, y, k] - table[i, j, z]
         + table[x, y, k] + table[x, j, z] + table[i, y, z] - table[x, y, z])
    full = n == np.prod(hi-lo, axis=1)
    return full, (n > 0) & ~full


class Sampling:
    def __init__(self, model, ext, xyz, static):
        self.model, self.xyz = model, xyz
        self.lib, self.weights = library(), d.sobol()
        self.lookup = np.empty((len(xyz), 4096), np.uint8)
        counts = np.zeros((len(xyz), 2, 2, 6), np.int32)
        coords = d.array(nib.affines.apply_affine(np.linalg.inv(static["affine"]), xyz))
        d.invoke(self.lib.atlas, coords, self.weights, d.array(static["labels"], np.uint8),
                 d.array(static["nearest"], np.uint8), d.array(static["labels"].shape, np.int32),
                 self.lookup, counts)
        counts[:, 1] += counts[:, 0]
        self.conflicts = counts[:, 1, 0, [2, 5]].sum(1)
        counts[:, :, :, 0] += counts[:, :, :, 5]
        check(np.array_equal(counts[:, 1, 0, :5], ext["original"]*4096), "static_atlas")
        counts[:, :, 0, 0] += counts[:, :, 0, 3]
        counts[:, :, :, 3] = 0
        self.base = counts[:, :, :, :5]
        check(np.all(self.base.sum(3) == np.array(POINTS)[None, :, None]), "base_partition")
        self.moments = np.einsum("ij,njk->nik", np.stack([self.weights[:q].sum(0)
                                                         for q in POINTS]), xyz)
        self.table = lru_cache(maxsize=2)(lambda i: integral(model.masks[i][0]))

    def sample(self, item, exhaustive=False):
        if item["form"] == "native":
            transform = self.model.transform(0, item)
            coords = d.array(nib.affines.apply_affine(np.linalg.inv(transform), self.xyz))
            mask = self.model.masks[item["source"]][0].view(np.uint8)
            dims = d.array(mask.shape, np.int32)
            table = self.table(item["source"])
        else:
            # Q = L Lᵀ. В строковой записи условие принадлежности имеет вид |(x-c)L|² ≤ 1.
            coords = d.array((self.xyz - item["center_mm"]) @ np.linalg.cholesky(item["Q_mm_inv2"]))
            mask = np.empty(1, np.uint8)
            dims, table = np.zeros(3, np.int32), None
        full, part = classify(coords, table)
        if exhaustive:
            full[:] = False
            part[:] = True
        check(not self.conflicts[full].any(), "solid_conflict")
        out = np.zeros((len(self.xyz), 2, 11))
        out[full, :, 8:] = self.moments[full]
        out[full, :, :6] = self.base[full][:, :, :, d.DYNAMIC].reshape(-1, 2, 6)
        if part.any():
            sub = np.zeros((int(part.sum()), 2, 11))
            d.invoke(self.lib.sample, coords[part], self.weights, mask, dims,
                     self.lookup[part], self.xyz[part], sub)
            sub[:, 1] += sub[:, 0]
            out[part] = sub
        check(np.array_equal(out[:, :, :3].sum(2), out[:, :, 3:6].sum(2)), "policy_heart")
        return out

def source_stamp():
    """Версии методов интегрирования. Опись принятых сеток проверяется отдельно."""
    import inspect
    import hashlib
    methods = (states, Envelope, base_data, support, actual_cells, verify_grids, setup,
               library, integral, classify, Sampling, integrate, compute)
    return hashlib.sha256("".join(map(inspect.getsource, methods)).encode()).hexdigest()


def array_stamp(a):
    import hashlib
    x = np.ascontiguousarray(a)
    return dict(shape=list(x.shape), dtype=x.dtype.str, sha=hashlib.sha256(x).hexdigest())


def integrate(sampler, ext, n, item, validate=False):
    out = sampler.sample(item)
    if validate:
        full = sampler.sample(item, exhaustive=True)
        check(np.array_equal(out[:, :, :8], full[:, :, :8]), "fast_counts")
        close(out[:, :, 8:], full[:, :, 8:], 1.e-6)
    for i, q in enumerate(POINTS):
        z = out[:, i]
        reasons = []
        if z[:, 6].any():
            reasons.append("bone")
        if z[:, 7].any():
            reasons.append("outside")
        occ = z[:, :6].reshape(-1, 2, 3)/q
        heart = occ[:, 0].sum(1)
        ml = float(ext["volume"] @ heart)
        check(ml > 0, "empty_mask")
        center = ext["volume"] @ z[:, 8:]/(ml*q)
        drift = float(np.max(np.abs(center-item["center_mm"])))
        if abs(ml-item["volume_ml"]) >= 2 or drift >= .5:
            reasons.append("integration")
        counts = (six.fractions(sampler.base[:, i]/q, occ, heart)*q).astype(np.uint16)
        measured = validate_counts(counts, ext, q, sampler.base[:, i, 0, 2])
        close(ml, measured, 1.e-8)
        tail = counts[n:, 0, 3]
        yield q, counts, dict(actual_ml=measured, target_ml=item["volume_ml"], drift_mm=drift,
                              extra_hits=int(tail.sum()), extra_cells=int(np.count_nonzero(tail)),
                              extra_ml=float(ext["volume"][n:] @ (tail/q)), reasons=reasons)


def compute(anchor, data, pub, grids, mode):
    start = time.perf_counter()
    model, ext, xyz, static, real, approx, mapping, rec = setup(anchor, data, pub, grids)
    n = rec["support_count"]
    meta = dict(anchor=anchor, release=RELEASE, serial=SERIAL, methods=source_stamp(),
                vi=data["anchors"][anchor]["sha"], status=STATUS, xyz=array_stamp(xyz),
                arrays={k: array_stamp(v) for k, v in ext.items()})
    root = OUT / anchor / digest(meta)
    root.mkdir(exist_ok=True, parents=True)
    d.write(root / "identity.json", encode(meta))
    sampler = None
    checked = set()
    converted = 0
    saved = {}
    rows = []
    for pos, (spec, item, flag) in enumerate(real + (approx if mode != "real" else [])):
        packet = dict(**spec, screen=flag, values={})
        rows.append(packet)
        if flag != "clear":
            continue
        if spec["variant"] in ("native_0", "native_VTRD"):
            # В точности та же маска при той же привязке к статической КТ.
            ref, v = saved[item["source"]]
            close(ref["source_lps_to_static_lps"], item["source_lps_to_static_lps"], 1.e-10)
            check(ref["source_sha256"] == item["source_sha256"], "native_alias")
            packet["values"] = v
            continue
        name = spec["key"]
        note = root / (name+".json")
        if note.exists():
            record = read(note)
            check(record["item"] == digest(item) and record["sha"] == digest(record["values"]),
                  "cache_source")
            for z in record["values"].values():
                check(sha(root / z["file"]) == z["sha"], "cache_file")
            packet["values"] = record["values"]
        else:
            check(mode != "reuse", "missing_cache")
            if sampler is None:
                sampler = Sampling(model, ext, xyz, static)
            validate = item["form"] not in checked
            for q, counts, metrics in integrate(sampler, ext, n, item, validate):
                f = root / f"{name}_{q}.mat"
                stamp = d.mat(f, counts=counts)
                check(np.array_equal(loadmat(f)["counts"], counts), "cache_readback")
                packet["values"][str(q)] = dict(metrics, file=f.name, sha=stamp)
            checked.add(item["form"])
            d.write(note, encode(dict(item=digest(item), values=packet["values"],
                                      sha=digest(packet["values"]))))
            converted += 1
        if spec["pair"] is None:
            saved[spec["index"]] = (item, packet["values"])
        if pos == 0:
            for (lev, stamp, q), g in grids.items():
                v = packet["values"][str(q)]
                counts = loadmat(root / v["file"])["counts"]
                check(not v["reasons"] and not v["extra_hits"] and
                      np.array_equal(counts[:n], loadmat(g["zero"]["path"])["counts"]), "zero_VI")
                if q == 4096:
                    check(np.all(counts[n:] == ext["original"][n:, None, :]*q), "extra_zero")
        if pos < len(real) or pos % 40 == 0:
            print(anchor, name, round(time.perf_counter()-start, 1), "с", budget(), "МБ", flush=True)
        budget()
    print(anchor, "Новых интегрирований", converted, "записей", len(rows), flush=True)
    return root, ext, mapping, rows, n


def selected_cells(root, ext, rows, n):
    """Минимальное дополнение по родителям для двух вложенных квадратур."""
    parent = ext["parent"]
    keep = np.arange(len(parent)) < n
    seen = set()
    for row in rows:
        for val in row["values"].values():
            if val["reasons"] or not val["extra_hits"] or val["sha"] in seen:
                continue
            path = root / val["file"]
            check(sha(path) == val["sha"], "coverage_file")
            tail = loadmat(path)["counts"][n:, 0, 3]
            check(int(tail.sum()) == val["extra_hits"], "support_loss")
            keep[n:] |= tail > 0
            seen.add(val["sha"])
    return np.isin(parent, parent[keep])


def mat_file(path, **arrays):
    stamp = d.mat(path, **arrays)
    readback = loadmat(path)
    for k, v in arrays.items():
        check(readback[k].dtype == v.dtype and np.array_equal(readback[k], np.atleast_2d(v)),
              "MAT_readback")
    return dict(path=str(path), sha=stamp)


def original_prefix(reg, base, n):
    check(len(base["elem"]) == n and len(reg["elem"]) >= n
          and not reg["original"][n:, 3].any(), "prefix_length")
    for k in ("elem", "original", "parent", "volume", "child"):
        if k in base:
            a = base[k].ravel() if k in ("parent", "volume", "child") else base[k]
            check(np.array_equal(reg[k][:n], a), "prefix_"+k)


def collect(root, ext, rows, n, take, expanded):
    prepared = {}
    saved, bone = {}, {}
    folder = root / ("add_" + digest(array_stamp(take))[:16] if expanded else "vi")
    folder.mkdir(exist_ok=True)
    for q in POINTS:
        blocks = {}
        for r in rows:
            group = "real" if r["pair"] is None else "approx"
            block = blocks.setdefault(group, dict(steps=[], rejected=[]))
            meta = {k: r[k] for k in ("key", "pair", "variant", "pct", "index")}
            if r["screen"] != "clear":
                block["rejected"].append(dict(meta, reasons=[r["screen"]]))
                continue
            v = r["values"][str(q)]
            reasons = list(v["reasons"])
            if not expanded and v["extra_hits"]:
                reasons.append("outside_VI_support")
            item = dict(meta, **{k: v[k] for k in ("extra_hits", "extra_cells", "extra_ml",
                                                   "actual_ml", "target_ml", "drift_mm")})
            if reasons:
                block["rejected"].append(dict(item, reasons=reasons))
                continue
            if v["sha"] not in saved:
                f = root / v["file"]
                check(f.parent == root and sha(f) == v["sha"], "source_digest")
                counts = loadmat(f)["counts"]
                check(not counts[~take, 0, 3].any(), "uncovered_heart")
                counts = counts[take]
                valid = {k: ext[k][take] for k in ("volume", "original")}
                ml = validate_counts(counts, valid, q, bone.get(q))
                bone.setdefault(q, counts[:, 0, 2].copy())
                check(abs(ml-v["actual_ml"]) < 1.e-8 and abs(ml-v["target_ml"]) < 2 and
                      0 <= v["drift_mm"] < .5, "invalid_integration")
                saved[v["sha"]] = mat_file(folder / v["file"], counts=counts)
            block["steps"].append(dict(item, **saved[v["sha"]]))
        prepared[q] = blocks
    return prepared


def export(anchor, grids, root, ext, mappings, rows, n):
    mask = selected_cells(root, ext, rows, n)
    result = {}
    for expanded, take in ((False, np.arange(len(mask)) < n), (True, mask)):
        blocks = collect(root, ext, rows, n, take, expanded)
        groups = []
        regions = {}
        for (level, stamp, q), spec in sorted(grids.items()):
            base_region = spec["region"]
            reg = {k: val[take] for k, val in {**ext, **mappings[stamp]}.items()}
            has_children = len(np.unique(reg["parent"])) < len(reg["parent"])
            base = loadmat(base_region["path"])
            original_prefix(reg, base, n)
            region = base_region
            if expanded:
                if not has_children and "child" not in base:
                    reg.pop("child")
                sig = digest({k: array_stamp(a) for k, a in reg.items()})
                if sig not in regions:
                    regions[sig] = mat_file(root / ("region_"+sig[:16]+".mat"), **reg)
                region = regions[sig]
            zero = blocks[q]["real"]["steps"][0]
            check(zero["index"] == p.ANCHORS[anchor][0] and not zero["extra_hits"], "first_step")
            counts = loadmat(zero["path"])["counts"]
            old = loadmat(spec["zero"]["path"])["counts"]
            check(np.array_equal(counts[:n], old), "zero_prefix")
            diff = float(np.max(np.abs(counts[n:]/q-reg["original"][n:, None, :]), initial=0))
            check(q != 4096 or diff == 0., "zero_baseline")
            if not expanded:
                check(zero["sha"] == spec["zero"]["sha"], "zero_bytes")
            for group, block in blocks[q].items():
                groups.append(dict(anchor=anchor, subject=anchor[:2], rr=int(anchor[-1]), level=level,
                                   points=q, mesh_sha=stamp, region=region, group=group, status=STATUS,
                                   base_region=base_region, base_region_sha=base_region["sha"],
                                   base_cells=n, cells=len(counts), zero_sha=spec["zero"]["sha"],
                                   new_zero_sha=zero["sha"], extra_zero_fraction=diff, **block))
        result["expanded" if expanded else "index"] = groups
    return result


def publish(dest, by_anchor, stamp, count):
    dest.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for name in ("index", "expanded"):
        records = [g for a in ANCHORS for g in by_anchor[a][name]]
        file = dest / (name+".json")
        d.write(file, encode(records), replace=True)
        hashes[name] = sha(file)
        check(read(file) == records and hashes[name] == digest(records), "index_readback")
    note = dict(parents_sha=stamp, count=count, program=sha(__file__), methods=source_stamp(),
                release=RELEASE, serial=SERIAL, status=STATUS, files=hashes)
    d.write(dest / "receipt.json", encode(note), replace=True)
    print("Опись проверена", count, "пакетов", len(records), "групп на область", flush=True)


def parent_path(value):
    """Допустимы короткое имя или путь к одной из трёх закрытых описей."""
    path = Path(value)
    for name in ("parents", "preview", "final"):
        target = PARENTS.with_name(name+".json")
        if value in (name, name+".json") or path.resolve() == target:
            return target
    raise ValueError("unknown_parents")


def destination(parents, real_only):
    if parents == PARENTS:
        check(real_only, "base_real_only")
        return OUT / "real"
    check(not real_only, "both_groups_required")
    return OUT / parents.stem


def verify_release(dest, grids, stamp, count, data, pub, real_only):
    """Независимое чтение связей, контрольных сумм и баланса долей."""
    note = read(dest / "receipt.json")
    program = note["program"]
    check(sha(LIB) == SERIAL and len(program) == 64 and all(ch in "0123456789abcdef" for ch in program) and
          (program == sha(__file__) or sha(OUT / "versions" / (program+".py")) == program)
          and note["release"] == RELEASE and note["serial"] == SERIAL and
          note["methods"] == source_stamp() and note["status"] == STATUS and
          note["parents_sha"] == stamp and note["count"] == count, "receipt")
    expected = {}
    groups = ("real",) if real_only else ("real", "approx")
    for anchor in ANCHORS:
        _, real, approx = states(anchor, data, pub)
        for group, rows in zip(("real", "approx"), (real, approx)):
            expected[anchor, group] = {r["key"]: (r, item, flag) for r, item, flag in rows}
    keys = {(a, *grid, g) for a, layouts in grids.items() for grid in layouts for g in groups}
    for domain in ("index", "expanded"):
        records = p.pinned(dest / (domain+".json"), note["files"][domain])
        seen, zero, checked = set(), {}, {}
        for record in records:
            a, group, q = record["anchor"], record["group"], record["points"]
            grid = (record["level"], record["mesh_sha"], q)
            identity = (a, *grid, group)
            check(identity in keys and identity not in seen and record["status"] == STATUS
                  and record["subject"] == a[:2] and record["rr"] == int(a[-1]), "index_group")
            seen.add(identity)
            spec = grids[a][grid]
            base = spec["region"]
            reg = record["region"]
            n = record["base_cells"]
            check(base == record["base_region"] and sha(base["path"]) == base["sha"] ==
                  record["base_region_sha"] and sha(reg["path"]) == reg["sha"]
                  and (reg == base if domain == "index" else Path(reg["path"]).is_relative_to(OUT))
                  and sha(spec["zero"]["path"]) == spec["zero"]["sha"] == record["zero_sha"],
                  "index_files")
            reference = loadmat(base["path"])
            actual = loadmat(reg["path"])
            for name in ("parent", "volume", "child"):
                if name in actual:
                    actual[name] = actual[name].ravel()
            original_prefix(actual, reference, n)
            check(len(actual["volume"]) == record["cells"], "index_cell_count")
            zero_key = (a, *grid)
            if group == "real":
                first = record["steps"][0]
                check(first["sha"] == record["new_zero_sha"] and
                      first["index"] == p.ANCHORS[a][0] and not first["extra_hits"], "index_zero")
                z = loadmat(first["path"])["counts"]
                check(np.array_equal(z[:n], loadmat(spec["zero"]["path"])["counts"]), "zero6")
                diff = float(np.max(np.abs(z[n:]/q-actual["original"][n:, None, :]), initial=0))
                check(diff == record["extra_zero_fraction"] and (q == 1024 or diff == 0.), "zero_diff")
                zero[zero_key] = reg, first["sha"], z[:, 0, 2].copy()
            base_file, zero_sha, bone = zero[zero_key]
            check(base_file == reg and zero_sha == record["new_zero_sha"], "local_zero")
            states_left = expected[a, group].copy()
            for reject in (False, True):
                for v in record["rejected" if reject else "steps"]:
                    check(v["key"] in states_left, "duplicate_state")
                    fields, item, flag = states_left.pop(v["key"])
                    check(all(fields[k] == v[k] for k in fields), "phase_identity")
                    if reject:
                        reasons = v["reasons"]
                        check(reasons and (flag == "clear" or flag in reasons)
                              and ("outside_VI_support" not in reasons or
                                   (domain == "index" and v["extra_hits"] > 0)), "invalid_refusal")
                        continue
                    check(flag == "clear" and not v.get("reasons") and
                          (domain == "expanded" or v["extra_hits"] == 0) and
                          Path(v["path"]).resolve().is_relative_to(OUT) and
                          abs(v["actual_ml"]-v["target_ml"]) < 2 and
                          v["target_ml"] == item["volume_ml"] and 0 <= v["drift_mm"] < .5,
                          "invalid_state")
                    key = (reg["sha"], q, v["path"], v["sha"])
                    if key not in checked:
                        check(sha(v["path"]) == v["sha"], "state_sha")
                        counts = loadmat(v["path"])["counts"]
                        ml = validate_counts(counts, actual, q, bone)
                        tail = counts[n:, 0, 3]
                        checked[key] = (ml, int(tail.sum()), int(np.count_nonzero(tail)),
                                        float(actual["volume"][n:] @ (tail/q)))
                    ml, hits, cells, extra = checked[key]
                    check(abs(ml-v["actual_ml"]) < 1.e-8 and v["extra_hits"] == hits
                          and v["extra_cells"] == cells and abs(extra-v["extra_ml"]) < 1.e-8,
                          "state_volume")
            check(not states_left, "missing_states")
        check(seen == keys, "missing_grids")
        print(domain, "проверено групп", len(records), "пик", budget(), "МБ", flush=True)


def run(parents, real_only=False, reuse=False, check_only=False):
    import gc
    dest = destination(parents, real_only)
    data, pub = cycles()
    grids, stamp, count = inventory(parents)
    print("Входы VI", count, "сочетаний сетки и квадратуры", sum(map(len, grids.values())), flush=True)
    if check_only:
        meshes = {(spec["mesh"]["path"], key[1]) for group in grids.values() for key, spec in group.items()}
        for path, code in meshes:
            check(Path(path).resolve().is_relative_to(VI) and sha(path) == code, "mesh_digest")
        for frame in data["frames"]:
            check(sha(frame["mask"]) == frame["sha"], "mask_digest")
    else:
        check(not (real_only and reuse), "mode_conflict")
        program = sha(__file__)
        results = {}
        for anchor in ANCHORS:
            mode = "reuse" if reuse else "real" if real_only else "all"
            stage = compute(anchor, data, pub, grids[anchor], mode)
            results[anchor] = export(anchor, grids[anchor], *stage)
            del stage
            gc.collect()
        check(sha(__file__) == program and sha(parents) == stamp, "inputs_changed")
        archive = OUT / "versions"
        archive.mkdir(exist_ok=True)
        d.write(archive / (program+".py"), Path(__file__).read_bytes())
        if (dest / "receipt.json").exists() and parents.stem != "preview":
            prior = read(dest / "receipt.json")
            check(prior["parents_sha"] == stamp and all(
                prior["files"][name] == digest([g for a in ANCHORS for g in results[a][name]])
                for name in ("index", "expanded")), "frozen_release")
        else:
            publish(dest, results, stamp, count)
    verify_release(dest, grids, stamp, count, data, pub, real_only)
    check(sha(parents) == stamp, "inventory_changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", default="parents", help="parents, preview, final или путь к описи VI")
    parser.add_argument("--real-only", action="store_true", help="только 27 фаз базовой описи")
    parser.add_argument("--reuse", action="store_true", help="запретить интегрирование недостающих масок")
    parser.add_argument("--check", action="store_true", help="только повторное чтение выданных файлов")
    args = parser.parse_args()
    parents = parent_path(args.parents)
    real_only = args.real_only or parents == PARENTS
    if os.name == "nt":
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    with threadpool_limits(limits=1):
        if args.check:
            run(parents, real_only, check_only=True)
        else:
            with d.q.lock(OUT):
                run(parents, real_only, args.reuse)


if __name__ == "__main__":
    main()
