"""VII. Одна исходная маска, координаты LPS, миллиметры. Никаких контактов."""
import ctypes
import platform

from api7 import PRIVATE, VI, BLOCKS, states, p, grid6, source, check
import remap6
from geometry6 import Size, d, src, v, m, nib, np, ndimage, fractions, scipy
from scipy.io import loadmat
from size import kernel


def library():
    """Подсчёт IV собран без OpenMP, поскольку в нём явно запрошены три потока."""
    file = PRIVATE / "occupancy7.dll"
    stamp = (PRIVATE / "occupancy7.sha256").read_text(encoding="ascii").strip()
    check(p.sha(file) == stamp and b"vcomp" not in file.read_bytes().lower(), "serial_library")
    lib = ctypes.CDLL(str(file))
    for f in (lib.atlas, lib.sample):
        f.argtypes = [ctypes.c_int] + [ctypes.c_void_p]*7
        f.restype = None
    return lib, stamp


def probes(spec, ml):
    """Поворот или осевая деформация из V, затем масштаб и перенос центра."""
    scale, _ = v.probes("V", spec["dh_ml"], ml)
    matrix = scale
    shift = np.array([spec[key + "_mm"] for key in "xyz"])
    for mode in ("rx", "ry", "rz", "D"):
        amount = spec["log_strain" if mode == "D" else mode + "_rad"]
        if amount:
            op, _ = v.probes(mode, amount, ml)
            matrix = op @ matrix
    m.close(np.linalg.det(matrix)*ml, ml+spec["dh_ml"], 1.e-8)
    return matrix, shift


def integral(mask):
    """Таблица числа занятых вокселей на полуинтервалах [0, i)."""
    table = np.zeros(np.add(mask.shape, 1), np.int32)
    table[1:, 1:, 1:] = mask
    for axis in range(3):
        table.cumsum(axis, dtype=np.int32, out=table)
    return table


def hits(table, lo, hi):
    """Число вокселей маски в каждом замкнутом прямоугольнике индексов."""
    x, y, z = np.clip(lo, 0, np.subtract(table.shape, 1)).T
    i, j, k = np.clip(hi+1, 0, np.subtract(table.shape, 1)).T
    return (table[i, j, k] - table[x, j, k] - table[i, y, k] - table[i, j, z]
            + table[x, y, k] + table[x, j, z] + table[i, y, z] - table[x, y, z])


def clear(table, transform, labels, vertices):
    """Независимо от квадратуры исключаем даже потенциальные пересечения.

    Для кости и выхода за тело проверяем внешнее прямоугольное приближение
    каждого статического вокселя в системе исходной маски, в том числе при
    повороте. Сомнительная пара не допускается, даже если точек попадания нет.
    """
    hull = nib.affines.apply_affine(transform, vertices)
    half = .5*np.abs(transform[:3, :3]).sum(1)
    lo = np.floor(hull.min(0) - half + .5 - 1.e-8).astype(int)
    hi = np.floor(hull.max(0) + half + .5 + 1.e-8).astype(int)
    check((lo >= 0).all() and (hi < labels.shape).all(), "outside_CT")
    block = labels[tuple(slice(a, b+1) for a, b in zip(lo, hi))]
    ids = np.argwhere((block == m.BONE) | (block == m.OUT)) + lo
    inv = np.linalg.inv(transform)
    half = .5*np.abs(inv[:3, :3]).sum(1)
    xyz = nib.affines.apply_affine(inv, ids)
    low = np.floor(xyz - half + .5 - 1.e-8).astype(int)
    high = np.floor(xyz + half + .5 + 1.e-8).astype(int)
    suspect = ids[hits(table, low, high) > 0]
    if len(suspect):
        labels_hit = set(labels[tuple(suspect.T)])
        raise ValueError("possible_bone" if m.BONE in labels_hit else "possible_outside")
    return len(ids)


def extra_cells(mesh, region, box):
    """Отбор IV на фактической сетке, включая ячейки вне области VI."""
    lo, hi, directions, cap = box
    x, elem = mesh["nodes_mm"], mesh["elems"]
    if "child" in region:
        selected = region["child"].ravel()-1
    else:
        selected = np.flatnonzero(np.isin(mesh["parent"].ravel(), region["parent"].ravel()))
    used = np.zeros(len(elem), bool)
    used[selected] = True
    candidates = []
    # Предварительный отсев по узлам с каждой стороны уменьшает объём рабочей памяти.
    for start in range(0, len(elem), 100000):
        stop = start + 100000
        cells = elem[start:stop] - 1
        xyz = x[cells]
        take = ~used[start:stop] & ((xyz.min(1) <= hi) & (xyz.max(1) >= lo)).all(1)
        if take.any():
            subset = xyz[take]
            outside = (subset @ directions.T).min(1) > cap
            candidates.append(subset[~outside.any(1)])
    return d.array(np.concatenate(candidates) if candidates else np.empty((0, 4, 3)))


def check_mesh(anchor, level, group, prior, ref, base, box, root):
    line = grid6(anchor, level, group, 4096)
    tag = f"L{level}_{group}"
    path = VI / "private/nested" / f"{anchor[:2]}_{group}_L{level}"
    grid = p.read(path / "parts.json")
    check(grid["mesh_sha"] == line["mesh_sha"] == p.sha(grid["mesh"]) and
          grid["parts_sha"] == line["parts_sha"] and grid["nodes"] == int(line["nodes"]) and
          grid["source"] == prior["info"]["static"]["fractions"], "mesh_version")
    folder, record, _ = kernel.resolve(anchor, level, grid)
    check(record["region_sha"] == line["region_sha"] == p.sha(folder / "region.mat"), "region6")
    reg = loadmat(folder / "region.mat")
    mesh = loadmat(grid["mesh"], variable_names=["nodes_mm", "elems", "parent", "changed", "frac"])
    check(len(mesh["elems"]) == int(line["elements"]), "elements")
    if "child" in reg:
        pick = np.flatnonzero(np.isin(mesh["parent"].ravel(), base["parent"].ravel()))
        used = np.unique(base["elem"])-1
        check(np.array_equal(mesh["nodes_mm"][used], ref[used]), "parent_nodes")
        _, moving, _, volumes, old = remap6.mapping(base, mesh, pick)
        check(moving.sum() == int(line["children"]) and np.array_equal(reg["child"].ravel(), pick+1)
              and np.array_equal(reg["elem"], mesh["elems"][pick])
              and np.array_equal(reg["parent"].ravel(), mesh["parent"].ravel()[pick])
              and np.array_equal(reg["original"], old), "child_identity")
        m.close(reg["volume"].ravel(), volumes, 1.e-10)
    else:
        kernel.compatible(reg, mesh, ref, grid["nodes"])
    xyz = d.array(mesh["nodes_mm"][reg["elem"]-1])
    a, b, c, e = xyz.transpose(1, 0, 2)
    vol = np.einsum("ij,ij->i", b-a, np.cross(c-a, e-a))/6000
    check(vol.min() > 0, "orientation")
    m.close(vol, reg["volume"].ravel(), 1.e-10)
    data = {}
    for q in p.POINTS:
        _, issues = kernel.describe(record["steps"], q)
        check(not issues, "VI_rejected")
        data[q] = {}
        for step in record["steps"]:
            if step["step_ml"] in (0, -6, 6):
                item, = [r for r in step["integrations"] if r["points"] == q]
                check(item["sha"] == p.sha(folder / item["file"]), "step6")
                data[q][step["step_ml"]] = item["sha"]
    d.write(root / (tag + ".mat"), (folder / "region.mat").read_bytes())
    extra = extra_cells(mesh, reg, box)
    note = dict(mesh_sha=grid["mesh_sha"], region_sha=record["region_sha"],
                remap_sha=grid["supports"][anchor], parts_manifest=p.sha(path / "parts.json"),
                candidates=len(extra), vi=data)
    return tag, note, reg, xyz, extra


class Motion(Size):
    """Сохраняем методы Size для оболочки. Конструктор VI не пишет в старые каталоги."""

    def __init__(self, anchor, root):
        folder, record = kernel.geometry(anchor)
        row, = [r for r in source("size/anchors6.csv") if r["anchor"] == anchor]
        self.geometry_sha = p.sha(folder / "geometry.json")
        check(self.geometry_sha == row["geometry_sha256"], "anchor6")
        info = record["info"]
        check(info["dependencies"] == src.sources() and info["versions"] == dict(
            python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
            nibabel=nib.__version__), "dependencies6")
        self.lib, self.dll = library()
        self.subject = anchor[:2]
        paths, _, entry, proof, _ = src.static(self.subject)
        check(proof == info["static"], "static6")
        self.static = st = m.static_map(paths)
        if self.subject == "U3":
            raw = (st["labels"] == m.HEART).astype(np.uint8)
            aff = st["affine"].copy()
            check(proof["masks"]["heart"] == info["phase"]["mask"], "static_mask")
        else:
            raw, aff, phase = src.phase(anchor, entry)
            check(phase == info["phase"], "phase6")
        roi = v.ph.ROI if self.subject == "U1" else ndimage.find_objects(raw, 1)[0]
        self.h = d.array(raw[roi], np.uint8)
        check(int(self.h.sum()) == int(raw.sum()) == int(row["voxels"]), "mask_crop")
        del raw
        aff[:3, 3] = nib.affines.apply_affine(aff, [r.start for r in roi])
        self.aff = aff
        self.volume = float(abs(np.linalg.det(aff[:3, :3])) * self.h.sum() / 1000)
        self.center = st["center"]
        self.origin = nib.affines.apply_affine(aff, ndimage.center_of_mass(self.h))
        self.items = {}
        for block in BLOCKS:
            for spec in states(block):
                matrix, shift = probes(spec, self.volume)
                t = np.eye(4)
                t[:3, :3] = matrix
                t[:3, 3] = self.center + shift - matrix @ self.origin
                self.items[spec["key"]] = (0, None, dict(form="native", source=0,
                    source_lps_to_static_lps=t, center=self.center+shift))
        self.grids = {}
        self.extra = []
        prior = next(iter(record["grids"].values()))
        check(p.sha(prior["mesh"]) == prior["mesh_sha"] and
              p.sha(folder / "region.mat") == record["region_sha"], "parent_mesh")
        ref = loadmat(prior["mesh"], variable_names=["nodes_mm"])["nodes_mm"]
        base = loadmat(folder / "region.mat")
        self.region = None
        for line in source("mesh_checks.csv"):
            if line["anchor"] != anchor or line["points"] != "4096":
                continue
            tag, note, reg, xyz, extra = check_mesh(
                anchor, int(line["level"]), line["group"], record,
                ref, base, self.box, root)
            if self.region is None:
                self.region, self.xyz = reg, xyz
            else:
                check(np.array_equal(xyz, self.xyz) and all(np.array_equal(reg[k], self.region[k])
                      for k in ("elem", "original", "parent", "volume")), "shared_cells")
            self.grids[tag] = note
            if len(extra):
                self.extra.append(extra)
        self.extra = np.concatenate(self.extra) if self.extra else np.empty((0, 4, 3))
        self.vol = self.region["volume"].ravel()
        self.weights = d.sobol()
        self.table = integral(self.h)
        self.atlas()
        print(anchor, "cells", len(self.xyz), "extra", len(self.extra), flush=True)

    def atlas(self):
        st = self.static
        n = len(self.xyz)
        self.lookup = np.empty((n, 4096), np.uint8)
        data = np.zeros((n, 2, 2, 6), np.int32)
        coords = d.array(nib.affines.apply_affine(np.linalg.inv(st["affine"]), self.xyz))
        d.invoke(self.lib.atlas, coords, self.weights, d.array(st["labels"], np.uint8),
                 d.array(st["nearest"], np.uint8), d.array(st["labels"].shape, np.int32),
                 self.lookup, data)
        data[:, 1] += data[:, 0]
        data[:, :, :, 0] += data[:, :, :, 5]
        check(np.array_equal(data[:, 1, 0, :5], self.region["original"]*4096), "static_atlas")
        self.base = data[:, :, :, :5].astype(float)/np.array(p.POINTS)[None, :, None, None]
        self.base[:, :, 0, 0] += self.base[:, :, 0, 3]
        self.base[:, :, :, 3] = 0.
        check(np.all(self.base.sum(3) == 1), "atlas_balance")

    def sample(self, T, xyz, lookup):
        coords = d.array(nib.affines.apply_affine(np.linalg.inv(T), xyz))
        out = np.zeros((len(xyz), 2, 11))
        d.invoke(self.lib.sample, coords, self.weights, self.h, d.array(self.h.shape, np.int32),
                 lookup, xyz, out)
        out[:, 1] += out[:, 0]
        return out

    def evaluate7(self, spec):
        item = self.items[spec["key"]][2]
        transform = self.transform(0, item)
        target = self.volume + spec["dh_ml"]
        relative = np.linalg.solve(self.static["affine"], transform)
        obstacles = clear(self.table, relative, self.static["labels"], self.vertices)
        for k in range(0, len(self.extra), 256):
            xyz = self.extra[k:k+256]
            out = self.sample(transform, xyz, np.zeros((len(xyz), 4096), np.uint8))
            check(not out[:, :, :8].any(), "outside_VI_support")
        out = self.sample(transform, self.xyz, self.lookup)
        check(not out[:, :, 6:8].any(), "domain_conflict")
        check(np.array_equal(out[:, :, :3].sum(2), out[:, :, 3:6].sum(2)), "policy_heart")
        for j, q in enumerate(p.POINTS):
            z = out[:, j]
            occ = z[:, :6].reshape(-1, 2, 3)/q
            heart = occ[:, 0].sum(1)
            ml = float(self.vol @ heart)
            centroid = self.vol @ z[:, 8:]/(ml*q)
            drift = float(np.max(np.abs(centroid-item["center"])))
            check(abs(ml-target) < 2 and drift < .5, "integration6")
            counts = (fractions(self.base[:, j], occ, heart)*q).astype(np.uint16)
            yield q, counts, dict(ml=ml, target_ml=target, drift_mm=drift, obstacles=obstacles,
                                  center_error=(centroid-item["center"]).tolist())
