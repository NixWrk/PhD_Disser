"""VII. Чтение проверенных геометрических пакетов без запуска расчёта или очереди."""
import csv
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
VI = HERE.parent
PRIVATE = HERE / "private"
sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VTK_SMP_MAX_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ[name] = "1"
if str(VI) not in sys.path:
    sys.path.insert(0, str(VI))

import numpy as np  # noqa: E402
from scipy.io import loadmat  # noqa: E402
from size import protocol6 as p  # noqa: E402

check = p.check
check(p.HERE == VI / "size", "size6_origin")
PINS = {
    "mesh_checks.csv": "85b4da1173ac66906846390af5d2c42244959ffaaa69204324c231039cdbbc96",
    "size/anchors6.csv": "2d56b4f06a413f44434a50a642be81d8e89649d6f329c7122bf359abbffce874",
    "protocol.json": "5d4d30b4f11eb8dded71ff652643d67cd09bf01da1da1e036e4c298945bfd73b",
}
BLOCKS = ("z6", "xy", "rot", "deform")
ZERO = dict(key="zero", dh_ml=0., z_mm=0., x_mm=0., y_mm=0.,
            rx_rad=0., ry_rad=0., rz_rad=0., log_strain=0.)


def states(block):
    """Фиксированные пробы. Значения углов в радианах, деформации безразмерны."""
    check(block in BLOCKS, "unknown_block")
    if block == "z6":
        return [dict(ZERO, key="zero" if not (h or z) else f"h{h:+d}_z{int(z*100):+d}",
                     dh_ml=float(h), z_mm=z)
                for z in (0., -.25, .25, -.5, .5) for h in (0, -6, 6)]
    axes, scale = {"xy": (("x_mm", "y_mm"), .5),
                   "rot": (("rx_rad", "ry_rad", "rz_rad"), .01),
                   "deform": (("log_strain",), .01)}[block]
    return [ZERO.copy()] + [dict(ZERO, key=f"{axis}_{factor:+d}", **{axis: scale*factor})
                            for axis in axes for factor in (-1, 1, -2, 2)]


def source(name):
    data = (VI / name).read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(data).hexdigest() == PINS[name], "version:" + name)
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def grid6(anchor, level, group, points):
    check(anchor in p.ANCHORS and type(level) is int and level in (1, 2)
          and type(points) is int and points in p.POINTS, "anchor_level_points")
    rows = [r for r in source("mesh_checks.csv") if
            (r["anchor"], int(r["level"]), r["group"], int(r["points"])) ==
            (anchor, level, group, points)]
    check(len(rows) == 1, "grid_group")
    return rows[0]


def validate_counts(counts, region, points, bone=None):
    """Проверка состава по двум правилам и объёма с независимым суммированием."""
    volume = region["volume"].ravel()
    check(counts.dtype == np.uint16 and counts.shape == (len(volume), 2, 5), "counts_layout")
    check((counts.sum(2) == points).all(), "partition")
    check(np.array_equal(counts[:, 0, 3], counts[:, 1, 3]), "policy_heart")
    check(np.array_equal(counts[:, 0, 2], counts[:, 1, 2]), "policy_bone")
    if bone is not None:
        check(np.array_equal(counts[:, 0, 2], bone), "changed_bone")
    if points == 4096:
        check(np.array_equal(counts[:, 0, 2], points*region["original"][:, 2]), "bone_VI")
    return float(np.sum(volume * counts[:, 0, 3]) / points)


def file_info(path, stamp):
    path = path.resolve(strict=True)
    check(path.is_relative_to(PRIVATE.resolve()) and p.sha(path) == stamp, "file_sha:" + path.name)
    return dict(path=str(path), sha=stamp)


def prepare7(anchor, level, group, points, block):
    """Только чтение. Возвращает полный блок или возбуждает исключение."""
    specs = states(block)
    grid = grid6(anchor, level, group, points)
    root = PRIVATE / anchor
    note = p.read(root / (block + ".json"))
    check(p.digest(note["payload"]) == note["sha"], "manifest_sha")
    body = note["payload"]
    check(body["status"] == p.STATUS and body["anchor"] == anchor and body["block"] == block
          and body["protocol"] == PINS and body["policies"] == list(p.POLICIES), "manifest_scope")
    check(body["generator"] == p.sha(HERE / "build7.py") and
          body["geometry7"] == p.sha(HERE / "geometry7.py"), "generator_version")
    origin, = [r for r in source("size/anchors6.csv") if r["anchor"] == anchor]
    check(body["geometry_sha"] == origin["geometry_sha256"], "reference_version")
    check(not body["rejected"] and [s["spec"] for s in body["steps"]] == specs, "incomplete_block")
    tag = f"L{level}_{group}"
    check(body["grids"][tag]["mesh_sha"] == grid["mesh_sha"] and
          body["grids"][tag]["region_sha"] == grid["region_sha"], "grid_version")
    region = file_info(root / (tag + ".mat"), grid["region_sha"])
    reg = loadmat(region["path"])
    result = []
    bone = None
    for i, step in enumerate(body["steps"]):
        spec = step["spec"]
        item = step["by_q"][str(points)]
        file = file_info(root / f"{spec['key']}_{points}.mat", item["sha"])
        counts = loadmat(file["path"], variable_names=["counts"])["counts"]
        ml = validate_counts(counts, reg, points, bone)
        if i == 0:
            baseline = ml
            bone = counts[:, 0, 2].copy()
        check(abs(ml-item["ml"]) < 1.e-8 and abs(ml-item["target_ml"]) < 2 and
              abs(ml-baseline-item["actual_ml"]) < 1.e-8 and
              0 <= item["drift_mm"] < .5, "invalid_moments")
        if i == 0 or (block == "z6" and spec["z_mm"] == 0):
            expected = body["grids"][tag]["vi"][str(points)][str(int(spec["dh_ml"]))]
            check(item["sha"] == expected, "shared_VI")
        result.append(dict(spec, **file, actual_ml=item["actual_ml"]))
    return dict(region=region, steps=result, block=block, anchor=anchor, level=level,
                group=group, points=points, mesh_sha=grid["mesh_sha"])
