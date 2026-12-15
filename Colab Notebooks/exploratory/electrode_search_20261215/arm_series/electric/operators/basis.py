"""Geometry only. Rank the original nine regions as in series I, then arm bone and fat."""
import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
OUT = HERE / "private"
GEOMETRY = HERE.parent / "geometry/private"
sys.path.insert(0, str(HERE.parents[1]))
sys.path.append(str(OUT / "lib"))
import arm_data as data
from arm_data import (ES, FIXED, MATERIALS, loadmat, np, queue, require, series, volume)
from arms import stiffness
from experiment import pinned, sha
from queue_ctl import digest, encode, read, write
import psutil
from scipy.io import savemat
from scipy.sparse import csc_matrix, issparse

II = "19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36"
PINS = {
    "arm_series/arm_data.py": "e78eebf78b98c7724dcba8e35e719e7da71ea83892f54a100490aff6d940539e",
    "paired/arms.py": "3e40f2dd13cf2ae23076cb2839e07811162b86c607148ef36e7160c79564d861",
    "arms/scenarios.py": "8d892bfde049b13b304b89605ba96142165945d5cef1c555fc4d30b6e69b7ff1",
    "series/experiment.py": "4bc5a79c0972d13c1c070e830d2c1e9fc64c833f1f1b858c3e20333c6d87de38",
    "series/queue_ctl.py": "fe222937fac1ae1bba38e0dd6a4db5a1e1c5b24786f919f2c76e564d77523a6d",
}
SUBJECTS = ("U1", "U2")
VARIANTS = ("fresh", "inherit")
LABELS = (*series.PARTS, "arm_bone", "arm_fat")
GIB = 2**30
LIMIT = 1e-10
VOLUME_LIMIT = 1e-6
REGIONS = (1, 2, 3, 4, 0)
KEYS = tuple("d" + str(k) for k in range(1, 12))


def room(root):
    if psutil.virtual_memory().available <= 30*GIB:
        return "memory"
    if shutil.disk_usage(root).free < 10*GIB:
        return "disk"
    return ""


def memory():
    m = psutil.Process().memory_info()
    peak = max(getattr(m, "peak_wset", m.rss), getattr(m, "peak_pagefile", 0))
    require(peak < 5*GIB, "process memory budget")
    return round(peak/2**20, 1)


def pinned_code():
    for key, stamp in PINS.items():
        require(sha(ES / key) == stamp, "dependency changed: " + key)
    require(Path(stiffness.__code__.co_filename).resolve() == ES / "paired/arms.py", "stiffness module")
    require(FIXED == ("reference", "oval", "radius", "taper", "longer", "junction")
            and MATERIALS == ("soft", "mixed10", "core", "layer10", "both"), "design")


def root_job(s):
    require(s in SUBJECTS, "subject")
    info = pinned(series.WORK / (s + "_L0/pads.json"), series.FROZEN[s])
    js = pinned(series.WORK / "zones.local.json", series.ZONES)["jobs"]
    job, = [j for j in js if j["subject"] == s]
    require(job == info["job"] and job["mesh_sha"] == info["mesh_sha"]
            and job["placement"] == info["placement"], "L0 identity")
    return job


def verify_files(job, keys):
    for k in keys:
        require(sha(job[k]) == job[k + "_sha"], "L0 file " + k)


def read_l0(job):
    """Read the exact 4096 column used by series/solve_one.m (MATLAB v7.3)."""
    import h5py
    names = [f"section{k}" for k in range(1, 5)]
    obj = loadmat(job["zones"], variable_names=names)
    sections = [obj[name].tocsc() for name in names]
    merged = []
    with h5py.File(job["parts"], "r") as f:
        stamp = "".join(map(chr, f["identity/mesh_sha256"][...].ravel()))
        require(stamp == job["mesh_sha"] and list(f["rules"][...].ravel()) == [1024, 4096]
                and f["parts"].shape == (5, 2), "L0 rules or mesh")
        for ref in f["parts"][:, 1]:
            a = f[ref]
            n = int(a.attrs["MATLAB_sparse"])
            k = csc_matrix((a["data"][...], a["ir"][...], a["jc"][...]), shape=(n, n))
            k.check_format(full_check=True)
            merged.append(k)
    for k in sections:
        merged[0] = merged[0] - k
    return sections + merged


def volumes(x, elems):
    result = np.empty(len(elems))
    for start in range(0, len(elems), 50000):
        ix = slice(start, start+50000)
        result[ix] = volume(x, elems[ix])
    return result


def totals(v, z, f):
    require(f.shape == (len(z),5) and v.shape == z.shape and np.isin(z, REGIONS).all()
            and (f >= 0).all() and (f.sum(1) == 1).all(), "original partition")
    require((f[(z >= 1) & (z <= 3), 0] == 1).all(), "nonsoft arm")
    soft = np.bincount(z, weights=v*f[:,0], minlength=5)
    result = np.r_[soft[list(REGIONS)], v @ f[:,1:], 0., 0.]
    np.testing.assert_allclose(result.sum(), v.sum(), rtol=1e-10, atol=1e-10)
    return result


def zero(n):
    return csc_matrix((n, n), dtype=np.float64)


def signed_parts(a, b, sign=1):
    if not b.nnz:
        return a
    if not a.nnz:
        return b if sign == 1 else -b
    return a + b if sign == 1 else a - b


def check_operator(a, n):
    require(issparse(a) and a.shape == (n, n) and a.dtype == np.float64 and
            np.isfinite(a.data).all(), "operator shape or data")
    if not a.nnz:
        return 0., 0.
    error = float(np.max(np.abs((a - a.T).data), initial=0))
    residual = float(np.max(np.abs(a @ np.ones(n))))
    require(max(error, residual) < LIMIT, "symmetry or row sums")
    return error, residual


def validate(base, delta, x, expected):
    require(len(base) == len(delta) == len(expected) == 11 and np.all(expected >= 0),
            "expected 11 nonnegative regions")
    xyz = (x - x.mean(0)) * .001
    sym = row = dsym = drow = 0.
    nnz, dnnz, errors = [], [], []
    for old, d, ml in zip(base, delta, expected, strict=True):
        a, b = check_operator(d, len(x))
        dsym, drow = max(dsym, a), max(drow, b)
        updated = signed_parts(old, d)
        a, b = check_operator(updated, len(x))
        sym, row = max(sym, a), max(row, b)
        nnz.append(int(updated.nnz))
        dnnz.append(int(d.nnz))
        require((updated.nnz > 0) == (ml > 0), "empty region mismatch")
        moment = (xyz.T @ (updated @ xyz)) * 1e6
        err = float(np.max(abs(moment - np.eye(3)*ml)))
        require(err < VOLUME_LIMIT, "linear coordinate moment, ml: " + str(err))
        errors.append(err)
    return dict(asymmetry=sym, row_sum=row, delta_asymmetry=dsym, delta_row_sum=drow,
                moment_error_ml=max(errors), errors_ml=errors, nonzeros=nnz, delta_nonzeros=dnnz)


def save_delta(path, matrices):
    require(len(matrices) == 11, "11 matrices required")
    with path.open("xb") as f:
        savemat(f, dict(zip(KEYS, matrices, strict=True)), do_compression=True)
        f.seek(0)
        f.write(b"MATLAB 5.0 MAT-file, ES III local P1 corrections".ljust(116))
        f.flush()
        os.fsync(f.fileno())


def load_delta(path):
    saved = loadmat(path)
    require({k for k in saved if not k.startswith("__")} == set(KEYS), "correction fields")
    return [saved[k].tocsc() for k in KEYS]


def check_marker(marker, request, path):
    require(marker["ok"] is True and all(marker[k] == v for k,v in request.items()),
            "operator identity")
    require(sha(path) == marker["sha"], "operator SHA")
    q = marker["qc"]
    require(len(q["nonzeros"]) == len(q["delta_nonzeros"]) == len(q["errors_ml"]) == 11
            and min(q["nonzeros"][:9]) > 0 and max(q["errors_ml"]) == q["moment_error_ml"]
            and 0 <= q["moment_error_ml"] < VOLUME_LIMIT
            and all(0 <= q[k] < LIMIT for k in ("asymmetry","row_sum","delta_asymmetry","delta_row_sum")),
            "operator acceptance")


def emit(dest, work, request, base, delta, x, expected):
    path = dest / ("{shape}_{material}_{variant}.mat".format(**request))
    marker = path.with_suffix(".json")
    if marker.is_file():
        old = read(marker)
        check_marker(old, request, path)
        np.testing.assert_allclose(old["inventory_ml"], expected, rtol=0, atol=1e-9)
        return old
    temp = work / path.name
    save_delta(temp, delta)
    back = load_delta(temp)
    for before, after in zip(delta, back, strict=True):
        require((before - after).nnz == 0, "roundtrip sparse data")
    qc = validate(base, back, x, expected)
    record = dict(**request, ok=True, sha=sha(temp), inventory_ml=expected.tolist(), qc=qc)
    dest.mkdir(exist_ok=True, parents=True)
    if path.exists():
        require(sha(path) == record["sha"], "conflicting uncommitted file")
    else:
        temp.rename(path)
    check_marker(record, request, path)
    write(marker, encode(record))
    print(dest.name, path.stem, qc["moment_error_ml"], memory(), "MiB", flush=True)
    return record
