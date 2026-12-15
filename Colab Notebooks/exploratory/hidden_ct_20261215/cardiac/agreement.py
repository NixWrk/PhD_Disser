"""Independent mask QC and comparison of raw segmentations, never anatomical truth."""
from itertools import combinations

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from phases import (LABELS, HERE, N, NOMINAL, STATUS, load_mask, read, require,
                    sources, timeline, write)


def box(a):
    rows = [np.flatnonzero(a.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
    return tuple(slice(r[0], r[-1]+1) for r in rows)


def edge(a):
    return int(any(a.take([0, -1], axis=j).any() for j in range(3)))


def surface(a, spacing):
    # Centers of six-neighbor boundary voxels, including the truncation plane.
    return np.argwhere(a & ~ndi.binary_erosion(a)) * spacing


def surface_distances(left, right):
    d1 = cKDTree(left).query(right)[0]
    d2 = cKDTree(right).query(left)[0]
    return dict(mean_surface_mm=(d1.mean() + d2.mean()) / 2,
                max_directed_p95_mm=max(np.percentile(d, 95) for d in (d1, d2)))


def metrics(a, spacing):
    border = edge(a)
    cut = box(a)
    part = a[cut]
    labs, num = ndi.label(part)
    largest = np.bincount(labs.ravel())[1:].max()
    # Independent count by 1D projections. Face area refers to exposed voxel faces.
    count = int(part.sum(axis=(0, 1)).sum())
    voxel = np.prod(spacing)
    area = 0
    for ax in range(3):
        area += (N(np.diff(part, axis=ax)) + N(part.take([0, -1], axis=ax))) * voxel/spacing[ax]
    return dict(ml=count * voxel/1000, components=num, secondary_ml=(count-largest)*voxel/1000,
                edge=border, superior_mm2=N(a[..., -1])*np.prod(spacing[:2]),
                voxel_faces_mm2=area, V_over_A_mm=count*voxel/area,
                minus_1_slice_ml=N(a[..., :-1])*voxel/1000,
                minus_8_slices_ml=N(a[..., :-8])*voxel/1000)


def main():
    files = sources()
    times = timeline(files)
    affine = nib.load(files["H0"]).affine
    require(nib.aff2axcodes(affine) == ("P", "L", "S"), "Axis convention")
    sp = nib.affines.voxel_sizes(affine)
    expected = read(HERE / "phases.csv")
    checks, versions, overlaps = [], [], []
    for i, (stamp, phase, _) in enumerate(times):
        rr, pct = stamp["rr"], stamp["pct"]
        h = load_mask(files[f"H{i}"], affine, phase)
        outer = metrics(h, sp)
        checks.append(dict(rr=rr, pct=pct, version="v2", label="H", **outer,
                           status=STATUS))
        data = {}
        for v in ("v1", "v2"):
            (row,) = [t for t in expected if (t["version"], int(t["rr"]), int(t["pct"]))
                      == (v, rr, pct)]
            np.testing.assert_allclose(outer["ml"], float(row["H_ml"]),
                                       atol=1e-8, rtol=0)
            data[v] = {k: load_mask(files[f"{v}_{k}{i}"], affine, phase) for k in LABELS}
            for k, a in data[v].items():
                stats = metrics(a, sp)
                np.testing.assert_allclose(stats["ml"], float(row[k + "_ml"]), atol=1e-8, rtol=0)
                checks.append(dict(rr=rr, pct=pct, version=v, label=k, **stats, status=STATUS))
            for u, w in combinations(LABELS, 2):
                count = N(data[v][u] & data[v][w])
                overlaps.append(dict(rr=rr, pct=pct, version=v, first=u, second=w,
                                     voxels=count, ml=count*np.prod(sp)/1000, status=STATUS))
        for k in LABELS:
            a, b = data["v1"][k], data["v2"][k]
            cut = box(a | b)
            a, b = a[cut], b[cut]
            n, m, common = N(a), N(b), N(a & b)
            ca, cb = (np.array(ndi.center_of_mass(d)) for d in (a, b))
            versions.append(dict(rr=rr, pct=pct, label=k,
                v2_minus_v1_ml=(m-n)*np.prod(sp)/1000, dice=2*common/(n+m),
                symmetric_diff_ml=(m+n-2*common)*np.prod(sp)/1000,
                center_distance_mm=np.linalg.norm((cb-ca)*sp),
                **surface_distances(surface(a, sp), surface(b, sp)), status=STATUS))
        print("agreement", NOMINAL[i], flush=True)
    write("mask_qc.csv", checks)
    write("versions.csv", versions)
    write("overlaps.csv", overlaps)


if __name__ == "__main__":
    main()
