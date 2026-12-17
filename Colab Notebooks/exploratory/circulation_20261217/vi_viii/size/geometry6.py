"""Сухой прогон VI. Строит только геометрические доли тканей, без электрических матриц."""
import argparse
import platform
from functools import cached_property
from protocol6 import (ANCHORS, STEPS, POINTS, STATUS, PRIVATE, check, sha,
                       digest, encode, geom_version)
import inputs6 as src
from inputs6 import d, m, v, np, nib, loadmat
import scipy
from scipy import ndimage, sparse
from scipy.spatial import ConvexHull


def project(mask, transform, labels):
    """Точное пересечение прямоугольных вокселей при параллельных осях.

    Матрица по каждой оси содержит длины пересечений в единицах шага
    статической КТ. Это проверка объёма, а не новая маска для решателя.
    """
    diag = np.diag(transform[:3, :3])
    m.close(transform[:3, :3], np.diag(diag), 1.e-12)
    check(np.all(diag > 0), "axis_direction")
    expected = float(mask.sum()*np.prod(diag))
    box = []
    data = mask
    for axis, (w, n, s) in enumerate(zip(diag, mask.shape, labels.shape)):
        x = w*np.arange(n) + transform[axis, 3]
        lo = int(np.floor(x[0]-w/2+.5))
        hi = int(np.ceil(x[-1]+w/2+.5))
        # Поле с запасом на краю исходной КТ. Вне поля метка OUT.
        y = np.arange(lo, hi)[:, None]
        width = np.maximum(0., np.minimum(y+.5, x+w/2) - np.maximum(y-.5, x-w/2))
        m.close(width.sum(0), w, 1.e-10)
        keep = (y[:, 0] >= 0) & (y[:, 0] < s)
        if not keep.any():
            return np.array([0., 0., 0., 0., 0., expected])
        box.append(slice(max(lo, 0), min(hi, s)))
        arr = np.moveaxis(data, axis, 0)
        data = (sparse.csr_matrix(width[keep]) @ arr.reshape(n, -1)).reshape(-1, *arr.shape[1:])
        data = np.moveaxis(data, 0, axis)
    check(data.min() >= 0 and data.max() <= 1+1.e-10, "voxel_fraction")
    totals = np.bincount(labels[tuple(box)].ravel(), weights=data.ravel(), minlength=6)
    gap = expected - data.sum()
    check(gap >= -1.e-7, "outside_volume")
    if gap > 1.e-7:
        totals[m.OUT] += gap
    m.close(totals.sum(), expected, 1.e-6)
    return totals


def l0_support(file, box, old):
    mesh = loadmat(file, variable_names=["nodes_mm", "elems"])
    x, e = mesh["nodes_mm"], mesh["elems"]-1
    lo, hi, dirs, caps = box
    ids = [np.flatnonzero(old[:, 3] > 0)]
    for start in range(0, len(e), 80000):
        pts = x[e[start:start+80000]]
        local = np.flatnonzero(((pts.min(1) <= hi) & (pts.max(1) >= lo)).all(1))
        if len(local):
            inside = ((pts[local] @ dirs.T).min(1) <= caps).all(1)
            ids.append(start + local[inside])
    ix = np.unique(np.concatenate(ids))
    return x[e[ix]], old[ix], e[ix], ix


def fractions(base, occ, h):
    """Доли по обоим правилам, кость сохраняется при любом шаге."""
    result = base.copy()
    result[:, :, d.DYNAMIC] -= occ
    result[:, :, 3] = h[:, None]
    check(result.min() >= 0 and np.all(result.sum(2) == 1) and
          np.array_equal(result[:, :, 2], base[:, :, 2]), "partition")
    return result


class Size(d.Domain):
    """Общая опора для двух уточнений у поверхности. Переиспользуется охват IV."""

    def __init__(self, anchor):
        self.anchor = anchor
        self.subject = anchor[:2]
        stamps = src.sources()
        paths, folder, entry, proof, self.case = src.static(self.subject)
        self.static = m.static_map(paths)
        if self.subject == "U3":
            raw = (self.static["labels"] == m.HEART).astype(np.uint8)
            aff = self.static["affine"].copy()
            phase = dict(mask=proof["masks"]["heart"], status="static_only", pct=None)
        else:
            raw, aff, phase = src.phase(anchor, entry)
        self.faces = [int(np.count_nonzero(np.take(raw, j, axis=k)))
                      for k in range(3) for j in (0, -1)]
        roi = v.ph.ROI if self.subject == "U1" else ndimage.find_objects(raw, 1)[0]
        self.h = d.array(raw[roi], np.uint8)
        check(0 < self.h.sum() == raw.sum(), "cropped_heart")
        aff[:3, 3] = nib.affines.apply_affine(aff, [r.start for r in roi])
        self.aff = aff
        self.volume = float(abs(np.linalg.det(aff[:3, :3]))*self.h.sum()/1000)
        self.center = self.static["center"]
        self.items = {}
        for step in STEPS:
            check(self.volume+step > 0, "target_volume")
            item = v.geometry(self.h, aff, self.center, "V", step)
            self.items[step] = (0, None, item)
        self.levels, self.original, self.zone = src.grids(self.subject, folder, proof)
        self.info = dict(anchor=anchor, subject=self.subject, static=proof, phase=phase,
                         programs=geom_version(), dependencies=stamps, versions=dict(
                             python=platform.python_version(), numpy=np.__version__,
                             nibabel=nib.__version__, scipy=scipy.__version__),
                         grids={str(k): {j: val for j, val in grid.items() if j not in ("mesh", "parts")}
                                for k, grid in self.levels.items()})
        self.key = digest(self.info)
        self.path = PRIVATE / anchor / self.key
        self.path.mkdir(exist_ok=True, parents=True)

    @cached_property
    def vertices(self):
        surface = np.argwhere(self.h & ~ndimage.binary_erosion(self.h))
        return surface[ConvexHull(surface).vertices]

    def hull(self, index):
        check(index == 0, "other_phase")
        return self.vertices

    def transform(self, rr, item):
        return np.array(item["source_lps_to_static_lps"]) @ self.aff

    def build(self):
        record = None
        for level, grid in self.levels.items():
            if level == 0:
                current = l0_support(grid["mesh"], self.box, self.original)
            else:
                spec = dict(level=level, files=dict(mesh=dict(path=grid["mesh"])))
                current = d.get_mesh(spec, self.box, self.original, self.zone)
            if record is None:
                record = current
            else:
                for left, right in zip(record, current, strict=True):
                    np.testing.assert_array_equal(left, right)
        xyz, self.old, elem, parent = record
        check(len(np.unique(parent)) == len(parent), "split_cardiac_support")
        self.xyz = d.array(xyz)
        self.vol = np.linalg.det(xyz[:, 1:] - xyz[:, :1])/6000
        check(self.vol.min() > 0 and np.all(self.old.sum(1) == 1), "cell_volume")
        target = self.case["fractions"]["4096"]["volume_ml"][3]
        m.close(self.vol @ self.old[:, 3], target, 1.e-6)
        self.weights = d.sobol()
        self.lib = d.binding()
        st = self.static
        n = len(xyz)
        self.lookup = np.empty((n, 4096), np.uint8)
        counts = np.zeros((n, 2, 2, 6), np.int32)
        coords = d.array(nib.affines.apply_affine(np.linalg.inv(st["affine"]), self.xyz))
        d.invoke(self.lib.atlas, coords, self.weights, d.array(st["labels"], np.uint8),
                 d.array(st["nearest"], np.uint8), d.array(st["labels"].shape, np.int32),
                 self.lookup, counts)
        counts[:, 1] += counts[:, 0]
        check(np.all(counts.sum(3) == np.array(POINTS)[None, :, None]), "quadrature")
        counts[:, :, :, 0] += counts[:, :, :, 5]
        np.testing.assert_array_equal(counts[:, 1, 0, :5], self.old*4096)
        self.base = counts[:, :, :, :5].astype(float)/np.array(POINTS)[None, :, None, None]
        self.base[:, :, 0, 0] += self.base[:, :, 0, 3]
        self.base[:, :, :, 3] = 0.
        check(np.all(self.base.sum(3) == 1), "static_partition")
        self.support = d.mat(self.path / "region.mat", elem=elem+1, volume=self.vol,
                             original=self.old, parent=parent+1)
        self.support_count = n
        self.original = None

    def evaluate(self, step):
        item = self.items[step][2]
        transform = self.transform(0, item)
        st = self.static
        overlap = project(self.h, np.linalg.solve(st["affine"], transform), st["labels"])
        overlap *= abs(np.linalg.det(st["affine"][:3, :3]))/1000
        m.close(overlap.sum(), self.volume+step, 1.e-6)
        out = np.zeros((len(self.xyz), 2, 11))
        coord = d.array(nib.affines.apply_affine(np.linalg.inv(transform), self.xyz))
        d.invoke(self.lib.sample, coord, self.weights, self.h, d.array(self.h.shape, np.int32),
                 self.lookup, self.xyz, out)
        out[:, 1] += out[:, 0]
        check(np.array_equal(out[:, :, :3].sum(2), out[:, :, 3:6].sum(2)), "policy_heart")
        issues = []
        if overlap[m.BONE] > 1.e-9 or out[:, 1, 6].any():
            issues.append("bone")
        if overlap[m.OUT] > 1.e-9 or out[:, 1, 7].any():
            issues.append("outside")
        result = dict(step_ml=step, target_ml=self.volume+step,
                      scale=float(np.cbrt(1+step/self.volume)), exact_ml=overlap.tolist(),
                      transform=transform.tolist(), reasons=issues, integrations=[])
        for j, q in enumerate(POINTS):
            z = out[:, j, :]
            bone, outside = z[:, 6:8].sum(0).astype(int).tolist()
            row = dict(points=q, bone=bone, outside=outside)
            result["integrations"].append(row)
            if issues:
                continue
            occ = z[:, :6].reshape(-1, 2, 3)/q
            heart = occ[:, 0].sum(1)
            volume = float(self.vol @ heart)
            check(volume > 0, "empty_quadrature")
            centroid = self.vol @ z[:, 8:]/(volume*q)
            drift = float(np.max(np.abs(centroid-self.center)))
            if abs(volume-item["volume_ml"]) >= 2 or drift >= .5:
                issues.append("integration")
                continue
            values = fractions(self.base[:, j], occ, heart)
            if step == 0 and self.subject == "U3" and q == 4096:
                for policy in range(2):
                    np.testing.assert_array_equal(values[:, policy], self.old)
            # Храним целые числа попаданий, без вычисления проводимостей.
            counts = (values*q).astype(np.uint16)
            np.testing.assert_array_equal(counts/q, values)
            name = f"fractions_{q}_{step:+d}.mat"
            row.update(ml=volume, error_ml=volume-item["volume_ml"], drift_mm=drift,
                       tissues_ml=np.einsum("i,ijk->jk", self.vol, values).tolist(),
                       file=name, sha=d.mat(self.path / name, counts=counts))
        return result

    def run(self):
        self.build()
        data = []
        for step in STEPS:
            result = self.evaluate(step)
            data.append(result)
            print(self.anchor, step, result["reasons"] or
                  [round(s["ml"], 5) for s in result["integrations"]], flush=True)
        for j in range(len(POINTS)):
            good = [r for r in sorted(data, key=lambda x: x["step_ml"]) if not r["reasons"]]
            volumes = [r["integrations"][j]["ml"] for r in good]
            check(np.all(np.diff(volumes) > 0), "step_order")
        record = dict(info=self.info, key=self.key, grids={str(k): v for k, v in self.levels.items()},
                      status=STATUS, edge_faces=sum(self.faces), touched_faces=sum(n > 0 for n in self.faces),
                      voxels=int(self.h.sum()),
                      region_sha=self.support, support_count=self.support_count, steps=data)
        d.write(self.path / "geometry.json", encode(record))
        d.write(self.path.parent / "index.json",
                encode(dict(key=self.key, sha=sha(self.path / "geometry.json"))), replace=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=ANCHORS)
    args = parser.parse_args()
    with d.q.lock(PRIVATE / args.anchor):
        Size(args.anchor).run()


if __name__ == "__main__":
    main()
