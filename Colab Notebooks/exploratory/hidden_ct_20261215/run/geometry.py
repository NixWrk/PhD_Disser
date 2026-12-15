"""One fixed CT-to-mesh translation. No measurements or fitted fields."""

from inputs import np, nib, js, rows, write, paths, WORK, RUN, PCT, RHO, limits, check
from scipy.io import loadmat, savemat
from scipy import sparse
from scipy.stats import qmc
from scipy.ndimage import maximum_filter


LPS = np.diag([-1, -1, 1, 1])


def mask(path, ref=None):
    img = nib.load(path)
    if ref is not None:
        np.testing.assert_allclose(img.affine, ref.affine, rtol=0, atol=1e-6)
        assert img.shape == ref.shape
    x = np.asarray(img.dataobj)
    assert x.min() == 0 and x.max() == 1 and np.array_equal(x, x.astype(bool))
    return img, x.astype(bool)


def stats(img, a):
    A = LPS @ img.affine
    v = abs(np.linalg.det(A[:3, :3])) / 1000
    ijk = np.argwhere(a)
    c = ijk.mean(0)
    d = (ijk - c) @ A[:3, :3].T
    return dict(
        ml=len(ijk) * v,
        center=A[:3, :3] @ c + A[:3, 3],
        cov=d.T @ d / len(d),
        low=d.min(0),
        high=d.max(0),
        edge=int(np.any((ijk.min(0) == 0) | (ijk.max(0) == np.array(a.shape) - 1))),
    )


def axes(s):
    ev, r = np.linalg.eigh(s["cov"])
    a = np.sqrt(5 * ev)
    a *= (s["ml"] * 1000 / (4 * np.pi / 3 * np.prod(a))) ** (1 / 3)
    return r, a


def support(files, c, save=True):
    data = loadmat(files["mesh"])
    xyz, t = data["nodes_mm"], data["elems"] - 1
    frac = loadmat(files["fractions"], variable_names=["fractions"])["fractions"]
    # Fixed cube. Include every old heart element, even outside the cube.
    lo, hi = xyz[t[:, 0]].copy(), xyz[t[:, 0]].copy()
    for k in range(1, 4):
        np.minimum(lo, xyz[t[:, k]], out=lo)
        np.maximum(hi, xyz[t[:, k]], out=hi)
    subset = (((lo <= c + 90) & (hi >= c - 90)).all(1)) | (frac[:, 3] > 0)
    t = t[subset]
    pts = xyz[t]
    B = pts[:, 1:] - pts[:, :1]
    vol = np.linalg.det(B) / 6000
    assert vol.min() > 0
    node, idx = np.unique(t, return_inverse=True)
    grad = np.linalg.inv(B) * 1000 * np.sqrt(vol[:, None, None] * 1e-6)
    grad = np.concatenate([-grad.sum(2, keepdims=True), grad], axis=2)
    G = sparse.csr_matrix(
        (
            grad.ravel(),
            np.repeat(idx.reshape(-1, 4), 3, axis=0).ravel(),
            np.arange(0, grad.size + 1, 4),
        ),
        shape=(3 * len(t), len(node)),
    )
    if save:
        savemat(WORK / "support.mat", dict(G=G.tocsc(), nodes=node + 1, volume=vol))
    else:
        stored = loadmat(WORK / "support.mat")
        assert (stored["G"] != G).nnz == 0
        np.testing.assert_array_equal(stored["nodes"].ravel(), node + 1)
    return pts, frac[subset], vol


def sampled(pts, weights):
    return weights @ (pts[:, 1:] - pts[:, :1]) + pts[:, :1]


def index(x, inv, shape):
    # Both headers have a signed permutation times a diagonal matrix.
    assert np.all((inv[:3, :3] != 0).sum(axis=1) == 1)
    out = []
    for j, k in enumerate(abs(inv[:3, :3]).argmax(1)):
        z = np.floor(x[:, :, k] * inv[j, k] + inv[j, 3] + 0.5).astype(np.int32)
        z[(z < 0) | (z >= shape[j])] = shape[j] - 1 if j != 2 else 0
        out.append(z)
    return tuple(out)


def variants(img, h, s):
    A = LPS @ img.affine
    r, a = axes(s)
    rad = (s["ml"] * 1000 * 3 / (4 * np.pi)) ** (1 / 3)
    inv = np.linalg.inv(A)
    assert rad < 90 and a.max() < 90
    for name in ("native", "sphere", "ellipsoid"):
        for j, step in enumerate([0, 15, 7.5, 2, 1]):
            for ax in range(3) if j >= 3 else [0]:
                for sign in [1, -1] if j else [1]:
                    scale = (1 + sign * step / s["ml"]) ** (1 / 3) if j < 3 else 1.0
                    shift = sign * step * np.eye(3)[ax] if j >= 3 else np.zeros(3)
                    tag = name if not j else f"{name}_{j}_{ax}_{'p' if sign == 1 else 'm'}"
                    if name == "native":
                        mat = inv.copy()
                        mat[:3, 3] += inv[:3, :3] @ (s["center"] - shift / scale)
                        mat[:3, :3] /= scale
                        assert (s["low"] * scale + shift > -89).all()
                        assert (s["high"] * scale + shift < 89).all()
                        yield tag, lambda x: h[index(x, mat, h.shape)]
                    else:
                        Q = np.eye(3) / rad**2 if name == "sphere" else (r / a**2) @ r.T

                        def inside(x):
                            v = x - shift
                            return np.einsum("...i,ij,...j->...", v, Q, v) < scale**2

                        yield tag, inside


def main(second=False):
    files = paths()
    conv = js(files["conversion"])
    assert conv["phase_count"] == 12 and js(files["segmentation"])["backend_version"] == "2.18.0"
    timing = [t for t in rows(files["timing"]) if t["subject"] == files["H0"].parents[2].name]
    assert len(timing) == 12
    st, sh = mask(files["heart"])
    assert st.header.get_xyzt_units()[0] == "mm"
    static = stats(st, sh)
    c = static["center"]
    img, h = mask(files["H9" if second else "H0"])
    ref = stats(img, h)
    dx = c - ref["center"]
    print("shift", dx, "axes", axes(ref)[1], "V", ref["ml"], flush=True)
    pts, old, vol = support(files, c, save=not second)
    print("support", len(pts), "old ml", vol @ old[:, 3], flush=True)
    np.testing.assert_allclose(vol @ old[:, 3], 578.423, atol=0.001, rtol=0)
    labels = np.zeros(sh.shape, dtype=np.uint8)
    for i, k in [(4, "fat"), (2, "bone"), (1, "lung")]:
        _, a = mask(files[k], st)
        labels[a] = i
    assert not np.any(sh & np.isin(labels, (1, 2)))
    labels[sh] = 0
    back = old.copy()
    back[:, 0] += back[:, 3]
    back[:, 3] = 0
    cuts = np.sort(qmc.Sobol(3, scramble=True, seed=20261008).random_base2(12)[:1024], axis=1)
    weights = np.diff(np.pad(cuts, ((0, 0), (1, 1)), constant_values=(0, 1)), axis=1)[:, 1:]
    # Slab mask reduces time without restricting the domain of any probe.
    left = pts.min(1) - c
    right = pts.max(1) - c

    # A conservative grid of occupied blocks, expanded by 10 mm on all sides.
    # This skips exact zeros even near the cropped superior edge.
    def near(b):
        loc = (
            np.argwhere(b) @ (LPS @ img.affine)[:3, :3].T
            + (LPS @ img.affine)[:3, 3]
            - ref["center"]
        )
        assert (loc.min(0) > -89).all() and (loc.max(0) < 89).all()
        blocks = np.zeros((28, 28, 28), np.int32)
        blocks[tuple(np.floor(loc / 10 + 14).astype(int).T)] = 1
        a = np.pad(maximum_filter(blocks, size=3), ((1, 0),) * 3).cumsum(0).cumsum(1).cumsum(2)
        lo = np.clip(np.floor(left / 10 + 14).astype(int), 0, 27)
        hi = np.clip(np.floor(right / 10 + 14).astype(int) + 1, 1, 28)
        count = sum(
            (-1) ** (3 - sum(t)) * a[tuple((hi if bit else lo)[:, i] for i, bit in enumerate(t))]
            for t in np.ndindex(2, 2, 2)
        )
        return count > 0

    close = near(h)
    dist = np.linalg.norm(np.maximum(0, np.maximum(left, -right)), axis=1)
    ids = np.arange(len(left))
    print("sampled", close.sum(), (dist < 70).sum(), flush=True)
    print("sample upper limit", len(ids) * len(weights), flush=True)
    cache = []
    for chunk in np.array_split(ids, (len(ids) + 699) // 700):
        cache.append(chunk)

    def integrate(pred, keep):
        # Conditional heart occupancy for each displaced material at Q1024.
        # Use the original Q4096 material fractions as the exact reference.
        out = np.zeros((2, len(pts), 5))
        for block in cache:
            chunk = block[keep[block]]
            if not len(chunk):
                continue
            world = sampled(pts[chunk], weights)
            bg = labels[index(world, np.linalg.inv(LPS @ st.affine), labels.shape)]
            inside = pred(world - c)
            for k in (0, 1, 4):
                sel = bg == k
                both = sel & inside
                for l, q in enumerate([1024, 256]):
                    n = sel[:, :q].sum(1)
                    ratio = both[:, :q].sum(1) / np.maximum(1, n)
                    out[l, chunk, k] = back[chunk, k] * ratio
        out[:, :, 3] = -out.sum(2)
        d = back - old - out
        assert np.min(old + d) > -1e-12 and np.max(abs(d.sum(2))) < 1e-12 and not np.any(d[:, :, 2])
        return d

    allshape = {}
    for tag, pred in variants(img, h, ref):
        if second and not tag.startswith("native"):
            break
        allshape[tag] = integrate(
            pred,
            close if tag.startswith("native") else dist < (56 if tag.startswith("sphere") else 70),
        )
        if "_" not in tag:
            print("shape", tag, flush=True)
    for i in range(10 if second else 1, 12):
        src, b = mask(files["H" + str(i)], img)
        mat = np.linalg.inv(LPS @ src.affine)
        mat[:3, 3] += mat[:3, :3] @ ref["center"]
        allshape["ph" + str(i)] = integrate(lambda x: b[index(x, mat, b.shape)], near(b))
        print("phase", i, flush=True)
    table = []
    geom = []
    answers = []
    for i, t in enumerate(timing if not second else []):
        k = conv["phases"][i]
        assert k["phase_id"] == t["phase_id"] == f"phase_{i:02d}"
        assert k["affine_coordinate_system"] == "NIfTI RAS+" and tuple(k["shape"]) == img.shape
        np.testing.assert_allclose(img.header.get_zooms(), k["voxel_spacing_mm"])
        assert float(k["dicom_phase_value"]) == float(t["rr_percent"]) == PCT[i] + 100 * (i >= 9)
        assert (
            int(t["cycle_index"]) == int(i >= 9)
            and float(t["phase_percent_within_cycle"]) == PCT[i]
        )
        rr = float(t["rr_interval_ms"])
        np.testing.assert_allclose(
            [rr, float(t["time_after_cycle_r_ms"])],
            [1000 * (float(t["rpeak_end_s"]) - float(t["rpeak_start_s"])), rr * PCT[i] / 100],
        )
        a, l, u = [stats(*mask(files[p + str(i)], img)) for p in ("H", "LV", "old")]
        np.testing.assert_allclose(
            [a["ml"], l["ml"]],
            [float(t["whole_heart_ml"]), float(t["heart_ventricle_left_ml"])],
            atol=0.001,
            rtol=0,
        )
        assert (
            max(
                abs(
                    np.r_[
                        a["low"] + a["center"] - ref["center"],
                        a["high"] + a["center"] - ref["center"],
                    ]
                )
            )
            < 83
        )
        answers.append([a["ml"], l["ml"], u["ml"], *a["center"], *axes(a)[1], i])
        d = allshape["ph" + str(i) if i else "native"]
        v = (old[:, 3] + d[:, :, 3]) @ vol
        geom.append(
            dict(
                rr=1 + int(i >= 9),
                pct=PCT[i],
                H_edge=a["edge"],
                LV_edge=l["edge"],
                old_edge=u["edge"],
                rr_ms=rr,
                resolution_ms=float(t["temporal_resolution_ms"]),
                mesh_minus_mask_ml=v[0] - a["ml"],
                Q256_minus_Q1024_ml=v[1] - v[0],
                lung_displaced_ml=-vol @ d[0, :, 1],
                fat_displaced_ml=-vol @ d[0, :, 4],
            )
        )
    if not second:
        np.save(WORK / "answers.npy", answers)
        write(RUN / "coverage.csv", geom)
    batches = dict(primary=[], variation=[], check=[])

    def job(tag, shape, rho=RHO, probe=False, level=0, batch="primary"):
        check(rho)
        d = allshape[shape][level]
        columns = []
        if probe:
            for j in (1, 2, 3, 4):
                for ax in range(3) if j >= 3 else [0]:
                    p, m = [allshape[f"{shape}_{j}_{ax}_{sg}"][level] for sg in ("p", "m")]
                    step = (vol @ (p[:, 3] - m[:, 3])) if j < 3 else (4 if j == 3 else 2)
                    assert step > 0
                    columns.append(-((p - m) @ (1 / rho)) / step)
                    table.append(
                        dict(
                            job=tag,
                            dimension="V" if j < 3 else "xyz"[ax],
                            halfstep=[0, 15, 7.5, 2, 1][j],
                            denominator=step,
                            volume_diff_ml=vol @ (p[:, 3] - m[:, 3]),
                        )
                    )
        savemat(
            WORK / (tag + ".mat"),
            dict(delta=d, rho=rho, probes=np.array(columns).reshape(-1, len(d)).T),
        )
        batches[batch].append(tag)

    if second:
        for key in ["native", "ph10", "ph11"]:
            job("rr2" + key, key, probe=key == "native")
        write(RUN / "steps_rr2.csv", table)
        (WORK / "second.txt").write_text("\n".join(batches["primary"]) + "\n", encoding="ascii")
        return
    for shape in ("native", "sphere", "ellipsoid"):
        job(shape, shape, probe=True)
    for i in range(10 if second else 1, 12):
        job("ph" + str(i), "ph" + str(i))
    for sign in ["p", "m"]:
        job("v" + sign, "native_1_0_" + sign, batch="check")
        job("x" + sign, "native_3_0_" + sign, batch="check")
    for sign in [1, -1]:
        rho = RHO.copy()
        rho[3] *= np.exp(0.001 * sign)
        job("h" + ("p" if sign > 0 else "m"), "native", rho, batch="check")
    for key in ["native", "ph9", "ph10", "ph11"]:
        job("coarse" + key, key, probe=key == "native", level=1, batch="check")
        for mode in ["lung", "mix", "border", "pulse"]:
            rho = RHO.copy()
            if mode == "lung":
                rho[1] = 12.0
            if mode == "border":
                rho[3] = limits.anchor[3]
            if mode == "mix":
                f = ref["ml"] * 0.5 / answers[0 if key == "native" else int(key[2:])][0]
                assert 0 < f < 1
                rho[3] = 1 / (f / limits.anchor[3] + (1 - f) / 1.35)
            if mode == "pulse":
                t = 0 if key == "native" else (int(key[2:]) - 9)
                rho[[0, 1, 4]] *= np.exp(t * np.array([-0.0005, 0.0005, -0.00025]))
            if mode not in ("pulse", "mix") or key != "native":
                job(mode + key, key, rho, probe=key == "native", batch="variation")
    write(RUN / "steps.csv", table)
    for k, v in batches.items():
        (WORK / (k + ".txt")).write_text("\n".join(v) + "\n", encoding="ascii")
    print("geometry complete", len(geom))


if __name__ == "__main__":
    import sys

    main("--second" in sys.argv)
