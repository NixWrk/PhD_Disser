"""Continuous shape recipes and two reversible, pointwise tissue replacement rules."""
from itertools import product

from inputs_iv import check, motion, np, nib, ph, RR
from scipy import ndimage as ndi

LPS = np.diag([-1., -1., 1., 1.])
SOFT, LUNG, BONE, HEART, FAT, OUT = range(6)
TISSUES = {SOFT: "soft", LUNG: "lung", FAT: "fat"}
POLICIES = ("soft", "nearest")


def close(a, b, tol=1e-8):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def static_map(paths):
    """Same priority and static centroid as SKT1, with explicit domain and bone."""
    st = nib.load(paths["heart"])
    check(st.header.get_xyzt_units()[0] == "mm", "Static units")
    aff = LPS @ st.affine
    labels = np.zeros(st.shape, np.uint8)
    for k, name in [(FAT, "fat"), (HEART, "heart"), (BONE, "bone"), (LUNG, "lung"), (OUT, "body")]:
        im = nib.load(paths[name])
        close(im.affine, st.affine, 1e-6)
        a = np.asanyarray(im.dataobj)
        check(a.shape == st.shape and a.dtype == np.uint8 and a.min() == 0 and a.max() == 1, name)
        if k == OUT:
            check(not np.any((a == 0) & (labels != SOFT)), "Material outside body")
            labels[a == 0] = OUT
        else:
            labels[a == 1] = k
        if k == HEART:
            n = int(a.sum())
    h = labels == HEART
    check(n == ph.N(h), "Static heart conflict")
    center = nib.affines.apply_affine(aff, ndi.center_of_mass(h))
    # Restrict the distance transform to the heart and a halo, certify the halo.
    box = motion.box(h)
    crop = tuple(slice(max(0, r.start - 8), min(s, r.stop + 8)) for r, s in zip(box, h.shape))
    slab = labels[crop]
    target = h[crop]
    spacing = nib.affines.voxel_sizes(aff)
    eligible = np.isin(slab, tuple(TISSUES))
    check(eligible.any(), "Missing eligible material")
    dist, ids = ndi.distance_transform_edt(~eligible, sampling=spacing, return_indices=True)
    loc = np.nonzero(target)
    d = dist[loc]
    for j in range(3):
        limit = np.minimum(loc[j]+1, slab.shape[j]-loc[j]) * spacing[j]
        check(np.all(d < limit), "Expand tissue halo")
    nearest = labels.copy()
    nearest[crop][loc] = slab[tuple(ids[j][loc] for j in range(3))]
    check(not np.any(nearest == HEART), "Unknown nearest label")
    return dict(labels=labels, nearest=nearest, affine=aff, center=center)


def tissue_at(static, xyz):
    """Sample static labels at arbitrary LPS points, preserving out-of-grid state."""
    ijk = np.floor(nib.affines.apply_affine(np.linalg.inv(static["affine"]), xyz) + .5).astype(int)
    valid = ((ijk >= 0) & (ijk < static["labels"].shape)).all(axis=-1)
    result = []
    for key in ("labels", "nearest"):
        a = np.full(valid.shape, OUT, dtype=np.uint8)
        a[valid] = static[key][tuple(ijk[valid].T)]
        result.append(a)
    return result


def map_grid(static, world, shape):
    """Fast exact lookup at the dynamic voxel centres for parallel axes."""
    mat = np.linalg.solve(static["affine"], world)
    close(mat[:3, :3], np.diag(np.diag(mat[:3, :3])), 1e-12)
    ix = [np.floor(mat[j, j] * np.arange(s) + mat[j, 3] + .5).astype(int)
          for j, s in enumerate(shape)]
    ok = [(v >= 0) & (v < n) for v, n in zip(ix, static["labels"].shape)]
    idx = np.ix_(*(v.clip(0, n-1) for v, n in zip(ix, static["labels"].shape)))
    result = []
    for name in ("labels", "nearest"):
        a = static[name][idx]
        for j in range(3):
            np.moveaxis(a, j, 0)[~ok[j]] = OUT
        result.append(a)
    return result


def background(old, nearest, policy):
    check(policy in POLICIES, "Unknown replacement")
    fill = SOFT if policy == "soft" else nearest
    result = np.where(old == HEART, fill, old).astype(np.uint8)
    check(np.all(np.isin(result[old == HEART], tuple(TISSUES))), "Invalid fill")
    return result


def assign(base, heart):
    """Apply each state to the same template, never propagate a previous fill."""
    check(heart.dtype == bool and heart.shape == base.shape and not np.any(base == HEART),
          "Invalid partition")
    check(not np.any(heart & ((base == BONE) | (base == OUT))), "Bone or domain conflict")
    return np.where(heart, HEART, base).astype(np.uint8)


def flux(a, b, old, nearest, voxel_ml):
    """Counts are exact for the discrete heart masks. Materials use centre sampling."""
    check(a.dtype == b.dtype == bool and a.shape == b.shape == old.shape == nearest.shape,
          "Geometry grid mismatch")
    change = a ^ b
    ij = np.nonzero(change)
    old, near, left, right = old[ij], nearest[ij], a[ij], b[ij]
    count = lambda x: int(ph.N(x)) * voxel_ml
    row = dict(released_ml=count(left), occupied_ml=count(right),
               unknown_release_ml=count(left & (old == HEART)),
               unknown_occupied_ml=count(right & (old == HEART)),
               policy_difference_ml=count((old == HEART) & (near != SOFT)))
    for policy in POLICIES:
        base = background(old, near, policy)
        start, end = assign(base, left), assign(base, right)
        check(np.array_equal(start == HEART, left) and np.array_equal(end == HEART, right),
              "Ownership mismatch")
        for direction, selector, material in (("released", left, end), ("occupied", right, start)):
            values = {policy+"_"+direction+"_"+name+"_ml": count(selector & (material == k))
                      for k, name in TISSUES.items()}
            close(sum(values.values()), row[direction + "_ml"])
            row.update(values)
    return row


def geometry(mask, affine, stamp, index):
    box = motion.box(mask)
    local = affine.copy()
    local[:3, 3] = nib.affines.apply_affine(affine, [s.start for s in box])
    fit = motion.fit_reduced_models(mask[box], local)
    e = fit["ellipsoid_volume_scaled"]
    check(not e["orientation_degenerate"], "Principal axes unresolved")
    return dict(index=index, rr=stamp["rr"], pct=stamp["pct"], t_ms=stamp["t_ms"],
                center=fit["moments"]["centroid_mm"], H_ml=fit["moments"]["volume_ml"],
                axes=e["axes_matrix"], radii=e["semi_axes_mm"], radius=fit["sphere"]["radius_mm"])


def settings():
    # V volume, D residual shape, T centre, R orientation. Sphere has no R or D.
    for form in ("native", "ellipsoid", "sphere"):
        bits = (False, True) if form != "sphere" else (False,)
        for v, d, move, rotate in product((False, True), bits, motion.MODES, bits):
            yield form, v, d, move, rotate


def recipe(ref, phase, pivot, form, v, d, move, rotate):
    check(ref["rr"] == phase["rr"] and ref["pct"] == RR[ref["rr"]][0], "Wrong reference")
    check(form in motion.FORMS and not (form == "sphere" and (d or rotate)), "Invalid shape")
    src = phase if d else ref
    goal = phase["H_ml"] if v else ref["H_ml"]
    scale = np.cbrt(goal / src["H_ml"])
    rot = motion.frame_rotation(ref["axes"], phase["axes"])
    # Remove the orientation of the source if D is isolated. The all-on state
    # uses the actual target mask, with identity linear part, without resampling.
    R = np.eye(3) if d == rotate else (rot if rotate else rot.T)
    center = pivot + motion.center_shift(phase["center"] - ref["center"], move)
    A = scale * R
    close(np.linalg.det(A) * src["H_ml"], goal)
    close(R.T @ R, np.eye(3))
    item = dict(form=form, volume_ml=float(goal), center_mm=center.tolist(),
                V=v, D=d, T=move, R=rotate, source=src["index"])
    if form == "native":
        M = np.eye(4)
        M[:3, :3] = A
        M[:3, 3] = center - A @ src["center"]
        close(nib.affines.apply_affine(M, src["center"]), center)
        item["source_lps_to_static_lps"] = M.tolist()
    else:
        axes = src["radii"] if form == "ellipsoid" else np.repeat(src["radius"], 3)
        B = A @ src["axes"] @ np.diag(axes)
        Q = np.linalg.inv(B @ B.T)
        close(4*np.pi / (3000*np.sqrt(np.linalg.det(Q))), goal)
        item["Q_mm_inv2"] = Q.tolist()
    return item


def inside(item, xyz, mask=None, affine=None):
    """xyz is N x 3 in static LPS mm. For native use the indicated cropped mask."""
    if item["form"] != "native":
        z = xyz - item["center_mm"]
        return np.einsum("ni,ij,nj->n", z, item["Q_mm_inv2"], z) <= 1
    inv = np.linalg.inv(np.array(item["source_lps_to_static_lps"]) @ affine)
    ij = np.floor(nib.affines.apply_affine(inv, xyz) + .5).astype(int)
    valid = ((ij >= 0) & (ij < mask.shape)).all(axis=1)
    result = np.zeros(len(xyz), bool)
    result[valid] = mask[tuple(ij[valid].T)]
    return result


def key(form, v, d, move, rotate):
    return f"{form}_V{int(v)}D{int(d)}T{move}R{int(rotate)}"


FULL = key("native", True, True, "xyz", True)
DEFORM = key("native", False, True, "fixed", False)
