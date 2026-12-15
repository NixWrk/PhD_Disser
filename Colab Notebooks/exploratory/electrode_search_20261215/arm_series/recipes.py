"""Lazy P1 edits for a future adapter. No assembly, process creation or solve."""
from arm_data import (ES, FIXED, MATERIALS, MODES, SIDES, near, np, require,
                      series, table, variant, volume)

# Nine previous components, followed by two disjoint distal additions.
PARTS = (*series.PARTS, "arm_bone", "arm_fat")


def densities(mode):
    require(mode in MODES, "not a series III mode")
    rho = series.properties(mode)
    return [*rho, rho[6], rho[8]]


def historical():
    """Comparison targets, never model parameters."""
    old = table(ES / "paired/arm_scenarios.csv")
    out = []
    for subject in ("U1", "U2"):
        base, mix = [next(r for r in old if r["subject"] == subject and r["scenario"] == tag)
                     for tag in ("base", "mix_all")]
        for row in (base, mix):
            require(all(0 <= float(row[k]) < 1e-7 for k in ("residual", "reciprocity")), "old QC")
        soft, fat = densities("base")[0], densities("base")[8]
        near(float(base["rho_ext"]), soft, "old soft")
        near(1 / float(mix["rho_ext"]), .9 / soft + .1 / fat, "conductivity mixture")
        delta = float(mix["Z"]) - float(base["Z"])
        near(delta, float(mix["delta_Z"]), "old change")
        out.append(dict(subject=subject, leads="A", source="paired_only_L0",
                        base_ohm=float(base["Z"]), mix_all_ohm=float(mix["Z"]),
                        delta_ohm=delta))
    return out


def weights(zones, bone, fat):
    """Only cells formerly 100% soft. The shoulder band contains other cells too."""
    require(np.isin(zones, range(5)).all(), "zone code")
    old = np.where(zones == 0, 4, zones.astype(int) - 1)
    w = np.zeros((len(zones), len(PARTS)))
    w[np.arange(len(zones)), old] = 1 - bone - fat
    w[:, 9], w[:, 10] = bone, fat
    require((w >= 0).all() and np.allclose(w.sum(1), 1, atol=1e-12, rtol=0), "weights")
    require(not w[old >= 3, 9:].any(), "changed material outside distal region")
    return w


def changes(anatomy, shape, material):
    """Iterate (side, element ids, old weights, new weights, moved mesh).

    For each column k add stiffness(x_new,e,w_new) - stiffness(x_old,e,w_old)
    from paired/arms.py to part k of the L0 reference. Skip zero columns.
    Affected cells are a union, never a sum of overlapping element lists.
    """
    require(shape in FIXED and material in MATERIALS, "geometry request")
    x, edits = anatomy.combine(shape)
    for side, _, poles in SIDES:
        r, c = anatomy.ref[side], edits[side]
        anatomy.audit_side(shape, x, edits, side, poles)
        ids = np.union1d(r["ids"], c["changed"])
        require((anatomy.f[ids, 0] == 1).all(), "not a pure soft reference")
        z = anatomy.z[ids]
        v = volume(x, anatomy.e[ids])
        b, f = np.zeros((2, len(ids)))
        before = weights(z, b, f)
        b0, f0 = variant(material, c["bone"], c["fat"])[:, 1:].T
        ix = np.searchsorted(ids, r["ids"])
        b[ix], f[ix] = b0, f0
        after = weights(z, b, f)
        near(v @ after[:, 9:], c["volume_ml"] @ np.column_stack([b0, f0]), "P1 volumes")
        yield side, ids, before, after, x


def blocks(anatomy, task):
    """Input stream for paired.arms.stiffness, not a series I solve_one input."""
    require(not task["hold"] and task["subject"] == anatomy.subject, "excluded or wrong CT")
    require(task["level"] == 0 and task["shape"] in FIXED, "only L0")
    require(any(q["subject"] == task["subject"] and q["leads"] == task["leads"]
                and not q["hold"] and (len(q["leads"]) == 2 or q["leads"] == ["A"])
                for q in series.tasks("base")), "unauthorized contact set")
    for side, ids, before, after, x in changes(anatomy, task["shape"], task["material"]):
        for sign, xyz, matrix in ((-1, anatomy.x, before), (1, x, after)):
            for idx, w in enumerate(matrix.T):
                keep = w > 0
                if keep.any():
                    yield side, sign, idx, xyz, anatomy.e[ids[keep]], w[keep]


def fold(j):
    """Aggregate separate arm additions into the two tissue classes for comparison."""
    j = np.asarray(j, dtype=float)
    require(j.ndim == 2 and j.shape[1] == len(PARTS) and np.isfinite(j).all(), "J11")
    out = j[:, :9].copy()
    out[:, 6] += j[:, 9]
    out[:, 8] += j[:, 10]
    return out


def inheritance(parent, barycentric, ref_vertices, new_vertices, coarse_w):
    """Local geometry check for series II. One chunk of children, inherited weights only."""
    p = np.asarray(parent)
    w = np.asarray(barycentric)
    require(p.ndim == 1 and p.dtype.kind in "iu" and (p >= 0).all()
            and (p < len(coarse_w)).all(), "child lineage")
    require(w.shape == (len(p), 4, 4) and np.isfinite(w).all() and w.min() >= -1e-7,
            "child outside parent")
    near(w.sum(2), np.ones((len(p), 4)), "barycentric sum")
    x0, x1 = w @ ref_vertices[p], w @ new_vertices[p]
    for x in (x0, x1):
        require((np.linalg.det(x[:, 1:] - x[:, :1]) > 0).all(), "inverted child")
    return x0, x1, coarse_w[p]
