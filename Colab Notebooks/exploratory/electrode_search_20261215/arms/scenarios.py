"""Material coordinates on the archived geometry. No changes to the archive."""
import csv
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import qmc

from sources import HERE, Record, require

SHAPES = ("reference", "oval", "radius", "taper", "longer", "junction", "shift")
MATERIALS = ("soft", "mixed10", "core", "layer10", "both")
BONE_MM = 12.5


def volumes(points, cells):
    p, q, r, s = points[cells].transpose(1, 0, 2)
    vol = np.einsum("ij,ij->i", q-p, np.cross(r-p, s-p))/6000.
    require(np.isfinite(vol).all() and np.all(vol > 0), "collapsed or reversed cell")
    return vol


def check_volume(points, cells, vol):
    # Independent determinant with another base vertex and cyclic ordering.
    q = points[cells]
    direct = np.linalg.det(q[:, [2, 1, 0]]-q[:, 3:])/6000.
    np.testing.assert_allclose(direct, vol, atol=1e-10, rtol=1e-10)
    return abs(direct.sum()-vol.sum())


def patch(xyz, pad, delta):
    pts = xyz[pad.faces]
    p, q, r = pts.transpose(1, 0, 2)
    s = np.linalg.norm(np.cross(q-p, r-p), axis=1)/2.
    edges = [np.linalg.norm(v-w, axis=1) for v, w in ((q, r), (r, p), (p, q))]
    h = sum(edges)/2
    heron = np.sqrt(h*(h-edges[0])*(h-edges[1])*(h-edges[2]))
    np.testing.assert_allclose(s, heron, atol=1e-9, rtol=0)
    centre = np.average((p+q+r)/3, weights=s, axis=0)
    np.testing.assert_allclose(s.sum(), pad.qc["actual_area_mm2"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(centre, np.array(pad.qc["centroid_lps_mm"])+delta, atol=1e-8, rtol=0)
    # Closest point on *this* actual triangle patch, independent of stored projection.
    import trimesh
    point = pad.p+delta
    query = np.broadcast_to(point, p.shape).copy()
    near = trimesh.triangles.closest_point(pts, query)
    gap = np.linalg.norm(near-point, axis=1).min()
    require(gap < 1.e-5, "centre off its actual patch")
    return centre, s.sum(), gap


def cdf(sorted_values, level):
    """Fraction below level of an affine scalar over each tetrahedron.

    Exact clipping by one plane. When two vertices are below the plane,
    decompose the clipped prism into three tetrahedra. No divided differences
    at repeated values.
    """
    s = sorted_values
    n = (s < level).sum(axis=1)
    f = (n == 4).astype(float)
    one, two, three = n == 1, n == 2, n == 3
    a = s[one, :1]
    f[one] = np.prod((level-a)/(s[one, 1:]-a), axis=1)
    d = s[three, 3:]
    f[three] = 1-np.prod((d-level)/(d-s[three, :3]), axis=1)
    a, b, c, d = s[two].T
    p, r = (level-a)/(c-a), (level-a)/(d-a)
    t, u = (level-b)/(c-b), (level-b)/(d-b)
    f[two] = p*r + p*(1-r)*u + (1-p)*t*u
    require(np.isfinite(s).all() and f.min() >= -1e-12 and f.max() <= 1+1e-12, "invalid fraction")
    return np.clip(f, 0, 1)


def fractions(radial, cells, vol):
    s = np.sort(radial[cells], axis=1)
    core = cdf(s, BONE_MM)
    level = brentq(lambda t: float(vol @ cdf(s, t) - .9*vol.sum()), BONE_MM, s.max()+1.)
    shell = 1-cdf(s, level)
    require(np.all(core*shell == 0) and np.all(core+shell <= 1)
            and abs(shell @ vol-.1*vol.sum()) < 1e-7, "overlap or layer volume")
    return core, shell, level


def independently_sample(radial, cells, vol, level):
    # Deterministic volume control on the linearly interpolated radial coordinate.
    w = np.diff(np.column_stack([np.zeros(256), np.sort(qmc.Sobol(
        3, scramble=True, seed=261215).random_base2(8), axis=1), np.ones(256)]), axis=1)
    out = []
    s = radial[cells]
    for threshold in (BONE_MM, level):
        partial = (s.min(1) < threshold) & (s.max(1) >= threshold)
        exact = vol[s.max(1) < threshold].sum()
        below = (s[partial] @ w.T) < threshold
        out.append([exact + vol[partial] @ below[:, :q].mean(1) for q in (64, 256)])
    return np.array([out[0], vol.sum()-np.array(out[1])])


def partition(d, a):
    signed = a.sign*d.xyz[:, 0]
    distal = (signed > a.bound)[d.elements].all(1)
    np.testing.assert_array_equal(distal, np.isin(d.zone, (1, 2, 3)) &
                                  (signed[d.elements[:, 0]] > 0))
    require(np.all(d.frac[distal, 0] == 1), "unexpected tissue in reference extension")
    joint = (d.zone == 4) & (signed[d.elements[:, 0]] > 0)
    ids = np.flatnonzero(distal)
    e = d.elements[ids]
    v = volumes(d.xyz, e)
    with (HERE.parent/"geometry/arm_materials.csv").open(encoding="utf-8") as file:
        old, = [r for r in csv.DictReader(file) if r["participant"] == d.code and
                r["side"] == a.side and r["q"] == "4096"]
    require(len(e) == int(old["whole_elements"]) and abs(v.sum()-float(old["selected_ml"])) <= .00005,
            "reference volume")
    u = signed-a.sign*a.cut
    radial = np.linalg.norm(d.xyz[:, 1:]-a.yz, axis=1)
    pts = np.stack([pad.p for pad in a.pads])
    distances, index = cKDTree(pts).query(d.xyz[e].mean(axis=1))
    np.testing.assert_array_equal(d.zone[ids], np.where(distances <= 15, index+1, 3))
    # In the junction deform only cells separated from the reconstruction
    # aperture by a supporting plane, with >1 mm reserve on the CT side.
    centre = (d.lo[:2]+d.hi[:2])/2
    xy = np.column_stack([ax[i] for ax, i in zip(d.axes, np.nonzero(d.valid))])-centre
    radius = np.linalg.norm(xy, axis=1).max()+np.linalg.norm(d.spacing[:2])/2
    candidates = np.flatnonzero((signed[d.elements].min(1) > a.sign*a.join-1)
                                & ~distal & (d.frac[:, 0] == 1))
    coords = d.xyz[d.elements[candidates], :2]-centre
    normal = coords.mean(1)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    gap = np.einsum("nti,ni->nt", coords, normal).min(1)-radius
    guard = distal.copy()
    guard[candidates[gap > 1.]] = True
    movable = np.zeros(len(d.xyz), bool)
    movable[d.elements[guard]] = True
    movable[d.elements[~guard]] = False
    free = np.zeros(len(d.xyz), bool)
    free[e] = True
    free[d.elements[~distal]] = False
    cross = (signed > a.bound)[d.elements].any(1) & ~distal
    pairs = face_pairs(d.elements, ids, np.flatnonzero(cross))
    return Record(ids=ids, joint=np.flatnonzero(joint), e=e, v=v, u=u, radial=radial, free=free,
                  guard=guard, movable=movable, points=pts, pairs=pairs)


def face_pairs(elements, selected, crossing):
    """Interior and proximal shared triangular faces. No vertex-only adjacency."""
    ids = np.r_[selected, crossing]
    cells = elements[ids]
    require(cells.max() < 2**20, "face index overflow")
    triangles = cells[:, [[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1, 3)
    triangles.sort(axis=1)
    i, j, k = triangles.astype(np.int64, copy=False).T
    keys = (i << 40) + (j << 20) + k
    order = np.argsort(keys)
    adj = np.flatnonzero(np.diff(keys[order]) == 0)
    require(np.all(np.diff(adj) > 1), "multiple tetrahedra on face")
    aa, bb = order[adj], order[adj+1]
    left = np.minimum(aa, bb)//4
    right = np.maximum(aa, bb)//4
    keep = left < len(selected)
    return Record(i=left[keep], j=right[keep], tri=triangles[aa[keep]], ids=ids)


def continuity(d, part, threshold, fraction, tissue):
    pairs = part.pairs
    r = part.radial[pairs.tri]
    through = (r.min(1) < threshold if tissue == 2 else r.max(1) > threshold)
    proximal = through & (pairs.j >= len(part.e))
    nearby = pairs.ids[pairs.j[proximal]]
    inner = through & ~proximal
    graph = coo_matrix((np.ones(inner.sum(), dtype=np.uint8),
                        (pairs.i[inner], pairs.j[inner])), shape=(len(part.e),)*2).tocsr()
    _, labels = connected_components(graph, directed=False)
    n = len(np.unique(labels[fraction > 1e-12]))
    return n, len(nearby), int(np.count_nonzero(d.frac[nearby, tissue] > 0))


def deform(d, a, part, shape, strength=1., pilot=False):
    u = part.u
    rel = d.xyz[:, 1:]-a.yz
    x = d.xyz.copy()
    if shape in ("oval", "radius"):
        factor = np.sin(np.pi*np.clip((u-30)/80, 0, 1))**2
        factor[(u <= 30) | (u >= 110)] = 0
        if shape == "oval":
            x[:, 1] -= .12*factor*rel[:, 0]
        else:
            x[:, 1:] -= .06*factor[:, None]*rel
    elif shape == "taper":
        x[:, 1:] -= .10*np.clip((u[:, None]-130)/50, 0, 1)*rel
    elif shape == "longer":
        x[:, 0] += a.sign*20*np.clip((u-130)/50, 0, 1)
    elif shape == "junction":
        # At most 0.6 mm inward on synthetic cells across the cut, fixed pads.
        t = np.clip(1-abs(u)/15, 0, 1)
        w = np.where(part.movable, t*t*(3-2*t), 0.)
        x[:, 1:] -= .6*w[:, None]*rel/np.maximum(a.r, part.radial[:, None])
    elif shape == "shift":
        # A separate combined trial. Translate patch vertices rigidly with the surface.
        t = np.clip((u-7)/9, 0, 1)
        x[:, 2] -= 2*t*t*(3-2*t)*(1 if pilot else part.free)
    else:
        require(shape == "reference", "unknown form")
    if strength != 1.:
        x = d.xyz + strength*(x-d.xyz)
    moved = np.any(x != d.xyz, axis=1)
    require((shape == "reference") == (not moved.any()), "missing or unexpected change")
    affected = moved[d.elements].any(1)
    if pilot:
        return x, moved, affected
    require(np.all(part.guard[affected]), "possible change to CT domain")
    if shape != "junction":
        require(np.isin(np.flatnonzero(affected), part.ids).all(), "change outside distal set")
    else:
        require(np.any(moved & (u < 0)), "no proximal change")
    return x, moved, affected


def variant(blueprint, core, shell):
    empty = np.zeros_like(core)
    b = core if blueprint in ("core", "both") else empty
    f = shell if blueprint in ("layer10", "both") else empty
    if blueprint == "mixed10":
        f = np.full_like(core, .10)
    require(blueprint in MATERIALS, "unknown composition")
    w = np.column_stack([1-b-f, b, f])
    require(np.all(w >= 0) and np.allclose(w.sum(1), 1, atol=1.e-12, rtol=0),
            "invalid material balance")
    return w
