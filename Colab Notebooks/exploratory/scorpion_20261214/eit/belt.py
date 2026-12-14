"""Read-only replay of the five transverse sections. No coordinates are exported."""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
ARCHIVE = PROJECT / "Colab Notebooks/Отчёт_ГПХ_РНЦХ/pulmovista_check_20261028/local"
RUN = ARCHIVE / "belt_calibration_20261209_run3"
LEVELS = (0, -20, -10, 10, 20)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source():
    meta = loadmat(RUN / "progress.local.mat", variable_names=["inputs"], simplify_cells=True)["inputs"]
    config = ARCHIVE / "patient_config_v3.local.json"
    driver = PROJECT / "MATLAB_TRKG4_real_subjects/tools/pulmovista_belt_calibration.m"
    require(digest(driver) == meta["script"] and digest(config) == meta["config"], "Run inputs changed")
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    mesh = Path(cfg["mesh_path"])
    require(digest(mesh) == meta["mesh"] == "a523b6eaa3cd235bbb5c15c7e0a53ffc5ad0ae2c4f1b4475835657d098de6f2c", "Unexpected mesh")
    mat = loadmat(mesh, variable_names=["nodes_mm", "boundary"])
    ref = ARCHIVE / "patient_v3/electrode_centres_m.csv"
    require(digest(ref) == "e3f2a15022b3ebd8ff0088a8c734b1b51f44239d8a14c72bc304d9868e7be79c", "Reference changed")
    nodes = mat["nodes_mm"] * 1e-3
    faces = mat["boundary"].astype(np.int64) - 1
    require(nodes.shape == (494051, 3) and faces.shape == (500054, 3), "Unexpected mesh size")
    require(0 <= faces.min() and faces.max() < len(nodes), "Bad face index")
    return cfg, nodes, faces, np.loadtxt(ref, delimiter=",")


def section(nodes, faces, z):
    """For a transverse cut away from vertices, identify points by mesh edge."""
    d = nodes[:, 2] - z
    require(np.min(abs(d)) > 1e-14, "Plane through a vertex needs a separate rule")
    side = (d < 0)[faces]
    a = faces[side.any(axis=1) & ~side.all(axis=1)]
    require(len(a) > 2, "Empty section")
    b = np.roll(a, -1, axis=1)
    crossed = (d[a] < 0) != (d[b] < 0)
    pairs = np.sort(np.column_stack((a[crossed], b[crossed])), axis=1)
    edges, ids = np.unique(pairs, axis=0, return_inverse=True)
    lo, hi = edges.T.copy()
    swap = d[lo] > d[hi]
    lo[swap], hi[swap] = hi[swap], lo[swap]
    delta = nodes[hi] - nodes[lo]
    pts = nodes[lo] + (-d[lo] / delta[:, 2])[:, None] * delta
    seg = ids.reshape(-1, 2)
    # MATLAB unique(segment,'rows') is lexicographic on each triangle.
    first, second = pts[seg[:, 0]], pts[seg[:, 1]]
    rev = (first[:, 0] > second[:, 0]) | ((first[:, 0] == second[:, 0]) & (first[:, 1] > second[:, 1]))
    seg[rev] = seg[rev, ::-1]
    return pts, seg


def seam(points, segments, xy):
    """BeltLine.m:112-157, normal Oz = +Z, Oy = -Y. Split the starting segment."""
    a, b = points[segments[:, 0]], points[segments[:, 1]]
    dx = points[:, 0] - xy[0]
    require(np.all(dx != 0), "Ambiguous seam through a vertex")
    ix = np.flatnonzero(dx[segments[:, 0]] * dx[segments[:, 1]] < 0)
    require(len(ix) >= 2, "No two crossings of the start plane")
    line = b[ix] - a[ix]
    hits = a[ix] + ((xy[0] - a[ix, 0]) / line[:, 0])[:, None] * line
    k = hits[:, 1].argmin()
    start = hits[k]
    i = ix[k]
    u, v = segments[i]
    if np.cross(start - [*xy, start[2]], b[i] - a[i])[2] <= 0:
        u, v = v, u
    s = len(points)
    return np.vstack((points, start)), np.vstack(([u, s], [s, v], segments[:i], segments[i+1:]))


def legacy(points, segments, tol=1e-6):
    """First matching endpoint in source order. The last closing edge is implicit."""
    used = np.zeros(len(segments), dtype=bool)
    used[0] = True
    path = list(segments[0])
    wrong = []
    near = cKDTree(points).query_ball_tree(cKDTree(points), tol)
    incident = [[] for _ in points]
    for j, (a, b) in enumerate(segments):
        incident[a].append(2*j)
        incident[b].append(2*j+1)
    ends = segments.ravel()
    while len(path) < len(segments):
        cur = path[-1]
        hit = min((k for q in near[cur] for k in incident[q]
                   if not used[k//2] and np.linalg.norm(points[q]-points[cur]) < tol), default=None)
        if hit is None:
            return "broken", len(path)+1, wrong, None
        if cur != ends[hit]:
            wrong.append((len(path)+1, float(np.linalg.norm(points[cur]-points[ends[hit]])*1e6)))
        used[hit//2] = True
        path.append(ends[hit ^ 1])
    closed = set(segments[~used][0]) == {path[0], path[-1]}
    return ("closed" if closed else "bad_seam"), None, wrong, points[np.roll(path, -1)]


def ordered(points, segments):
    """Strict single cycle, no rounding, gap filling, smoothing or discarded islands."""
    adj = [[] for _ in points]
    for u, v in segments:
        require(u != v and v not in adj[u], "Duplicate or zero edge")
        adj[u].append(v)
        adj[v].append(u)
    require(all(len(row) == 2 for row in adj), "Open or branching section")
    previous, first = segments[0]
    path = [first]
    while True:
        a, b = adj[path[-1]]
        nxt = a if b == previous else b
        if nxt == first:
            break
        previous = path[-1]
        path.append(nxt)
        require(len(path) <= len(points), "Traversal did not close")
    require(len(set(path)) == len(path) == len(points) == len(segments), "Multiple contours")
    return points[path]


def arc_points(ring, rotation_mm=0, offsets_mm=None):
    """Return centres in metres in memory, at the same half-pitch phase as run3."""
    closed = np.vstack((ring, ring[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    require(lengths.min() > 1e-9, "Degenerate edge")
    s = np.r_[0., np.cumsum(lengths)]
    arc = (np.arange(16) + .5) * s[-1] / 16 + rotation_mm / 1000
    if offsets_mm is not None:
        off = np.asarray(offsets_mm, float)
        require(off.shape == (16,) and np.all(np.isfinite(off)), "Bad offsets")
        arc += off / 1000
    require(np.min(np.diff(np.r_[arc, arc[0]+s[-1]])) >= .030, "Nominal contact overlap")
    centres = np.column_stack([np.interp(arc % s[-1], s, x) for x in closed.T])
    return centres, s[-1]


def audit():
    cfg, nodes, faces, ref = source()
    rows = []
    for dz in LEVELS:
        z = cfg["belt_height_m"] + dz/1000 + 1e-5
        raw, seg = section(nodes, faces, z)
        pts, pairs = seam(raw, seg, cfg["belt_origin_xy_m"])
        status, stop, wrong, old = legacy(pts, pairs)
        ring = ordered(pts, pairs)
        centres, length = arc_points(ring)
        if dz == 0:
            require(np.max(np.linalg.norm(centres-ref, axis=1)) < 1e-6, "Centre numbering mismatch")
        if old is not None and not wrong:
            require(np.array_equal(old, ring), "Different order on intact contour")
        rows.append(dict(dz_mm=dz, z_mm=round(z*1000, 3), segments=len(seg),
                         close_pairs_under_1um=len(cKDTree(raw).query_pairs(1e-6)),
                         legacy_status=status, legacy_failure_step=stop,
                         wrong_matches=len(wrong), first_wrong_step=wrong[0][0] if wrong else None,
                         first_wrong_gap_um=round(wrong[0][1], 6) if wrong else None,
                         visited_edges=len(ring)-1, perimeter_mm=round(length*1000, 6),
                         max_reference_error_mm=round(float(np.max(np.linalg.norm(centres-ref, axis=1))*1000), 12)
                         if dz == 0 else None))
    return rows


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
