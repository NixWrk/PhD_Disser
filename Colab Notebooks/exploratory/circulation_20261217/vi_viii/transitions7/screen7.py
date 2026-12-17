"""Проверка пересечений с маской кости и внешней областью без сетки и без решателя."""
from itertools import product
from inputs7 import check, np

EPS = 1.e-9
CORNERS = np.array(list(product((0, 1), repeat=3)))


def peak(values):
    return int(np.max(values, initial=0))


def conflict(labels, gap):
    """Положительный зазор означает разделение. Касание не разрешает передачу."""
    hit = peak(labels[gap < -EPS])
    if hit:
        return ("clear", "bone", "outside")[hit]
    return "touch" if np.any(gap <= EPS) else "clear"


def sat_gap(delta, M):
    """15 направлений разделяющей оси двух параллелепипедов в единицах статической сетки."""
    axes = np.vstack([np.eye(3), np.linalg.inv(M),
                      np.cross(np.eye(3)[:, None], M.T[None, :]).reshape(-1, 3)])
    axes = axes[np.linalg.norm(axes, axis=1) > 1.e-12]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    radius = .5*(np.abs(axes).sum(1) + np.abs(axes @ M).sum(1))
    return np.max(np.abs(delta @ axes.T) - radius, axis=1)


def quadratic(x, Q):
    return np.einsum("ni,ij,nj->n", x, Q, x)


def minimum_on_cells(delta, Q):
    """Минимум положительной квадратичной формы на каждом единичном кубе."""
    result = np.full(len(delta), np.inf)
    for code in product((-1, 0, 1), repeat=3):
        fixed = np.flatnonzero(code)
        free = np.flatnonzero(np.array(code) == 0)
        x = delta + np.array(code)*.5
        if len(free):
            block = np.linalg.solve(Q[np.ix_(free, free)], Q[np.ix_(free, fixed)])
            x[:, free] = -x[:, fixed] @ block.T
        ok = (np.abs(x-delta) <= .5+1.e-12).all(1)
        result[ok] = np.minimum(result[ok], quadratic(x[ok], Q))
    check(np.isfinite(result).all(), "minimum")
    return result


def continuous(labels, center, Q):
    extent = np.sqrt(np.diag(np.linalg.inv(Q)))
    lo = np.floor(center-extent+.5-EPS).astype(int)
    hi = np.ceil(center+extent+.5+EPS).astype(int)
    if np.any(lo < 0) or np.any(hi > labels.shape):
        return "field_limit"
    ix = np.argwhere(labels[tuple(map(slice, lo, hi))]) + lo
    delta = ix-center
    d2 = quadratic(delta, Q)
    inside = d2 < 1-EPS
    if inside.any():
        return conflict(labels[tuple(ix[inside].T)], d2[inside]-1)
    # Неравенство треугольника в норме Q исключает удалённые ячейки.
    radius = np.sqrt(quadratic(CORNERS-.5, Q).max())
    keep = d2 <= (1+radius+EPS)**2
    if not keep.any():
        return "clear"
    return conflict(labels[tuple(ix[keep].T)], minimum_on_cells(delta[keep], Q)-1)


def pyramid(mask):
    levels = [mask]
    for _ in range(3):
        m = levels[-1]
        for j in range(3):
            m = np.maximum.reduceat(m, np.arange(0, m.shape[j], 2), axis=j)
        levels.append(m)
    return levels


def integral(labels):
    out = np.zeros(np.add(labels.shape, 1), np.int32)
    out[1:, 1:, 1:] = labels > 0
    for j in range(3):
        out.cumsum(axis=j, out=out)
    return out


def count(table, lo, hi):
    x, y, z = lo.T
    i, j, k = hi.T
    return (table[i,j,k]-table[i,j,z]-table[i,y,k]-table[x,j,k]
            + table[i,y,z]+table[x,j,z]+table[x,y,k]-table[x,y,z])


def native(labels, table, levels, transform):
    M, t = transform[:3, :3], transform[:3, 3]
    cells = np.argwhere(levels[-1])
    for n in reversed(range(len(levels))):
        step = 2**n
        x = cells*step
        size = np.minimum(step, levels[0].shape-x)
        center = (x+(size-1)/2) @ M.T + t
        extent = size @ np.abs(M.T) * .5
        lo = np.floor(center-extent+.5-EPS).astype(int)
        hi = np.ceil(center+extent+.5+EPS).astype(int)
        border = (lo < 0).any(1) | (hi > labels.shape).any(1)
        cap = np.array(labels.shape)
        keep = border | (count(table, lo.clip(0, cap), hi.clip(0, cap)) > 0)
        if not keep.any():
            return "clear"
        if n:
            children = (cells[keep, None, :]*2 + CORNERS).reshape(-1, 3)
            children = children[(children < levels[n-1].shape).all(1)]
            cells = children[levels[n-1][tuple(children.T)]]
    if border.any():
        return "field_limit"
    # Точная проверка на уровне полных вокселей после исключения пустых блоков.
    lo, hi, center = lo[keep], hi[keep], center[keep]
    offsets = np.indices(np.max(hi-lo, axis=0)).reshape(3, -1).T
    ix = lo[:, None, :] + offsets
    i, j = np.nonzero((ix < hi[:, None, :]).all(2))
    loc = ix[i, j]
    tag = labels[tuple(loc.T)]
    take = tag > 0
    return conflict(tag[take], sat_gap(loc[take]-center[i[take]], M))


def classify(packs, masks, static):
    labels, inv = static
    to_lps = np.linalg.inv(inv)[:3, :3]
    index = integral(labels)
    levels = {i: pyramid(m) for i, (m, _) in masks.items()}
    result = {}
    for pair, items in packs.items():
        row = {}
        for name, item in items.items():
            i = item["source"]
            if item["form"] == "native":
                T = inv @ item["source_lps_to_static_lps"] @ masks[i][1]
                row[name] = native(labels, index, levels[i], T)
            else:
                center = inv[:3, :3] @ item["center_mm"] + inv[:3, 3]
                Q = to_lps.T @ item["Q_mm_inv2"] @ to_lps
                row[name] = continuous(labels, center, Q)
        result[pair] = row
    return result
