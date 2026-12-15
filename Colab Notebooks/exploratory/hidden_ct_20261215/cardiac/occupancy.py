"""Fraction of target voxels occupied by a transformed model, on an extended grid."""
from itertools import product
import numpy as np
from scipy import ndimage as ndi

from phases import N, require


def prepare(mask):
    """Bit 0: foreground. Bit 1: touches change within the 3^3 neighborhood."""
    padded = np.pad(mask, 1).astype(np.uint8)
    border = ndi.maximum_filter(padded, 3) != ndi.minimum_filter(padded, 3)
    return padded + np.uint8(2)*border


def native(state, shape, matrix, bias):
    """Input coordinates = matrix @ output coordinates + bias, both in voxel units."""
    # A subpoint moves by <1 source voxel on each axis. A single-neighbor
    # halo in source space is therefore sufficient, including at the FOV.
    require(abs(matrix).sum(axis=1).max() < 2, "Expand interpolation halo")
    offset = bias + 1
    code = ndi.affine_transform(state, matrix, offset, output_shape=shape,
                                order=0, mode="grid-constant", prefilter=False)
    loc = np.nonzero(code >= 2)
    raw = (code & 1).astype(bool)
    coords = matrix @ np.stack(loc) + offset[:, None] + 0.5

    def inside(delta):
        shift = matrix @ delta
        ids = np.floor(coords + shift[:, None]).astype(np.int32)
        # Border coordinates can round one index beyond the empty padding.
        for j, dim in enumerate(state.shape):
            np.clip(ids[j], 0, dim-1, out=ids[j])
        return state[tuple(ids)] & 1

    return raw, loc, inside


def quadratic(grid, q):
    a, b, c = grid
    return (a*a*q[0, 0] + b*b*q[1, 1] + c*c*q[2, 2] +
            2*(a*b*q[0, 1] + a*c*q[0, 2] + b*c*q[1, 2]))


def ellipsoid(shape, q, center):
    """(i-c)'Q(i-c) <= 1 in target voxel units."""
    grid = np.ogrid[tuple(slice(n) for n in shape)]
    z = [a-c for a, c in zip(grid, center)]
    d2 = quadratic(z, q)
    margin = max(np.sqrt(quadratic(c, q)) for c in product((-0.5, 0.5), repeat=3))
    require(margin < 1, "Grid too coarse")
    loc = np.nonzero((d2 >= (1-margin)**2) & (d2 <= (1+margin)**2))
    coords = np.stack(loc) - center[:, None]

    def inside(delta):
        return quadratic(coords + delta[:, None], q) <= 1

    return d2 <= 1, loc, inside


def integrate(loc, inside, n):
    """Uniform midpoint quadrature at n³ subcells of uncertain cells."""
    require(n in (1, 2, 4), "Unsupported subgrid")
    count = np.zeros(len(loc[0]), np.uint8)
    for offset in product((np.arange(n)+0.5)/n-0.5, repeat=3):
        count += inside(np.asarray(offset))
    return count.astype(np.float32)/(n**3)


def score(target, raw, loc, fractions, voxel_ml):
    """True target cells are binary, model is binary except on loc."""
    residual = fractions.astype(float) - raw[loc]
    count = N(raw) + residual.sum()
    common = N(raw & target) + residual[target[loc]].sum()
    total = count + N(target)
    return dict(render_ml=count*voxel_ml, dice=2*common/total,
                symmetric_diff_ml=(total-2*common)*voxel_ml,
                missed_ml=(N(target)-common)*voxel_ml, excess_ml=(count-common)*voxel_ml)


def centroid(raw, loc, fractions):
    """First moment of the cell-averaged representation (not subpoint locations)."""
    mass = N(raw)
    residual = fractions.astype(float) - raw[loc]
    moment = np.array([raw.sum(axis=ax) @ np.arange(n) for ax, n in zip(
        ((1, 2), (0, 2), (0, 1)), raw.shape)], dtype=float)
    return (moment + np.array([(r*residual).sum() for r in loc])) / (mass + residual.sum())


def contrast(previous, current, a, b, voxel_ml):
    """Integrated absolute mismatch of two increments of cell fractions."""
    # Store only the changed indices of each partial-volume representation.
    left, ix, x = previous
    right, iy, y = current
    grid = right.astype(np.float32) - left
    grid[iy] += y - right[iy]
    grid[ix] -= x - left[ix]
    grid -= b
    grid += a
    return np.abs(grid, out=grid).sum(dtype=np.float64)*voxel_ml
