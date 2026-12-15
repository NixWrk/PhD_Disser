"""Exact cell fractions for the unrotated, scaled reference voxel union."""
import numpy as np
from scipy import sparse

from motion import MODES, center_shift, load_cycle
from phases import HERE, STATUS, N, read, require, sources, write


def overlaps(n, m, scale, offset):
    """Lengths of intersections of transformed source cells j with target cells i."""
    require(scale > 0, "Scale")
    j = np.arange(n) + 0.0
    i = np.arange(m)[:, None]
    left = np.maximum(i-0.5, offset + scale*(j-0.5))
    right = np.minimum(i+0.5, offset + scale*(j+0.5))
    length = np.maximum(0, right-left)
    np.testing.assert_allclose(length.sum(axis=0), scale, rtol=0, atol=1e-10)
    return sparse.csr_matrix(length)


def fraction(mask, out_shape, scale, bias):
    """Tensor-product overlap. The grid basis is shared in every phase."""
    a = mask.astype(np.float64)
    for n, offset in zip(out_shape, bias):
        m, p, q = a.shape
        matrix = overlaps(m, n, scale, offset)
        a = (matrix @ a.reshape(m,-1)).reshape(n,p,q).transpose(1,2,0)
    require(a.min() > -1e-10 and a.max() < 1+1e-10, "Invalid cell fraction")
    return np.clip(a,0,1,out=a)


def evaluate(items, linear, pivot, lo, rr, steps, states):
    ref = items[0]
    voxel = abs(np.linalg.det(linear))/1000
    output = []
    for mode in MODES:
        previous = ref["grid"].astype(float)
        for a,b in zip(items,items[1:]):
            scale = b["scale"]
            center = ref["center"] + center_shift(b["shift"], mode)
            offset = np.linalg.solve(linear, center-pivot) - scale*ref["local_index"]
            occ = fraction(ref["mask"], b["grid"].shape, scale, offset)
            mass = occ.sum()
            volume = mass*voxel
            np.testing.assert_allclose(volume, b["volume"], rtol=0, atol=1e-8)
            grid_center = np.array([occ.sum(axis=ax) @ np.arange(n) for ax,n in zip(
                ((1, 2), (0, 2), (0, 1)), occ.shape)]) / mass
            common = occ[b["grid"]].sum()
            total = mass + N(b["grid"])
            mismatch = occ-previous
            mismatch += a["grid"]
            mismatch -= b["grid"]
            error = np.abs(mismatch, out=mismatch).sum()*voxel
            key = (str(rr), mode, str(b["pct"]))
            step, state = steps[key], states[key]
            mask = float(step["mask_change_ml"])
            output.append(dict(rr=rr, anchor=ref["pct"], mode=mode, start=a["pct"], stop=b["pct"],
                render_ml=volume, volume_error_ml=volume-b["volume"],
                render_minus_model_center_mm=np.linalg.norm(pivot + linear @ grid_center-center),
                dice=2*common/total, symmetric_diff_ml=(total-2*common)*voxel,
                mask_change_ml=mask, increment_error_ml=error, relative_error=error/mask,
                n4_minus_exact_error_ml=float(step["increment_error_ml"])-error,
                n4_minus_exact_volume_ml=float(state["render_ml"])-volume, status=STATUS))
            previous = occ
        print("exact", rr, mode, flush=True)
    return output


def main():
    def index(path, pct):
        return {(r["rr"], r["mode"], r[pct]):r for r in read(HERE / path)
                if r["form"] == "native" and r["orientation"] == "fixed"}

    steps = index("shape_changes.csv", "stop")
    states = index("shape.csv", "pct")
    require(len(steps) == 50 and len(states) == 60, "Incomplete geometry")
    files = sources()
    results = []
    for rr in (1, 2):
        results.extend(evaluate(*load_cycle(files, rr), rr, steps, states))
    write("exact.csv", results)


if __name__ == "__main__":
    main()
