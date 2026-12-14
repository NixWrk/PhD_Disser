"""Critical check of the pulse wave, separately from EIT. No alignment of sessions."""
import argparse
import sys
import numpy as np
from scipy import signal
from scipy.optimize import linprog
from checks import R, require, rows, save, verify


def projections(samples, A, bounds, q):
    """Signed excess over each end of the projected interval. A in mOhm."""
    limits = (q @ A)[:, None] * bounds
    y = samples @ q
    return np.r_[y - limits.max(axis=1).sum(), limits.min(axis=1).sum() - y]


def normal(t):
    # t=b/(1+abs(b)), with vertical direction allowed at the two endpoints.
    return np.array([-t, 1.-abs(t)])


def at_ratio(samples, A, bounds, b):
    return max(0., projections(samples, A[:, 1:], bounds[1:], normal(b/(1+abs(b)))).max())


def free_ratio(samples, A, bounds):
    """Best common slope over the whole real projective line, soft amplitude free.

    Between consecutive changes of sign of q @ A, each constraint is affine in
    t. Minimize their upper envelope exactly on each interval with a two-variable LP.
    """
    Z, box = A[:, 1:], bounds[1:]
    knots = {-1., 0., 1.}
    for x, y in Z.T:
        if x != 0:
            knots.add(np.sign(x)*y/(abs(x)+abs(y)))
    points = sorted(knots)
    fits = []
    for left, right in zip(points, points[1:]):
        p = projections(samples, Z, box, normal(left))
        r = projections(samples, Z, box, normal(right))
        result = linprog([0., 1.], A_ub=np.c_[r-p, -np.ones(len(p))], b_ub=-p,
                         bounds=[(0., 1.), (0., None)], method="highs")
        require(result.success, "minimax LP")
        t = left + (right-left)*result.x[0]
        actual = max(0., projections(samples, Z, box, normal(t)).max())
        np.testing.assert_allclose(actual, result.fun, atol=2e-7, rtol=1e-8)
        fits.append((actual, t))
    return min(fits)


def fixed_floor(samples, A, box):
    """Exact per-phase L-infinity distance to the 2-D zonotope A @ box.

    The facets of its Minkowski sum with a square have normals perpendicular
    to one column of A or to an axis. Normalization uses the dual L1 norm.
    """
    axes = np.vstack([np.eye(2), A.T])
    axes = axes[np.any(axes != 0, axis=1)]
    normals = axes[:, ::-1] * [-1., 1.]
    normals /= np.abs(normals).sum(axis=1, keepdims=True)
    values = [projections(samples, A, box, q).reshape(2, -1) for q in normals]
    return np.maximum(0., np.vstack(values).max(axis=0))


def harmonics(z, peaks, n):
    def design(t):
        theta = 2*np.pi*t
        return np.c_[np.sin(theta), np.cos(theta), np.sin(2*theta), np.cos(2*theta)]
    target = design(np.arange(n)/n)
    curves = []
    for start, stop in zip(peaks, peaks[1:]):
        i = np.arange(start, stop)
        t = (i-start)/len(i)
        X = np.c_[np.ones(len(i)), t-.5, 1.-2*(i % 2), design(t)]
        coeff = np.linalg.lstsq(X, z[:, i].T * 1000., rcond=None)[0]
        curves.append((target @ coeff[3:]).T)
    return np.array(curves)


def windows():
    verify("H1", "H3", "H6")
    sys.path.insert(0, str(R / "H6"))
    import sources as src
    f = src.first
    require(f.SAMPLES == 256 and f.FS == 1000, "time scale")
    operators = src.operators()
    saved = {x["key"]: x for x in rows(R/"H1/limits.csv")
             if x["branch"]=="H6" and "_04_deep_" in x["key"]}
    require(len(saved)==4, "reference")
    for subject, record, ann, z, ecg, _ in f.records():
        if int(record.split("-")[-1]) != 4:
            continue
        series, sets = operators[subject][:2]
        row = sets["inhale", 4096][src.tr.CASES[f.MAP[4]]]
        A = 1000.*src.matrix(row)[:2]
        box = src.bounds(row["rho_ohm_m"], src.SCALES["uniform"])
        clean = f.ecg_filter(ecg, f.FS)[1]
        marks = f.suppress_close_candidates(f.qrs_candidates(clean, f.FS), clean)
        for j, (kind, a, b) in enumerate(ann["switching_windows_s"], 1):
            if kind != "both" or j not in (1, 3):
                continue
            lo, hi = 1000*a, 1000*b
            key = f"SCORPION_20261022_{series}_04_deep_{lo}_{hi}"
            ref = saved[key]
            peaks = marks[(marks >= lo) & (marks < hi)]
            segment = z[:, lo:hi]
            cycles = {"H6": f.cycles(f.filtered(segment), peaks, lo)}
            for low in (.5, .7, 1.):
                sos = signal.butter(4, [low, 12.], btype="bandpass", fs=f.FS, output="sos")
                sig = signal.sosfiltfilt(sos, segment, axis=1, padlen=min(5000, hi-lo-1))
                alt = f.cycles(1000.*sig, peaks, lo)
                if low == .7:
                    np.testing.assert_allclose(alt, cycles["H6"], atol=1e-9, rtol=0.)
                else:
                    cycles[f"BP{low:g}"] = alt
            cycles["harmonic12"] = harmonics(z, peaks, f.SAMPLES)
            for method, v in cycles.items():
                require(len(v)==int(ref["n_beats"]), "beats")
                contrasts = (v-v[:, :, :1]).transpose(0, 2, 1)
                if method=="H6":
                    mean = contrasts.mean(axis=0)
                    np.testing.assert_allclose(fixed_floor(mean, A, box)[64],
                                               float(ref["floor_mean_mohm"]), atol=1e-6)
                    quarter = fixed_floor(contrasts[:, 64], A, box)
                    require((quarter < 1e-7).sum()==int(ref["exact"]), "exact beats")
                yield series, f"{a}-{b}", A, box, method, contrasts


def summarize(series, label, A, box, method, limits, kind, v, n):
    b = A[1, 0]/A[0, 0]
    floor = fixed_floor(v, A, box)
    nominal = at_ratio(v, A, box, b)
    opt, t = free_ratio(v, A, box)
    require(opt <= nominal+1e-6 and nominal <= max(floor)+1e-6, "nested models")
    return dict(series=series, window_s=label, method=method, limits=limits, sample=kind,
                n_beats=n, n_points=len(v), original_b=b, fixed_floor_max_mohm=max(floor),
                points_over5=int(sum(floor>5)), relaxed_original_b_mohm=nominal,
                free_b_floor_mohm=opt, one_minimizing_t=t,
                one_minimizing_b=t/(1-abs(t)) if abs(t)<1.-1e-9 else "vertical")


def run(write):
    grouped, table = {}, []
    for series, label, A, box, method, c in windows():
        grouped.setdefault((series, method), []).append((label, A, box, c))
    require(len(grouped)==8, "coverage")
    for (series, method), records in sorted(grouped.items()):
        require(len(records)==2, "two intervals")
        _, A, box, _ = records[0]
        for _, J, bounds, _ in records:
            np.testing.assert_array_equal(A, J)
            np.testing.assert_array_equal(box, bounds)
        boxes = {"H6": box}
        boxes.update({f"sym{n}": np.tile([-n/100., n/100.], (4,1)) for n in (1, 2, 5)})
        for tag, allowed in boxes.items():
            for subset in ([records[0]], [records[1]], records):
                label = "both" if len(subset)==2 else subset[0][0]
                blocks = [r[3] for r in subset]
                means = [v.mean(axis=0) for v in blocks]
                size = sum(map(len, blocks))
                options = [("mean", np.vstack(means), size),
                           ("quarter", np.vstack([v[64] for v in means]), size)]
                if tag=="H6":
                    options.append(("all_cycles", np.vstack(blocks).reshape(-1, 2), size))
                    if all(len(v)>2 for v in blocks):
                        options.append(("trim", np.vstack([v[1:-1].mean(0) for v in blocks]),
                                        size-2*len(blocks)))
                for kind, v, n in options:
                    table.append(summarize(series, label, A, allowed, method, tag, kind, v, n))
    save("cycle.csv", table, write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
