"""Generate observations without chamber labels. Operators use anchor fields only."""

from inputs import np, WORK, RUN, PAIRS, RHO, limits, check, rows, write, paths, js
from scipy.io import loadmat

SHAPES = ("native", "sphere", "ellipsoid")
LABELS = ("V_ml", "x_mm", "y_mm", "z_mm", "lnH", "lnS", "lnL", "lnF")
LEADS = {"T": [0], "B": [1], "TB": [0, 1]}


def response(key):
    d = loadmat(WORK / ("out_" + key + ".mat"), simplify_cells=True)
    t, j = d["T"], d["J"]
    qc = d["qc"]
    assert qc["system_relative_residual"] < 1e-7 and qc["reciprocity_ohm"] < 1e-7
    z = t[[1, 3], [0, 2]]
    assert min(z) > 0
    return z, 1000 * j[[1, 3], [0, 2]], qc


def generate(extra):
    audit = loadmat(WORK / "audit.mat", simplify_cells=True)
    base = js(paths()["forward"])
    (ref,) = [
        r
        for r in base["answers"]
        if r["case_id"] == "L140_TT2x2" and r["rule"] == 4096 and r["state"] == "inhale"
    ]
    for k, j in (("T", "transfer_matrix_ohm"), ("J", "jacobian_logrho")):
        np.testing.assert_allclose(audit[k], ref[j], atol=1e-7, rtol=0)
    fields = {}
    stats = []
    matrices = []
    contrasts = {}
    diagnostic = []
    stages = ["primary"] + (["check", "variation", "second"] if extra else [])
    for stage in stages:
        for key in (WORK / (stage + ".txt")).read_text().splitlines():
            z, j, qc = response(key)
            rho = loadmat(WORK / (key + ".mat"), variable_names=["rho"])["rho"].ravel()
            status, edges = check(rho)
            stats.append(
                dict(
                    stage=stage,
                    case=key,
                    status=status,
                    limits="+".join(edges),
                    residual=qc["system_relative_residual"],
                    reciprocity_ohm=qc["reciprocity_ohm"],
                )
            )
            if key.endswith("native") or key in SHAPES:
                assert j.shape == (2, 12)
                for scale, cols in [("main", [4, 6, 7, 8]), ("half", [5, 9, 10, 11])]:
                    A = j[:, cols + [2, 0, 1, 3]]
                    for lead, level, row in zip("TB", z, A):
                        matrices.append(
                            dict(
                                case=key,
                                step=scale,
                                lead=lead,
                                Z_ohm=level,
                                **dict(zip(LABELS, row)),
                            )
                        )
                    fields[(key if scale == "main" else "half" + key)] = A
    modes = [""] + (["mix", "pulse", "lung", "border", "coarse", "rr2"] if extra else [])
    for mode in modes:
        for i in PAIRS if not mode else [9, 10]:
            keys = [mode + ("native" if k == 0 else f"ph{k}") for k in (i, i + 1)]
            if mode == "rr2" and i == 9:
                keys[0] = "rr2native"
            y = 1000 * (response(keys[1])[0] - response(keys[0])[0])
            contrasts[mode, i] = y
    if extra:
        v = next(
            r for r in rows(RUN / "steps.csv") if r["job"] == "native" and r["dimension"] == "V"
        )
        for idx, key, step in [(0, "v", float(v["denominator"])), (1, "x", 4), (4, "h", 0.002)]:
            direct = 1000 * (response(key + "p")[0] - response(key + "m")[0]) / step
            for k, lead in enumerate("TB"):
                derivative = fields["native"][k, idx]
                diagnostic.append(
                    dict(
                        coordinate=LABELS[idx],
                        lead=lead,
                        step=step / 2,
                        direct=direct[k],
                        adjoint=derivative,
                        difference=derivative - direct[k],
                        half=fields["halfnative"][k, idx],
                        same_sign=int(derivative * direct[k] > 0),
                    )
                )
        write(RUN / "finite_difference.csv", diagnostic)
    write(RUN / "field_checks.csv", stats)
    write(RUN / "sensitivity.csv", matrices)
    return fields, contrasts


def design(fields, model, law="fixed", motion=3.0, pulse=0.001, limit=60.0):
    rho = RHO.copy()
    if model == "lungnative":
        rho[1] = 12.0
    if model == "bordernative":
        rho[3] = limits.anchor[3]
    A = fields[model].copy()
    assert law in ("fixed", "independent", "mix")
    if law == "mix":
        assert model in SHAPES and rho[3] == RHO[3]
        # d ln rho / dV at the only anchor, constant myocardial compartment.
        h0 = anchor_volume()
        A[:, 0] -= A[:, 4] * rho[3] * (1 / 1.35 - 1 / limits.anchor[3]) / (2 * h0)
    rad = np.array(
        [limit, motion, motion, motion, 0.001 if law == "independent" else 0, pulse, pulse, pulse]
    )
    b = np.column_stack([-rad, rad])
    order = [3, 0, 1, 4]
    ranges = np.asarray(limits.bounds())[order]
    ranges[2, 0] = limits.anchor[1]
    d = np.log(ranges / rho[order, None])
    b[4:, 0] = np.maximum(b[4:, 0], d[:, 0])
    b[4:, 1] = np.minimum(b[4:, 1], d[:, 1])
    for edge in [0, 1]:
        trial = rho.copy()
        trial[order] *= np.exp(b[4:, edge])
        check(trial)
    return A, b


from functools import lru_cache


@lru_cache(maxsize=1)
def anchor_volume():
    import nibabel as nib

    img = nib.load(paths()["H0"])
    return abs(np.linalg.det(img.affine[:3, :3])) * np.count_nonzero(img.dataobj) / 1000
