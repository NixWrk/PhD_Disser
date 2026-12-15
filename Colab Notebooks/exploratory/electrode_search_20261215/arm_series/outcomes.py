"""Numerical acceptance and signed paired comparisons for future results. No solver."""
from arm_data import FIXED, MATERIALS, MODES, near, np, require, series
from design import compare, contrasts, matched_pairs, leads
from recipes import densities, fold, historical


def response(task, reply, version, level, integration):
    """Check one task with two scenarios. Caller checks the signed input file hash.

    The return value is per physical channel. Series I validation uses J folded
    into nine columns. Distal bone and fat keep their individual columns here.
    """
    require(not task["hold"] and task["shape"] in FIXED and task["material"] in MATERIALS,
            "excluded geometry")
    require(level in (0, 1, 2) and integration in ("inherit", "fresh"), "mesh policy")
    require((reply["id"], reply["version"], reply["level"], reply["integration"])
            == (task["id"], version, level, integration), "wrong physical input")
    require(set(reply["modes"]) == set(MODES), "missing paired mode")
    require(not (task["subject"] == "U1" and "T3" in task["leads"]), "CT cut")
    base = task["shape"] == "reference" and task["material"] == "soft"
    n = len(task["leads"])
    result = {}
    for mode in MODES:
        row = reply["modes"][mode]
        near(row["rho"], densities(mode), "changed rho", 1e-12)
        j = np.asarray(row["J"], dtype=float)
        jf = fold(j)
        if task["material"] not in ("core", "both"):
            near(j[:, 9], np.zeros(n), "unassigned bone")
        if task["material"] in ("soft", "core"):
            near(j[:, 10], np.zeros(n), "unassigned fat")
        # Previous paired controls at L1/2 do not define series II meshes.
        control = (base and mode == "base" and level == 0 and
                   task["leads"] in (["A", "T3"], ["A", "T4"]))
        q = dict(task, level=level, mode=mode, control=control)
        series.validate(q, dict(row, J=jf, rho=row["rho"][:9]),
                        series.frozen_controls() if control else {})
        z = np.asarray(row["T"], dtype=float)[1::2, ::2].diagonal()
        if (task["leads"] == ["A"] and mode == "base" and level == 0
                and task["shape"] == "reference" and task["material"] in ("soft", "mixed10")):
            old, = [v for v in historical() if v["subject"] == task["subject"]]
            target = old["base_ohm" if base else "mix_all_ohm"]
            require(np.isclose(z[0], target, rtol=1e-8, atol=1e-8), "A replay")
        result[mode] = (z, j)
    z, j = result["base"]
    return dict(Z_ohm=z, J_ohm=j, heart_step_mohm=1000 * (result["heart_down"][0] - z))


def paired(base, planned, replies, version, level=0, integration="fresh"):
    """Never pool participants, leads, levels or variants. Propagate missing controls."""
    group = [t for t in planned if t["base"] == base and not t["hold"]]
    require(len(group) == len(FIXED) * len(MATERIALS), "excluded or incomplete contact set")
    ok, failures = {}, {}
    for task in group:
        label = task["shape"] + "_" + task["material"]
        require(task["subject"] == group[0]["subject"] and task["leads"] == group[0]["leads"]
                and task["id"] == base + "_" + label and task["id"] not in ok
                and task["id"] not in failures, "mixed physical sets")
        k = task["id"]
        if not set(task["after"]) <= ok.keys():
            failures[k] = "blocked"
        elif k not in replies:
            failures[k] = "missing"
        else:
            try:
                ok[k] = response(task, replies[k], version, level, integration)
            except (ValueError, AssertionError, KeyError, TypeError, IndexError, OverflowError) as err:
                failures[k] = "rejected:" + type(err).__name__ + ":" + str(err)
    values = {}
    for spec in contrasts():
        values[spec["name"]] = {
            field: compare({k[len(base) + 1:]: r[field] for k, r in ok.items()}, spec)
            for field in ("Z_ohm", "J_ohm", "heart_step_mohm")
        }
    return values, failures


def compare_sets(match, planned, replies, version, level, integration):
    """Common channel first, substituted channel second. No experimental trials."""
    require(match in list(matched_pairs(leads())), "unmatched physical pairs")
    grids, rejected = [], {}
    for field, role in (("minus", "old"), ("plus", "new")):
        base = match[field]
        grid, errors = paired(base, planned, replies, version, level, integration)
        rejected.update(errors)
        channels = next(t["leads"] for t in planned if t["base"] == base)
        order = [channels.index(match["common"]), channels.index(match[role])]
        grids.append((grid, order))
    (left, i), (right, j) = grids
    result = {}
    for label, metrics in left.items():
        result[label] = {}
        for name, old in metrics.items():
            new = right[label][name]
            result[label][name] = None if old is None or new is None else {
                k: new[k][j] - old[k][i] for k in old}
    return result, rejected


def mesh_check(z1, z2, effect1, effect2):
    """Technical screens, elementwise. None of these establishes accuracy."""
    x, y, a, b = [np.asarray(k, dtype=float) for k in (z1, z2, effect1, effect2)]
    require(x.shape == y.shape and a.shape == b.shape and
            all(np.isfinite(k).all() for k in (x, y, a, b)), "mesh samples")
    gap = abs(y - x)
    drift = abs(b - a)
    return dict(base_limit=gap <= .02 + .005 * abs(y),
                one_percent=(abs(y) > 0) & (gap <= .01 * abs(y)),
                effect_drift=drift, sign_change=np.sign(a) != np.sign(b),
                unresolved=(np.sign(a) != np.sign(b)) | (drift >= abs(b)))
