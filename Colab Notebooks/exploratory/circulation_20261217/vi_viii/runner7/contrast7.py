"""СКТ3. Конечные разности на одном наборе площадок. Никакого подбора к записи."""
from itertools import product
import math

from size.protocol6 import check
from .adapter7 import AXES

GRID = tuple(product((0., -6., 6.), (0., -.25, .25, -.5, .5)))
CONTEXT = ("request_id", "batch_id", "set_id", "role", "anchor", "level",
           "group", "policy", "points", "block", "status")
SCALES = dict(x_mm=.5, y_mm=.5, rx_rad=.01, ry_rad=.01, rz_rad=.01, log_strain=.01)


def _index(rows, block, axes, grid):
    check(rows and rows[0]["block"] == block, "wrong_block")
    meta = {k: rows[0][k] for k in CONTEXT}
    values, states = {}, {}
    leads = tuple(dict.fromkeys(r["lead"] for r in rows))
    for r in rows:
        check(all(r[k] == v for k,v in meta.items()), "mixed_requests")
        point = tuple(r[k] for k in axes)
        pair = (r["lead"], point)
        check(pair not in values and math.isfinite(r["dz_mohm"]) and
              math.isfinite(r["actual_ml"]), "invalid_response")
        values[pair] = r["dz_mohm"]
        check(states.setdefault(point, (r["key"], r["actual_ml"])) ==
              (r["key"], r["actual_ml"]), "state_conflict")
    check(set(values) == set(product(leads, grid)), "incomplete_grid")
    zero = (0.,)*len(axes)
    check(all(values[lead, zero] == 0 for lead in leads), "zero_response")
    return meta, leads, states, values


def contrast7(rows, tolerance=1.):
    """Блок z6. Первая таблица по каналам. Вторая по наборам, включая границы 1 и 2 мОм."""
    check(math.isfinite(tolerance) and tolerance >= 0, "tolerance")
    meta, leads, states, y = _index(rows, "z6", ("dh_ml", "z_mm"), GRID)
    channels, gaps = [], []
    for h,z in GRID:
        key, actual = states[h,z]
        tag = dict(meta, key=key, dh_ml=h, z_mm=z, actual_ml=actual)
        part = []
        for lead in leads:
            sh = (y[lead, (6,0)]-y[lead, (-6,0)])/12
            sz = (y[lead, (0,.5)]-y[lead, (0,-.5)]) / 1.
            fh, fz = y[lead,(h,0)], y[lead,(0,z)]
            direct = y[lead,(h,z)]
            linear = sh*h + sz*z
            additive = fh+fz
            part.append(dict(tag, lead=lead, slope_mohm_ml=sh, slope_mohm_mm=sz,
                        direct_mohm=direct, linear_mohm=linear, additive_mohm=additive,
                        h_error_mohm=fh-sh*h, z_error_mohm=fz-sz*z,
                        interaction_mohm=direct-additive, error_mohm=direct-linear,
                        sign_flip=int(direct*linear < 0)))
        channels.extend(part)
        result = dict(tag, tolerance_mohm=tolerance)
        for k in ("direct", "linear", "additive"):
            gap = max(abs(r[k+"_mohm"]) for r in part)
            result[k+"_max_mohm"] = gap
            result[k+"_fits_exact"] = int(gap <= tolerance)
            result[k+"_overlap"] = int(gap <= 2*tolerance)
        result["changed_overlap"] = int(result["direct_overlap"] != result["linear_overlap"])
        result["changed_additive"] = int(result["direct_overlap"] != result["additive_overlap"])
        gaps.append(result)
    return channels, gaps


def curvature7(rows):
    """Отклонение от центрального наклона, отдельно по осям и размерам шага."""
    block = rows[0]["block"]
    axes = AXES[block]
    grid = [(0.,)*len(axes)]
    for j,axis in enumerate(axes):
        grid.extend(tuple(f*SCALES[axis] if i == j else 0 for i in range(len(axes)))
                    for f in (-1, 1, -2, 2))
    meta, leads, states, y = _index(rows, block, axes, grid)
    out = []
    for j,axis in enumerate(axes):
        for lead in leads:
            def at(x):
                return y[lead, tuple(x if i == j else 0 for i in range(len(axes)))]
            h = SCALES[axis]
            slope = (at(h)-at(-h))/(2*h)
            for x in (h, 2*h):
                lo, hi = at(-x), at(x)
                out.append(dict(meta, lead=lead, axis=axis, step=x, slope=(hi-lo)/(2*x),
                                even_mohm=(hi+lo)/2, minus_error_mohm=lo+x*slope,
                                plus_error_mohm=hi-x*slope))
    return out


def spread7(channels):
    """Четыре сочетания L1/L2 и Q1024/Q4096. Вход — поканальные строки contrast7."""
    check(channels, "empty")
    main = ("set_id", "anchor", "policy", "block", "status")
    ref = channels[0]
    by_state, ids = {}, {}
    for r in channels:
        check(all(r[k] == ref[k] for k in main) and
              r["role"] in ("main", "numerical_control"), "mixed_controls")
        point = (r["level"], r["points"])
        check(ids.setdefault(point, r["request_id"]) == r["request_id"], "duplicate_control")
        group = by_state.setdefault((r["lead"],r["dh_ml"],r["z_mm"]), {})
        check(point not in group, "duplicate_control")
        group[point] = r
    out = []
    leads = {k[0] for k in by_state}
    check(len(by_state) == len(GRID)*len(leads), "incomplete_controls")
    for (lead,h,z), group in by_state.items():
        check(set(group) == set(product((1,2), (1024,4096))) and (h,z) in GRID, "missing_control")
        best = group[2,4096]
        result = dict(lead=lead, dh_ml=h, z_mm=z, **{k: best[k] for k in main})
        for metric in ("direct", "interaction", "error"):
            vals = {g: r[metric+"_mohm"] for g,r in group.items()}
            value = vals[2,4096]
            result[metric+"_mohm"] = value
            result[metric+"_mesh_mohm"] = value - vals[1,4096]
            result[metric+"_quad_mohm"] = value - vals[2,1024]
            result[metric+"_range_mohm"] = max(vals.values())-min(vals.values())
        for name in ("error", "interaction"):
            result[name+"_above_spread"] = int(abs(result[name+"_mohm"]) >
                max(result["direct_range_mohm"], result[name+"_range_mohm"]))
        out.append(result)
    return out
