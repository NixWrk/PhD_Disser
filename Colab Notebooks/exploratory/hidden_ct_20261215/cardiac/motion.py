"""СКТ2.2. Within each R–R one fixed reference, no one-CT inference."""
import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import sys
from itertools import product

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

from phases import (NB, HERE, ROI, STATUS, N, require, read, write, sources, timeline,
                    load_mask)
from agreement import box, edge
import occupancy as occ

sys.path.insert(0, str(NB / "cardiac_4d_segmentation"))
from heart_reduced_geometry import fit_reduced_models

MODES = ("fixed", "x", "y", "z", "xyz")
FORMS = ("native", "sphere", "ellipsoid")


def frame_rotation(ref, target):
    """Shortest proper rotation of unoriented principal axes in fixed size order."""
    choices = [target @ np.diag(signs) @ ref.T
               for signs in product((-1, 1), repeat=3) if np.prod(signs) == 1]
    result = max(choices, key=np.trace)
    np.testing.assert_allclose(result.T @ result, np.eye(3), atol=1e-10, rtol=0)
    require(np.linalg.det(result) > 0, "Reflection")
    return result


def center_shift(delta, mode):
    require(mode in MODES, "Translation")
    return delta * np.array([mode in (axis, "xyz") for axis in "xyz"])


def load_cycle(files, rr):
    """Construct a common extended lattice without cutting any model at the CT edge."""
    aff = np.diag([-1., -1., 1., 1.]) @ nib.load(files["H0"]).affine
    linear = aff[:3, :3]
    inverse = np.linalg.inv(linear)
    items = []
    for i, (stamp, phase, _) in enumerate(timeline(files)):
        if stamp["rr"] != rr:
            continue
        a = load_mask(files[f"H{i}"], np.diag([-1., -1., 1., 1.]) @ aff, phase)
        region = box(a)
        origin = np.array([r.start+s.start for r, s in zip(ROI, region)])
        local = aff.copy()
        local[:3, 3] += linear @ origin
        mask = a[region].copy()
        fit = fit_reduced_models(mask, local)
        e = fit["ellipsoid_volume_scaled"]
        require(not e["orientation_degenerate"], "Principal axes unresolved")
        vals = e["eigenvalues_mm2"]
        moments = fit["moments"]
        c = moments["centroid_mm"]
        items.append(dict(pct=stamp["pct"], t_ms=stamp["t_ms"], center=c,
            volume=moments["volume_ml"], axes=e["axes_matrix"], radii=e["semi_axes_mm"],
            radius=fit["sphere"]["radius_mm"], gap=(-np.diff(vals)/vals[:-1]).min(),
            origin=origin, mask=mask))
    anchor = items[0]
    # Conservative common bounds from all transformed corners of the reference box.
    corners = np.array(list(product(*[(-0.5, s-0.5) for s in anchor["mask"].shape])))
    corners = (corners + anchor["origin"]) @ linear.T + aff[:3, 3] - anchor["center"]
    bounds = []
    for z in items:
        z["shift"] = z["center"] - anchor["center"]
        z["scale"] = np.cbrt(z["volume"]/anchor["volume"])
        z["rotation"] = frame_rotation(anchor["axes"], z["axes"])
        z["angle"] = np.degrees(Rotation.from_matrix(z["rotation"]).magnitude())
        bounds.extend([z["origin"], z["origin"]+z["mask"].shape])
        for mode in MODES:
            c = anchor["center"] + center_shift(z["shift"], mode) - aff[:3, 3]
            for r in (np.eye(3), z["rotation"]):
                # All corners bound the transformed reference voxel union.
                hull = (z["scale"] * corners @ r.T + c) @ inverse.T
                bounds.extend([hull.min(0), hull.max(0)])
            extent = anchor["radii"].max()*z["scale"]*np.linalg.norm(inverse, axis=1)
            bounds.extend([inverse @ c - extent, inverse @ c + extent])
    lo = np.floor(np.min(bounds, axis=0)).astype(int) - 2
    hi = np.ceil(np.max(bounds, axis=0)).astype(int) + 3
    shape = tuple(hi-lo)
    pivot = aff[:3, 3] + linear @ lo
    for z in items:
        z["grid"] = np.zeros(shape, bool)
        start = z["origin"] - lo
        z["grid"][tuple(slice(j, j+n) for j,n in zip(start, z["mask"].shape))] = z["mask"]
        z["index"] = inverse @ (z["center"] - pivot)
    anchor["prepared"] = occ.prepare(anchor["mask"])
    anchor["local_index"] = anchor["index"] - (anchor["origin"] - lo)
    return items, linear, pivot, lo


def render(ref, target, linear, form, mode, orientation):
    scale = target["scale"]
    shift = center_shift(target["shift"], mode)
    rotation = target["rotation"] if orientation == "target" else np.eye(3)
    p = ref["index"] + np.linalg.solve(linear, shift)
    shape = target["grid"].shape
    if form == "native":
        matrix = np.linalg.solve(linear, rotation.T @ linear)/scale
        return occ.native(ref["prepared"], shape, matrix, ref["local_index"] - matrix @ p)
    if form == "sphere":
        q = linear.T @ linear/(scale * ref["radius"])**2
    elif form == "ellipsoid":
        local = (rotation @ ref["axes"]).T @ linear / (scale * ref["radii"][:, None])
        q = local.T @ local
    else:
        raise ValueError(form)
    return occ.ellipsoid(shape, q, p)


def settings():
    yield "static", "fixed", "fixed"
    for form in FORMS:
        for orientation in (("fixed", "target") if form != "sphere" else ("none",)):
            for mode in MODES:
                yield form, mode, orientation


def one_case(ref, target, linear, pivot, lo, form, mode, orientation):
    fixed = form == "static"
    a = target["grid"]
    voxel_ml = abs(np.linalg.det(linear))/1000
    desired_center = ref["center"] + center_shift(target["shift"], mode)
    desired_ml = ref["volume"] if fixed else target["volume"]
    if fixed or (form == "native" and ref is target):
        raw = ref["grid"]
        loc = tuple(np.array([], int) for _ in range(3))
        f2 = f4 = np.array([], np.float32)
    else:
        raw, loc, inside = render(ref, target, linear, form, mode, orientation)
        f2 = occ.integrate(loc, inside, 2)
        f4 = occ.integrate(loc, inside, 4)
    require(not edge(raw), "Clipped model")
    coarse = occ.score(a, raw, loc, raw[loc], voxel_ml)
    mid = occ.score(a, raw, loc, f2, voxel_ml)
    fine = occ.score(a, raw, loc, f4, voxel_ml)
    c = pivot + linear @ occ.centroid(raw, loc, f4)
    # Model extension beyond superior acquisition limit, counted in all metrics.
    outside = N(raw[..., 256-lo[2]:]) + (f4-raw[loc])[loc[2]+lo[2] >= 256].sum(dtype=float)
    return dict(target_ml=target["volume"], model_ml=desired_ml,
        continuous_minus_target_ml=desired_ml-target["volume"],
        continuous_center_error_mm=np.linalg.norm(desired_center-target["center"]),
        render_minus_model_ml=fine["render_ml"]-desired_ml,
        render_minus_model_center_mm=np.linalg.norm(c-desired_center),
        render_center_error_mm=np.linalg.norm(c-target["center"]),
        above_FOV_ml=outside*voxel_ml, **fine,
        native_grid_ml=coarse["render_ml"], native_grid_dice=coarse["dice"],
        n2_ml=mid["render_ml"], n2_dice=mid["dice"],
        n2_symmetric_diff_ml=mid["symmetric_diff_ml"]), (raw, loc, f2, f4)


def study(items, linear, pivot, lo, rr):
    anchor = items[0]
    voxel_ml = abs(np.linalg.det(linear))/1000
    states, steps, movement = [], [], []
    for j, z in enumerate(items):
        prev = items[max(j-1, 0)]
        step = z["center"] - prev["center"]
        rotation = frame_rotation(prev["axes"], z["axes"])
        movement.append(dict(rr=rr, anchor=anchor["pct"], pct=z["pct"], t_ms=z["t_ms"],
            H_ml=z["volume"], scale=z["scale"], dx_mm=z["shift"][0], dy_mm=z["shift"][1],
            dz_mm=z["shift"][2], norm_mm=np.linalg.norm(z["shift"]), angle_deg=z["angle"],
            a_mm=z["radii"][0], b_mm=z["radii"][1], c_mm=z["radii"][2],
            min_relative_eigengap=z["gap"], step_dx_mm=step[0], step_dy_mm=step[1],
            step_dz_mm=step[2], step_norm_mm=np.linalg.norm(step),
            step_angle_deg=np.degrees(Rotation.from_matrix(rotation).magnitude()), status=STATUS))
    bases = {}
    for form, mode, orientation in settings():
        key = dict(rr=rr, anchor=anchor["pct"], form=form, mode=mode, orientation=orientation)
        for j, z in enumerate(items):
            if j == 0 and form in bases:
                desc, current = bases[form]
            else:
                desc, current = one_case(anchor, z, linear, pivot, lo, form, mode, orientation)
                if j == 0:
                    bases[form] = (desc, current)
            states.append(dict(**key, pct=z["pct"], **desc, status=STATUS))
            if j:
                prev = items[j-1]
                true_change = N(z["grid"] ^ prev["grid"])*voxel_ml
                diff = {}
                for n, index in ((2, 2), (4, 3)):
                    left = previous[0], previous[1], previous[index]
                    right = current[0], current[1], current[index]
                    diff[n] = occ.contrast(left, right, prev["grid"], z["grid"], voxel_ml)
                model_change = desc["render_ml"] - last["render_ml"]
                delta = z["volume"] - prev["volume"]
                shift = z["center"] - prev["center"]
                steps.append(dict(**key, start=prev["pct"], stop=z["pct"],
                    dH_ml=delta, dmodel_ml=model_change, derror_ml=model_change-delta,
                    center_step_error_mm=np.linalg.norm(shift-center_shift(shift, mode)),
                    mask_change_ml=true_change, increment_error_ml=diff[4],
                    relative_error=diff[4]/true_change, n2_increment_error_ml=diff[2],
                    n4_minus_n2_ml=diff[4]-diff[2], status=STATUS))
            previous, last = current, desc
        print(rr, form, mode, orientation, len(steps), flush=True)
    return states, steps, movement


def main():
    files = sources()
    states, steps, movement = [], [], []
    for rr in (1, 2):
        s, t, u = study(*load_cycle(files, rr), rr)
        states.extend(s)
        steps.extend(t)
        movement.extend(u)
    for m, z in zip(movement, [x for x in read(HERE / "phases.csv") if x["version"] == "v2"],
                    strict=True):
        require((m["rr"], m["pct"]) == (int(z["rr"]), int(z["pct"])), "Phase order")
        np.testing.assert_allclose(m["H_ml"], float(z["H_ml"]), atol=1e-8, rtol=0)
    for r, t in zip([m for m in movement if m["pct"] != m["anchor"]],
                    read(HERE.parent/"run/transitions.csv"), strict=True):
        max_step = max(abs(r[f"step_d{k}_mm"]) for k in "xyz")
        np.testing.assert_allclose(max_step, float(t["max_abs_shift_mm"]), atol=1e-8, rtol=0)
    write("shape.csv", states)
    write("shape_changes.csv", steps)
    write("motion.csv", movement)


if __name__ == "__main__":
    main()
