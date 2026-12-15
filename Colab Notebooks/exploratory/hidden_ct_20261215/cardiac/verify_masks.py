"""Independent center-sampled overlap on selected real pairs using series 21."""
from itertools import product

from motion import FORMS, load_cycle
import numpy as np

from phases import HERE, STATUS, read, require, sources, write
from heart_reduced_geometry import fit_reduced_models, individual_isotropic_candidate, sampled_dice


def local(z, linear, pivot, lo):
    affine = np.eye(4)
    affine[:3,:3] = linear
    affine[:3,3] = pivot + linear @ (z["origin"] - lo)
    return z["mask"], affine


def main():
    files = sources()
    comparison = read(HERE / "shape.csv")
    checks = []
    for rr in (1, 2):
        items, linear, pivot, lo = load_cycle(files, rr)
        ref, target = items[:2]
        mask, a = local(ref, linear, pivot, lo)
        observed, b = local(target, linear, pivot, lo)
        fit = fit_reduced_models(mask, a)
        actual = fit_reduced_models(observed, b)["moments"]
        scale = np.cbrt(actual["volume_ml"]/fit["moments"]["volume_ml"])
        for form, mode in product(FORMS, ("fixed", "xyz")):
            center = actual["centroid_mm"] if mode == "xyz" else fit["moments"]["centroid_mm"]
            if form == "native":
                model = individual_isotropic_candidate(mask, a, observed, b,
                    reference_moments=fit["moments"],
                    target_moments=dict(volume_mm3=actual["volume_mm3"], centroid_mm=center))
            else:
                model = fit["sphere" if form == "sphere" else "ellipsoid_volume_scaled"].copy()
                model.update(center_mm=center, semi_axes_mm=model["semi_axes_mm"]*scale,
                             volume_ml=actual["volume_ml"])
            result = sampled_dice(observed, b, model, target_moments=actual)
            (row,) = [t for t in comparison if int(t["rr"]) == rr and int(t["pct"]) == target["pct"]
                      and t["form"] == form and t["mode"] == mode and t["orientation"] != "target"]
            d = result["dice_voxel_center_approx"]-float(row["native_grid_dice"])
            dv = result["candidate_sampled_volume_ml"]-float(row["native_grid_ml"])
            require(abs(d) < 1e-10 and abs(dv) < 1e-8, "Center-sampled overlap")
            checks.append(dict(rr=rr, anchor=ref["pct"], pct=target["pct"], form=form,
                               mode=mode, dice_difference=d, volume_difference_ml=dv, status=STATUS))
    write("verification.csv", checks)


if __name__ == "__main__":
    main()
