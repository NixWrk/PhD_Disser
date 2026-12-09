"""Reproduce the two within-beat directions and decompose the LV volume error.

Run here with python -B phase_direction.py [--check]. Impedance is transferred
as exported. The CT oracle enters the error audit only, never the prediction.
"""
import argparse
import csv
import io
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
import phase_transfer as phase


def write_table(name, rows, check=False):
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        content = stream.getvalue()
    path = HERE / name
    if check:
        if path.read_text(encoding="utf-8-sig") != content:
            raise ValueError(f"{name} differs from its inputs")
    else:
        path.write_text(content, encoding="utf-8", newline="")


def reference(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def ct_shape(training, heldout, chamber):
    rows = []
    center0 = np.asarray(training[0]["whole_heart_centroid_mm"])
    axes0 = np.sort(training[0]["whole_heart_moment_semi_axes_mm"])[::-1]
    for r in [*training, *heldout]:
        h, lv = r["whole_heart_volume_mL"], r["LV_volume_mL"]
        displacement = np.asarray(r["whole_heart_centroid_mm"]) - center0
        axes = np.sort(r["whole_heart_moment_semi_axes_mm"])[::-1]
        reference_axes = axes0 * (h / chamber.whole0) ** (1 / 3)
        size_error = axes - reference_axes
        rows.append(dict(cycle=r["cycle_index"], phase_pct=r["phase_percent"],
                         h_minus_anchor_ml=h-chamber.whole0, lv_minus_anchor_ml=lv-chamber.lv0,
                         map_minus_observed_lv_ml=chamber.slope*(h-chamber.whole0)-(lv-chamber.lv0),
                         centroid_displacement_mm=np.linalg.norm(displacement),
                         long_axis_residual_mm=size_error[0], middle_axis_residual_mm=size_error[1],
                         short_axis_residual_mm=size_error[2]))
    return rows


def slice_directions(heldout):
    """Compare segmented areas at fixed axial positions on the three CT frames."""
    slices = phase.table(HERE / "ct_slices.csv")
    results = []
    for region, volume_key in (("LV", "LV_volume_mL"), ("whole_heart", "whole_heart_volume_mL")):
        profiles = []
        for frame in heldout:
            rows = sorted((r for r in slices if r["region"] == region and r["phase_id"] == frame["phase_id"]),
                          key=lambda r: int(r["axial_slice_1based"]))
            if [int(r["axial_slice_1based"]) for r in rows] != list(range(1, 257)):
                raise ValueError(f"Incomplete axial profile for {region} in {frame['phase_id']}")
            profile = np.array([float(r["volume_ml"]) for r in rows])
            np.testing.assert_allclose(profile.sum(), frame[volume_key], rtol=0, atol=1e-8)
            profiles.append(profile)
        occupied = np.flatnonzero(np.max(profiles, axis=0) > 0)
        support = slice(occupied[0], occupied[-1]+1)
        for i, j in ((0, 1), (1, 2), (0, 2)):
            delta = (profiles[j] - profiles[i])[support]
            results.append(dict(region=region, from_pct=phase.TEST[i], to_pct=phase.TEST[j],
                                first_axial_slice_1based=occupied[0]+1, last_axial_slice_1based=occupied[-1]+1,
                                n_decreased=(delta < 0).sum(), n_increased=(delta > 0).sum(),
                                n_equal=(delta == 0).sum(), decrease_sum_ml=delta[delta < 0].sum(),
                                increase_sum_ml=delta[delta > 0].sum(), delta_volume_ml=delta.sum()))
    return results


def intervals(signals, heldout):
    bins = 2*np.array(phase.TEST)
    h, lv = (reference(heldout, k) for k in ("whole_heart_volume_mL","LV_volume_mL"))
    out = []
    for sig in signals:
        for i,j in ((0,1),(1,2),(0,2)):
            dz_arm = sig.arm[bins[j]] - sig.arm[bins[i]]
            dz_back = sig.rear[bins[j]] - sig.rear[bins[i]]
            out.append(dict(posture=sig.posture, rear_size_mm=sig.size, n_cycles=sig.n,
                            from_pct=phase.TEST[i], to_pct=phase.TEST[j],
                            delta_whole_ct_ml=h[j]-h[i], delta_lv_ct_ml=lv[j]-lv[i],
                            delta_arm_mohm=dz_arm, delta_back_mohm=dz_back,
                            arm_same_direction_as_lv=bool(dz_arm*(lv[j]-lv[i])>0),
                            wave_sha256=sig.sha))
    return out


def decompose(signals, heldout, chamber):
    curves = phase.table(BASE / "range10_frames.csv")
    kv = {r["set_id"]: float(r["kv_mohm_per_ml"]) for r in phase.table(BASE / "matched_sensitivity.csv")}
    h = np.r_[0., reference(heldout, "whole_heart_volume_mL")-chamber.whole0]
    lv = np.r_[0., reference(heldout, "LV_volume_mL")-chamber.lv0]
    out = []
    for sig in (s for s in signals if s.size == 100):
        wave_delta = sig.arm[phase.SAMPLE_BINS] - sig.arm[phase.SAMPLE_BINS[0]]
        for role in ("ref","h1p5"):
            name = f"{sig.posture}_{role}"
            source = sorted((r for r in curves if r["set_id"] == name), key=lambda r: float(r["phase_percent"]))
            if tuple(int(float(r["phase_percent"])) for r in source) != phase.TEST:
                raise ValueError("Incomplete held-out FEM table")
            linear = wave_delta / kv[name]
            np.testing.assert_allclose(chamber.slope*linear[1:]-lv[1:],
                                       [float(r["linear_error_ml"]) for r in source], atol=1e-8, rtol=0)
            direct = [0., *[float(r["delta_whole_roots_ml"]) if r["n_roots"]=="1" else None for r in source]]
            for method, estimate in (("linear",linear),("sampled_10pct",direct)):
                for i,j in ((0,1),(0,2),(0,3),(1,2),(2,3),(1,3)):
                    dh = h[j]-h[i]
                    dl = lv[j]-lv[i]
                    map_error = chamber.slope*dh-dl
                    available = estimate[i] is not None and estimate[j] is not None
                    electric_error = total = predicted = None
                    if available:
                        predicted = chamber.slope*(estimate[j]-estimate[i])
                        electric_error = chamber.slope*((estimate[j]-estimate[i])-dh)
                        total = predicted-dl
                        np.testing.assert_allclose(electric_error+map_error,total,atol=1e-10,rtol=0)
                    out.append(dict(set_id=name,method=method,from_cycle=int(i!=0),
                                    from_pct=phase.SAMPLE[i],to_cycle=1,to_pct=phase.SAMPLE[j],
                                    ct_whole_change_ml=dh,ct_lv_change_ml=dl,estimated_lv_change_ml=predicted,
                                    whole_to_lv_error_ml=map_error,
                                    voltage_to_whole_error_in_lv_ml=electric_error,total_error_ml=total,
                                    status="available" if available else "no_root_at_one_or_both_frames"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    train, test = phase.load_ct()
    chamber = phase.fit_map(train)
    signals = phase.november_signals()
    write_table("ct_shape_motion.csv",ct_shape(train,test,chamber),opts.check)
    write_table("ct_slice_directions.csv",slice_directions(test),opts.check)
    write_table("electrical_directions.csv",intervals(signals,test),opts.check)
    write_table("error_decomposition.csv",decompose(signals,test,chamber),opts.check)
    print("Verified 6 simultaneous lead pairs, 12 CT frames, and signed errors for four material sets.")


if __name__ == "__main__":
    main()
