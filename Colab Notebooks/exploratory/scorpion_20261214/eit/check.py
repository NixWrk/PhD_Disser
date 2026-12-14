"""Cross-check saved aggregate results. Default mode reads only, including summary.json."""
import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np

from belt import (HERE, RUN, LEVELS, audit, source, digest, require, section, seam,
                  ordered, legacy, arc_points)


def test_geometry():
    rows = audit()
    cfg, nodes, faces, _ = source()
    require([r["legacy_status"] for r in rows] == ["closed", "closed", "broken", "broken", "closed"],
            "Unexpected legacy behaviour")
    require(rows[2]["first_wrong_step"] == 570 and rows[2]["legacy_failure_step"] == 1834,
            "Failure at the third height was not reproduced")
    for dz, row in zip(LEVELS, rows):
        z = cfg["belt_height_m"] + dz / 1000 + 1e-5
        raw, seg = section(nodes, faces, z)
        xy = cfg["belt_origin_xy_m"]
        pts, pairs = seam(raw, seg, xy)
        ring = ordered(pts, pairs)
        # Negative control: an actual gap must be rejected, not silently closed.
        try:
            ordered(pts, pairs[:-1])
        except ValueError as exc:
            require("Open" in str(exc), "Wrong rejection reason")
        else:
            raise AssertionError("Open contour accepted")
        rev = ordered(*seam(raw, seg[::-1], xy))
        np.testing.assert_array_equal(rev, ring)
        status, _, wrong, old = legacy(pts, pairs, tol=1e-9)
        require(status == "closed" and not wrong, "Narrow-tolerance replay failed")
        np.testing.assert_array_equal(old, ring)
        lengths = np.linalg.norm(raw[seg[:, 0]] - raw[seg[:, 1]], axis=1)
        np.testing.assert_allclose(arc_points(ring)[1], lengths.sum(), rtol=0, atol=1e-12)
        for rot in range(-60, 61, 5):
            centres, _ = arc_points(ring, rot)
            require(len(np.unique(centres, axis=0)) == 16, "Non-unique centres")
            np.testing.assert_allclose(centres[:, 2], z, atol=1e-12, rtol=0)
        row.update(narrow_tol_same=True, reversed_order_same=True, actual_gap_rejected=True,
                   rotations_checked=25)
    return rows


def journal():
    text = (RUN / "progress.log").read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"BELT_ROTATION_DONE dz_mm=([+-]\d+) rotation_mm=([+-]\d+) residual_pct=([\d.]+)", text)
    require("Error using BeltLine>continuousLine" in text and "BELT_COMPLETE" not in text
            and not (RUN / "summary.local.json").exists(), "Run status changed")
    require([int(t[0]) for t in matches] == [0, -20], "Height order changed")
    return dict(candidates=len(re.findall(r"BELT_CANDIDATE n=", text)),
                one_step_initial_pct=float(re.search(r"BELT_BASELINE_LINEAR ([\d.]+)", text)[1]),
                rotations=[dict(dz_mm=int(a),shift_mm=int(b),residual_pct=float(c)) for a,b,c in matches],
                completed=False)


def evidence(root):
    hashes = {}
    def table(path, label=None):
        hashes[label or path.name] = digest(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    reports = root / "reports"
    base, = reports.glob("*-sep2026-photo-calibration")
    shell = base.with_name(base.name.removesuffix("-photo-calibration") + "-ribcage-shell")
    failed = table(base / "step5-plateaus.csv")
    require(len(failed) == 7 and len({t["rho_heart_step5"] for t in failed}) == 1, "Initial run changed")
    pulse = table(shell / "pulse-residual.csv")
    tissues = table(shell / "pulse-compartments.csv")
    variants = {}
    for model in ("base", "sternum", "sternum-lr", "shell-lr", "shellfree-lr"):
        folder = base if model == "base" else base.with_name(base.name + "-" + model)
        rows = table(folder / "step5-lvfix-plateaus.csv", model)
        require([int(t["step"]) for t in rows] == list(range(1,8))
                and [t["frame"] for t in rows] == [t["frame"] for t in failed]
                and rows[4]["frame"] == "854", "Different frame set")
        beats = [t for t in pulse if t["model"] == model and t["set"].startswith("rec08 step ")]
        require([t["set"] for t in beats] == [f"rec08 step {i}" for i in range(1,8)], "Missing pulse rows")
        # 'blood' is the historical label for the electrical heart region here.
        heart = [t for t in tissues if t["model"] == model and t["set"].startswith("rec08 step ")
                 and t["compartment"] == "blood"]
        require([t["set"] for t in heart] == [t["set"] for t in beats], "Pulse sets differ")
        np.testing.assert_allclose([float(t["rho"]) for t in heart],
                                   [float(t["rho_heart_step5_free"]) for t in rows], atol=1e-10, rtol=0)
        def limits(data, key):
            x = [float(t[key]) for t in data]
            require(np.isfinite(x).all(), "Nonfinite metric")
            return [round(min(x), 4), round(max(x), 4)]
        variants[model] = dict(
            converged_fixed=sum(int(t["conv_lvfix"]) for t in rows),
            converged_free=sum(int(t["conv_free"]) for t in rows),
            free_converged_steps=[int(t["step"]) for t in rows if t["conv_free"] == "1"],
            residual_free_pct=limits(rows, "res_step5_free_pct"),
            residual_frc_pct=limits(rows, "res_frc_pct"),
            weighted_pulse_residual_pct=limits(beats, "pulse_res_pct"),
            estimated_noise_pct=limits(beats, "noise_pct"),
            max_abs_fixed_free_pp=round(max(abs(float(t["res_step5_lvfix_pct"]) -
                                               float(t["res_step5_free_pct"])) for t in rows), 5))
        if model == "base":
            last = rows[-1]
            fixed, free = float(last["rho_lv_fixed_frc"]), float(last["rho_lv_step5_free"])
            variants[model].update(ventral_step7_fixed=round(fixed, 4), ventral_step7_free=round(free, 4),
                ventral_step7_change_pct=round(100*(free/fixed-1), 3),
                step7_residual_reduction_pp=round(float(last["res_step5_lvfix_pct"]) -
                                                  float(last["res_step5_free_pct"]), 5))
    require([v["converged_free"] for v in variants.values()] == [7,1,0,5,1], "Different convergence flags")
    for file in ("PrepareSTLModel/private/BeltLine.m", "PrepareSTLModel/pstl_belt_contour.m",
                 "examples/sep2026_photo_step5_lvfix.m", "examples/sep2026_pulse_compare.m"):
        hashes[Path(file).name] = digest(root / file)
    return dict(models=variants, pulse_heart_matches=35,
                pulse_inputs_without_gn_convergence=sum(7-v["converged_free"] for v in variants.values()),
                sources_sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--save", action="store_true", help="Create the aggregate JSON once in this folder")
    args = parser.parse_args()
    result = dict(geometry=test_geometry(), replay=journal(), external=evidence(args.pipeline))
    output = HERE / "summary.json"
    if args.save:
        with output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        require(json.loads(output.read_text(encoding="utf-8")) == result, "Stored summary differs")
    print("PASS: 5 cuts, 125 layouts, 5 rejected gaps, 35 plateau rows, 35 pulse rows")
