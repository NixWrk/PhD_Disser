"""Fit a planar two-layer reference to measured inspiratory posterior baselines.

Training uses the right channel of three separate back/arm recordings per fit.
Test the unused size and contemporaneous channels from separate bilateral runs.
Each CT depth statistic specifies a geometry scenario, not an anatomical fit.
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
sys.path.insert(0, str(EXPERIMENT.parents[1] / "scorpion_v2"))
from lateral_pilot import DiskModel

SIZES = (60, 100, 140, 200)
SUBJECT = {"U1": "nik", "U2": "georg"}
DEPTHS = ("median_mm", "q1_mm", "q3_mm")
BOUNDS = (0.1, 100.0)  # numerical admissible interval in ohm metres


@lru_cache(maxsize=None)
def disk(size, depth, terms=256):
    return DiskModel([size], depth, diameter_mm=5, terms=terms)


def fit(models, measured):
    """Multistart least squares in measured ohms with analytic log-derivatives."""
    def predictions(logrho):
        parts = [model.evaluate(np.exp(logrho)) for model in models]
        return np.concatenate([z for z, _ in parts]), np.vstack([j for _, j in parts])

    def residual(logrho):
        return predictions(logrho)[0] - measured

    def jacobian(logrho):
        return predictions(logrho)[1]

    fits = [least_squares(residual, np.log(start), jac=jacobian, bounds=np.log(BOUNDS),
                          gtol=1e-11, ftol=1e-12, xtol=1e-12) for start in
            ((2, 8), (8, 2), (2, 60), (30, 1))]
    if not all(run.success for run in fits):
        raise RuntimeError("Two-layer calibration failed to converge")
    best = min(fits, key=lambda run: run.cost)
    if max(run.cost for run in fits) - best.cost > 1e-6 * (1 + best.cost):
        raise RuntimeError("Multistart solutions disagree")
    return np.exp(best.x), np.sqrt(np.mean(best.fun ** 2)), np.linalg.cond(best.jac)


def main():
    table = pd.read_csv(EXPERIMENT / "pulse_levels_20261119.csv")
    data = table.loc[table.window == "inspiration_candidate"].copy()
    depths = pd.read_csv(EXPERIMENT / "posterior_depth.csv").set_index(
        ["subject", "placement", "size_mm"])
    output = []
    for (participant, posture), batch in data.groupby(["participant", "posture"]):
        calibration = batch.loc[batch.pair == "back_arm"].set_index("size_mm")
        if set(calibration.index) != set(SIZES) or not calibration.index.is_unique:
            raise ValueError("All four mixed-lead baseline measurements are required")
        for depth_stat in DEPTHS:
            def h(side, size):
                return float(depths.loc[(SUBJECT[participant], "back_" + side, size), depth_stat])

            for held in SIZES:
                train = [size for size in SIZES if size != held]
                measured = calibration.loc[train, "ch1_median_Z_ohm"].to_numpy()
                models = [disk(size, h("right", size)) for size in train]
                rho, train_rmse, condition = fit(models, measured)
                tests = batch.loc[batch.size_mm == held]
                for test in tests.itertuples():
                    sides = ("right", "left") if test.pair == "bilateral" else ("right",)
                    for ch, side in enumerate(sides, 1):
                        measured_z = getattr(test, f"ch{ch}_median_Z_ohm")
                        height = h(side, held)
                        z, j = disk(held, height).evaluate(rho)
                        z2, _ = disk(held, height, terms=512).evaluate(rho)
                        if abs(z2[0] - z[0]) > 1e-4:
                            raise RuntimeError("Increase the number of image terms")
                        output.append(dict(
                            participant=participant, posture=posture, depth_stat=depth_stat,
                            held_size_mm=held, pair=test.pair, side=side,
                            training_sizes_mm="|".join(map(str, train)), depth_mm=height,
                            wall_rho_ohm_m=rho[0], deep_rho_ohm_m=rho[1],
                            at_bound=bool(np.any(np.isclose(rho, BOUNDS[0], rtol=1e-4))
                                          or np.any(np.isclose(rho, BOUNDS[1], rtol=1e-4))),
                            training_rmse_ohm=train_rmse, training_condition=condition,
                            measured_ohm=measured_z, predicted_ohm=z[0],
                            error_ohm=z[0] - measured_z, j_wall_ohm=j[0, 0], j_deep_ohm=j[0, 1]))
    pd.DataFrame(output).to_csv(HERE / "layer_holdouts.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
