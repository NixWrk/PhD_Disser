"""Pool the held-out impedance errors for the three electrode-size pairs.

Run with the two local primary fit tables as positional arguments. Pass the
two optional bound-sensitivity tables with --limits. Each model keeps its
calibration at 60 mm. Only pooled errors and boundary counts are exported.
"""
import argparse
import csv
import math
from pathlib import Path

from aggregate import METHODS, TYPES, read_csv


HERE = Path(__file__).resolve().parent
PAIRS = ((100, 140, 200), (140, 200, 100), (100, 200, 140))
ONLY_PRIMARY = {"fat_soft_full_h", "soft_fat_gapdrop"}


def summarize(rows, cap):
    methods = {key: value for key, value in METHODS.items()
               if cap == 17 or key not in ONLY_PRIMARY}
    groups = {}
    observations = {}
    for row in rows:
        if float(row["lung_upper_ohm_m"]) != cap:
            continue
        model = row["model"]
        pair = tuple(int(row[k]) for k in ("train_a_mm", "train_b_mm", "heldout_mm"))
        condition = row["participant"], row["posture"]
        if pair not in PAIRS or row["family"] != methods[model][0]:
            raise ValueError(f"Inconsistent pair or family for {model}")
        group = groups.setdefault((model, pair), {})
        if condition in group:
            raise ValueError(f"Repeated condition in {model}, {pair}")
        group[condition] = row
        z = float(row["observed_heldout_ohm"])
        reference = observations.setdefault((condition, pair[2]), z)
        if not math.isfinite(z) or z <= 0 or abs(z - reference) > 1e-7:
            raise ValueError("Inconsistent held-out measurement")

    conditions = {condition for condition, size in observations}
    if (len(conditions) != 4 or len({c[0] for c in conditions}) != 2
            or len({c[1] for c in conditions}) != 2):
        raise ValueError("Expected two participants in both postures")

    summary = []
    for model, (family, title) in methods.items():
        for pair in PAIRS:
            group = groups[model, pair]
            if set(group) != conditions:
                raise ValueError(f"Incomplete set of four conditions for {model}, {pair}")
            errors, percentages, states = [], [], []
            for condition, r in group.items():
                measured = observations[condition, pair[2]]
                predicted = float(r["predicted_heldout_ohm"])
                error = predicted - measured
                percent = 100 * error / measured
                if (not math.isfinite(predicted) or predicted <= 0
                        or not math.isclose(error, float(r["error_heldout_ohm"]), rel_tol=0, abs_tol=1e-7)
                        or not math.isclose(percent, float(r["error_heldout_percent"]), rel_tol=0, abs_tol=1e-6)):
                    raise ValueError(f"Inconsistent held-out error for {model}, {pair}")
                lower = float(r["lung_lower_ohm_m"])
                rho = float(r["rho_lung_ohm_m"])
                state = r["lung_solution"]
                if not (0 < lower <= rho + 1e-6 and rho <= cap + 1e-6):
                    raise ValueError("Lung resistivity outside the search interval")
                if not ((state == "lower" and abs(rho - lower) < 1e-6)
                        or (state == "upper" and abs(rho - cap) < 1e-6)
                        or (state == "interior" and lower < rho < cap)):
                    raise ValueError("Lung resistivity and boundary flag differ")
                errors.append(error)
                percentages.append(percent)
                states.append(state)
            n = len(group)
            summary.append(dict(
                calculation_type=TYPES[family], method=title, lung_upper_ohm_m=cap, train_a_mm=pair[0],
                train_b_mm=pair[1], heldout_mm=pair[2], n_conditions=n,
                MAE_ohm=f"{math.fsum(map(abs, errors)) / n:.3f}",
                RMSE_ohm=f"{math.sqrt(math.fsum(x*x for x in errors) / n):.3f}",
                mean_abs_percent=f"{math.fsum(map(abs, percentages)) / n:.2f}",
                mean_signed_percent=f"{math.fsum(percentages) / n:.2f}",
                n_lower=states.count("lower"), n_interior=states.count("interior"),
                n_upper=states.count("upper")))
    return summary


def compare_walls(rows):
    models = ("pure_fem_common", "pure_fem_separate_q")
    output = []
    for a, b, held in PAIRS:
        # summarize() has verified uniqueness and identical measured Z for each condition.
        by_model = {model: {(r["participant"], r["posture"]): r for r in rows
                            if r["model"] == model and float(r["lung_upper_ohm_m"]) == 17
                            and (int(r["train_a_mm"]), int(r["train_b_mm"]), int(r["heldout_mm"])) == (a, b, held)}
                    for model in models}
        common, separate = (by_model[m] for m in models)
        if len(common) != 4 or common.keys() != separate.keys():
            raise ValueError("Missing paired conditions for the two wall models")
        sums = {"fit_rmse": 0, "heldout_abs_error": 0}
        for condition, r in separate.items():
            reference = common[condition]
            for name, field in (("fit_rmse", "train_rmse_ohm"), ("heldout_abs_error", "error_heldout_ohm")):
                sums[name] += abs(float(r[field])) < abs(float(reference[field]))
        output.append(dict(train_a_mm=a, train_b_mm=b, heldout_mm=held, n_conditions=len(common),
                           lower_fit_rmse_separate=sums["fit_rmse"],
                           lower_heldout_abs_error_separate=sums["heldout_abs_error"]))
    return output


def save_or_check(summary, name, check):
    path = HERE / name
    if check:
        expected = [{k: str(v) for k, v in row.items()} for row in summary]
        if read_csv(path) != expected:
            raise ValueError("Saved and recomputed pair summaries differ")
    else:
        with path.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=summary[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(summary)
    print(f"{name}: {len(summary)} pooled rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flat_table", type=Path)
    parser.add_argument("fem_table", type=Path)
    parser.add_argument("--limits", type=Path, nargs=2, metavar=("FLAT_CSV", "FEM_CSV"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = read_csv(args.flat_table) + read_csv(args.fem_table)
    save_or_check(summarize(rows, 17), "array_pairs.csv", args.check)
    save_or_check(compare_walls(rows), "wall_comparison.csv", args.check)
    if args.limits:
        limits = read_csv(args.limits[0]) + read_csv(args.limits[1])
        result = summarize(limits, 12) + summarize(limits, 30)
        save_or_check(result, "array_pair_limits.csv", args.check)


if __name__ == "__main__":
    main()
