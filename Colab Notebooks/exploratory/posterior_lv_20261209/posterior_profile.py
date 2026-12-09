"""Reproduce the 100 kHz separate-fat U1 candidates from archived full CEM solves.

The only selection inputs are posterior impedances and the previously fitted
parameters. Read the 100 mm held-out result only after defining the sets. Use
rear_driver for missing 60 mm fields at the two optima and at lung rho = 12.
Run with python -B posterior_profile.py [--check]. No solver or CT phase input.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARRAYS = HERE.parent / "back_measurement_20261123/inspiration_rho/model_families/array_pairs"
PRIVATE = ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/model_families/array_pairs"
TISSUES = ("soft", "lung", "bone", "heart", "fat")
SIZES = (60, 100, 140, 200)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_or_check(name, rows, check):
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
        with path.open("w", newline="", encoding="utf-8") as file:
            file.write(content)


def load_field_index():
    fields = {}
    for family in ("fem_pairs", "fem_pair_limits"):
        cache = json.loads((PRIVATE / family / "U1/cache.local.json").read_text(encoding="utf-8-sig"))
        for row in cache["rows"]:
            key = row["size_mm"], tuple(row["rho_ohm_m"])
            if key in fields:
                previous = fields[key]
                if max(abs(x-y) for x, y in zip([row["Z_ohm"], *row["J_logrho_ohm"]],
                                                 [previous["Z_ohm"], *previous["J_logrho_ohm"]])) > 1e-8:
                    raise ValueError(f"Different fields at the same parameters: {key}")
            else:
                fields[key] = row
    return fields


def checked_field(row):
    path = Path(row["source"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["source_sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    source = json.loads(data)
    if any(source[k] != row[k] for k in ("Z_ohm", "J_logrho_ohm", "rho_ohm_m", "size_mm")):
        raise ValueError("Cache and original full CEM solve differ")
    if (source["qc"]["system_relative_residual"] >= 1e-7
            or abs(source["qc"]["reciprocity_ohm"]) >= 1e-7
            or not all(math.isfinite(x) for x in [source["Z_ohm"], *source["J_logrho_ohm"]])):
        raise ValueError("Failed saved solve QC")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    fits = read_csv(ARRAYS / "fem_pairs.csv")
    index = load_field_index()
    states, fields = [], []
    for posture in ("seated", "lying"):
        rows = [r for r in fits if (r["model"], r["participant"], r["posture"]) ==
                ("pure_fem_separate_q", "U1", posture)]
        ref, = (r for r in rows if r["heldout_mm"] == "100")
        # R0 is the archived starting level. The alternative 12 ohm m was
        # specified in the earlier protocol. Neither is a 100/140 or 100/200 fit.
        rho_ref = tuple(float(ref[f"rho_{t}_ohm_m"]) for t in TISSUES)
        lung_r0 = float(ref["stage1_lung_reference_ohm_m"])
        for role, lung in (("ref", rho_ref[1]), ("r0", lung_r0), ("alt", 12.0)):
            rho = (rho_ref[0], lung, *rho_ref[2:])
            state = dict(set_id=f"{posture}_{role}", posture=posture, role=role,
                         **{f"rho_{t}_ohm_m": x for t, x in zip(TISSUES, rho)})
            by_size = {}
            for size in SIZES:
                key = size, rho
                if key not in index and size == 60 and role in ("ref", "alt"):
                    continue
                row = index[key]
                expected_family = "extended" if size == 200 else "small"
                if row["family"] != expected_family or row["id"] != f"right_L{size}":
                    raise ValueError("Wrong posterior geometry")
                source = checked_field(row)
                z = source["Z_ohm"]
                obs = float(ref["observed60_ohm"] if size == 60 else ref[f"observed_{size}_ohm"])
                j = source["J_logrho_ohm"]
                fields.append(dict(set_id=state["set_id"], posture=posture, size_mm=size, measured_ohm=obs,
                                   predicted_ohm=z, error_ohm=z-obs, **{f"j_{t}_ohm": v for t,v in zip(TISSUES,j)},
                                   z_minus_sum_j_ohm=z-math.fsum(j), mesh_family=expected_family,
                                   source_sha256=row["source_sha256"],
                                   source_json=Path(row["source"]).relative_to(ROOT).as_posix()))
                by_size[size] = z-obs
            pair_rmse = math.sqrt((by_size[140]**2+by_size[200]**2)/2)
            state.update(rmse_140_200_ohm=pair_rmse,
                         excess_over_pair_optimum_ohm=pair_rmse-float(ref["train_rmse_ohm"]),
                         heldout_error_100_ohm=by_size[100],
                         error_60_ohm=by_size.get(60), observation_basis="archived_original8_DC")
            states.append(state)
            if role == "ref" and abs(state["excess_over_pair_optimum_ohm"]) > 1e-9:
                raise ValueError("Baseline optimum failed to reproduce")
    save_or_check("profile_sets.csv", states, args.check)
    save_or_check("profile_fields.csv", fields, args.check)
    print(f"{len(states)} parameter sets, {len(fields)} verified posterior fields")


if __name__ == "__main__":
    main()
