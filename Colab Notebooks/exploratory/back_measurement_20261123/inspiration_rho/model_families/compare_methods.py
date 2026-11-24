"""Compare conditional resistivity estimates using the same 16 measured DC values.

The calibration uses the 60-mm record. The lung fit uses 100 and 140 mm.
The 200-mm record is reserved for prediction. References to source tables
in the output retain the specific forward model and CT reduction used.
"""
import csv
from math import isclose, isfinite, sqrt
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SIZES = (60, 100, 140, 200)
CAPS = (12, 17, 30)
GROUPS = {(u, pos) for u in ("U1", "U2") for pos in ("seated", "lying")}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as infile:
        return list(csv.DictReader(infile))


def observations():
    data = {}
    for r in read_csv(ROOT.parents[1] / "pulse_levels_20261119.csv"):
        if r["pair"] != "back_arm" or r["window"] != "inspiration_candidate":
            continue
        key = (r["participant"], r["posture"], int(r["size_mm"]))
        if key in data:
            raise ValueError(f"Duplicate observation {key}")
        data[key] = float(r["ch1_median_Z_ohm"])
    if set(data) != {(u, pos, s) for (u, pos) in GROUPS for s in SIZES}:
        raise ValueError("Expected 16 right posterior records")
    return data


def compare(observed, *, family, model, geometry, participant, posture, upper, lower,
            lung, state, wall, soft, fat, predicted, recorded, z60_initial, source):
    """Common checks and errors for a single lung fit, with tissue ρ in Ω m."""
    if set(predicted) != set(SIZES) or set(recorded) != set(SIZES):
        raise ValueError(f"Incomplete four-size result in {source}")
    if any(not isfinite(v) or v <= 0 for v in (*predicted.values(), *recorded.values(), z60_initial)):
        raise ValueError(f"Missing or invalid baseline impedance in {source}")
    if any(v is not None and (not isfinite(v) or v <= 0) for v in (wall, soft, fat)):
        raise ValueError(f"Invalid first-stage material property in {source}")
    if upper not in CAPS or not (0 < lower <= lung + 1e-7 <= upper + 1e-6):
        raise ValueError(f"Invalid lung ρ or bounds: {source}, {model}, {participant}, {posture}")
    if state == "lower" and not isclose(lung, lower, abs_tol=1e-6):
        raise ValueError(f"Incorrect lower-bound flag: {source}")
    if state == "upper" and not isclose(lung, upper, abs_tol=1e-6):
        raise ValueError(f"Incorrect upper-bound flag: {source}")
    if state == "interior" and not lower < lung < upper:
        raise ValueError(f"Incorrect interior flag: {source}")
    if state not in ("lower", "upper", "interior"):
        raise ValueError(f"Unrecognised lung fit status {state}")
    residual = {}
    for size in SIZES:
        target = observed[participant, posture, size]
        if not isclose(recorded[size], target, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"{source} used a different Z at {size} mm")
        residual[size] = predicted[size] - target
    return dict(family=family, model=model, ct_geometry=geometry, participant=participant,
                posture=posture, lung_upper_ohm_m=upper, lung_lower_ohm_m=lower,
                rho_lung_ohm_m=lung, lung_solution=state, rho_equivalent_at60_ohm_m=wall,
                rho_soft_ohm_m=soft, rho_fat_ohm_m=fat,
                train_rmse_100_140_ohm=sqrt((residual[100]**2 + residual[140]**2) / 2),
                error60_at_initial_lung_ohm=z60_initial - recorded[60],
                error60_after_lung_fit_ohm=residual[60],
                error100_ohm=residual[100], error140_ohm=residual[140],
                observed200_ohm=recorded[200], predicted200_ohm=predicted[200],
                error200_ohm=residual[200], error200_percent=100*residual[200]/recorded[200],
                source_table=source)


def fem_variants(observed):
    path = ROOT / "fem/fem_fields.csv"
    data = read_csv(path)
    groups = {}
    for r in data:
        key = (r["model_family"], r["participant"], r["posture"], int(float(r["lung_upper_ohm_m"])))
        if any(r[k] != "False" for k in ("holdout200_used_for_selection", "backcheck60_used_for_selection")):
            raise ValueError("The checking sizes were used for fitting the lung")
        if r["field_is_exact_FEM"] != "True" or r["result_complete"] != "True":
            raise ValueError("The FEM result requires complete full forward solutions")
        group = groups.setdefault(key, {})
        size = int(r["size_mm"])
        if size in group:
            raise ValueError(f"Duplicate FEM field: {key}, {size}")
        group[size] = r
    for (variant, u, pos, cap), fields in groups.items():
        r = fields[60]
        mixed = variant == "mixed_flat60_fem"
        separate = variant == "pure_fem_separate_q"
        if not (separate or mixed or variant == "pure_fem_common"):
            raise ValueError(f"Unknown FEM method {variant}")
        w = None if separate else float(r["rho_common_ohm_m"])
        rho_soft, rho_fat = float(r["rho_soft_ohm_m"]), float(r["rho_fat_ohm_m"])
        if separate and not isclose(rho_fat / rho_soft, float(r["fat_to_soft_ratio"]), rel_tol=1e-9):
            raise ValueError("Inconsistent ratio between separately assigned fat and soft tissue")
        if not separate and (rho_fat != w or rho_soft != w):
            raise ValueError("The equivalent FEM scenario must assign one resistivity to both regions")
        if mixed:
            # Independent area-average of 1/distance on two physical 5-mm disks.
            if not isclose(w, observed[u, pos, 60] / 14.292999431588507, rel_tol=1e-9):
                raise ValueError("The mixed calculation changed the analytical 60-mm calibration")
        yield compare(
            observed, family="mixed" if mixed else "fem", model=variant, geometry="anatomical_ct", participant=u,
            posture=pos, upper=cap, lower=float(r["lung_lower_ohm_m"]), lung=float(r["rho_lung_ohm_m"]),
            state="interior" if r["boundary"] == "none" else r["boundary"], wall=w,
            soft=rho_soft if separate else None, fat=rho_fat if separate else None,
            predicted={s: float(v["predicted_Z_ohm"]) for s, v in fields.items()},
            recorded={s: float(v["measured_Z_ohm"]) for s, v in fields.items()},
            z60_initial=float(r["baseline_Z_ohm"]), source="fem/fem_fields.csv")



def flat_variants(observed):
    base = ROOT / "flat"
    fit_rows = read_csv(base / "flat_fits.csv")
    field_rows = read_csv(base / "flat_fields.csv")
    fields = {}
    for r in field_rows:
        if r["geometry_variant"] != "ap_w10_volume" or r["family"] == "diagnostic_three_layer_free":
            continue
        key = (r["family"], r["participant"], r["posture"], int(float(r["lung_upper_ohm_m"])))
        size = int(r["size_mm"])
        group = fields.setdefault(key, {})
        if size in group or r["numerical_resolution_check_passed"] != "True":
            raise ValueError(f"Duplicate or unresolved analytic calculation {key}, {size}")
        group[size] = r
    for r in fit_rows:
        if r["geometry_variant"] != "ap_w10_volume" or r["family"] == "diagnostic_three_layer_free":
            continue
        model, u, pos, cap = key = (r["family"], r["participant"], r["posture"], int(float(r["lung_upper_ohm_m"])))
        if r["size200_used_for_parameter_or_geometry_selection"] != "False" or r["geometry_selected_from_Z"] != "False":
            raise ValueError("The analytic comparison requires independent CT geometry and 200-mm prediction")
        group = fields.pop(key)
        cal = group[60]
        if r["lung_at_lower_bound"] == "True":
            state = "lower"
        elif r["lung_at_upper_bound"] == "True":
            state = "upper"
        else:
            state = "interior"
        result = compare(
            observed, family="flat", model=model, geometry=r["geometry_variant"], participant=u,
            posture=pos, upper=cap, lower=float(r["lung_lower_ohm_m"]), lung=float(r["rho_lung_ohm_m"]),
            state=state, wall=float(cal["rho_wall_ohm_m"]) if cal["rho_wall_ohm_m"] else None,
            soft=float(cal["rho_soft_ohm_m"]) if cal["rho_soft_ohm_m"] else None,
            fat=float(cal["rho_fat_ohm_m"]) if cal["rho_fat_ohm_m"] else None,
            predicted={s: float(v["predicted_Z_ohm"]) for s, v in group.items()},
            recorded={s: float(v["measured_Z_ohm"]) for s, v in group.items()},
            z60_initial=float(cal["prediction_at_stage1_lung_reference_ohm"]), source="flat/flat_fields.csv")
        if not isclose(result["train_rmse_100_140_ohm"], float(r["train_RMSE_ohm"]), abs_tol=1e-8):
            raise ValueError(f"Independent analytic residual check failed for {key}")
        yield result
    if fields:
        raise ValueError("Some analytic fields have no associated inverse solution")


def layer_controls(observed, analytic):
    original = {(r["participant"], r["posture"]): r for r in analytic
                if r["model"] == "three_layer_fat_soft_q" and r["lung_upper_ohm_m"] == 17}
    for r in read_csv(ROOT / "flat/layer_order_control.csv"):
        u, pos = r["participant"], r["posture"]
        if r["stage1_reachable"] != "True" or r["size200_used_for_selection"] != "False":
            raise ValueError("Missing 60-mm calibration or non-independent 200-mm control")
        variant = r["control_variant"]
        row = compare(
            observed, family="flat", model=variant, geometry=r["geometry_variant"], participant=u,
            posture=pos, upper=int(float(r["lung_upper_ohm_m"])), lower=float(r["lung_lower_ohm_m"]),
            lung=float(r["rho_lung_ohm_m"]), state=r["lung_solution"], wall=None,
            soft=float(r["rho_soft_ohm_m"]), fat=float(r["rho_fat_ohm_m"]),
            predicted={s: float(r[f"Z{s}_predicted_ohm"]) for s in SIZES},
            recorded={s: float(r[f"Z{s}_measured_ohm"]) for s in SIZES},
            z60_initial=float(r["stage1_predicted_Z60_ohm"]), source="flat/layer_order_control.csv")
        if variant == "fat_soft_gapdrop":
            for metric in ("rho_lung_ohm_m", "train_rmse_100_140_ohm", "predicted200_ohm"):
                if not isclose(row[metric], original[u, pos][metric], abs_tol=1e-8):
                    raise ValueError("Unchanged three-layer reference failed to reproduce")
        else:
            yield row



METHOD_NAMES = {
    "two_layer_effective": "Плоская, два слоя, общее ρ",
    "two_layer_series_q": "Плоская, два слоя, последовательная смесь по КТ",
    "two_layer_parallel_q": "Плоская, два слоя, параллельная смесь по КТ",
    "three_layer_fat_soft_q": "Плоская, три слоя, жир, мягкие ткани и лёгкое",
    "fat_soft_full_h": "Плоская, те же слои с полной толщиной стенки",
    "soft_fat_gapdrop": "Плоская, три слоя в порядке мягкие ткани, жир и лёгкое",
    "three_layer_finite_lung_shared_wall": "Плоская, три слоя с конечной толщиной лёгкого",
    "historical_halfspace60_then_two_layer": "Плоская, на 60 мм однородная среда, далее два слоя",
    "pure_fem_common": "FEM, общее ρ мягких тканей и жира",
    "pure_fem_separate_q": "FEM, разные ρ мягких тканей и жира",
    "mixed_flat60_fem": "Смешанная, однородная среда на 60 мм, далее FEM",
}



POSITIONS = (("U1", "seated"), ("U1", "lying"), ("U2", "seated"), ("U2", "lying"))
POSITIONS_HEADER = "У1, сидя | У1, лёжа | У2, сидя | У2, лёжа"


def russian_number(value, digits=2, *, signed=False):
    prefix = "+" if signed and value > 0 else ""
    return prefix + f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def result_tables(rows, method_names):
    primary = {(r["model"], r["participant"], r["posture"]): r for r in rows
               if r["lung_upper_ohm_m"] == 17}
    sections = ["# Результаты при верхней границе ρ лёгких 17 Ом·м", "",
                "Для каждого участника приведены два отдельных расчёта, сидя и лёжа. "
                "Для подбора ρ лёгких использовали 100 и 140 мм. Измерения 200 мм оставлены для проверки. "
                "[Постановка и исходные импедансы](README.md) · [Численные результаты для всех трёх границ](comparison.csv)", ""]
    tables = (
        ("Параметры первого слоя или тканей по 60 мм, Ом·м",
         "Одно число означает общее эффективное ρ. Два числа через косую черту обозначают ρ мягких тканей и ρ жира "
         "при заданном отношении между ними. Для плоской смеси приводятся свойства двух составляющих. "
         "В FEM ρ кости и сердечной области зафиксированы на 48,10 и 4,65 Ом·м соответственно.",
         lambda r: russian_number(r["rho_soft_ohm_m"]) + " / " + russian_number(r["rho_fat_ohm_m"])
         if r["rho_soft_ohm_m"] is not None else russian_number(r["rho_equivalent_at60_ohm_m"])),
        ("Условная оценка ρ лёгких по 100 и 140 мм, Ом·м",
         "Стрелка вниз означает минимум на нижней границе, стрелка вверх — на верхней. "
         "Число без стрелки соответствует внутреннему минимуму.",
         lambda r: russian_number(r["rho_lung_ohm_m"]) + {"lower": " ↓", "upper": " ↑", "interior": ""}[r["lung_solution"]]),
        ("Ошибка подбора на 100 и 140 мм, Ом",
         "Среднеквадратичная невязка двух импедансов показывает, как расчёт согласуется с размерами, использованными для подбора.",
         lambda r: russian_number(r["train_rmse_100_140_ohm"])),
        ("Ошибка прогноза на 200 мм, %",
         "Положительный знак означает завышение импеданса, отрицательный — занижение. Измеренные импедансы 200 мм "
         "в порядке столбцов составляли 22,937, 20,868, 39,717 и 38,712 Ом.",
         lambda r: russian_number(r["error200_percent"], digits=1, signed=True)),
    )
    for title, note, cell in tables:
        sections.extend(["## " + title, "", note, "", "| Способ расчёта | " + POSITIONS_HEADER + " |",
                         "|---|---:|---:|---:|---:|"])
        for model, title in method_names.items():
            values = [cell(primary[model, u, pos]) for u, pos in POSITIONS]
            sections.append("| " + title + " | " + " | ".join(values) + " |")
        sections.append("")
    return "\n".join(sections)


def save_comparison(rows, method_names):
    keys = {(r["model"], r["participant"], r["posture"], r["lung_upper_ohm_m"]) for r in rows}
    expected = {(m, u, pos, cap) for m in method_names for u, pos in POSITIONS
                for cap in ((17,) if m in ("fat_soft_full_h", "soft_fat_gapdrop") else CAPS)}
    if keys != expected or len(rows) != len(expected):
        raise ValueError(f"Incomplete or duplicate results, missing={expected - keys}, extra={keys - expected}")
    order = {name: i for i, name in enumerate(method_names)}
    rows.sort(key=lambda r: (order[r["model"]], POSITIONS.index((r["participant"], r["posture"])), r["lung_upper_ohm_m"]))
    with (ROOT / "comparison.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "primary_results.md").write_text(result_tables(rows, method_names), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    measured = observations()
    analytic = list(flat_variants(measured))
    save_comparison([*analytic, *layer_controls(measured, analytic), *fem_variants(measured)], METHOD_NAMES)
