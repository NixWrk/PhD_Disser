"""Свести расчётные параметры правой задней сборки с измеренными окнами задержки.

Запуск из любой папки: python summarize_rho.py. Единицы в заголовках CSV.
Знаковый межфазовый контраст и размах медианной волны — разные оценки.
"""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[2]
PRIVATE = ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory" / STUDY.name / HERE.name
KEY = ["participant", "posture", "size_mm"]
GROUP = KEY[:2]
WINDOW = "inspiration_candidate"


def measurements():
    flat = pd.read_csv(HERE / "flat_fields.csv")
    cols = KEY + ["measured_Z_ohm", "start_s", "stop_s", "strict_common_cycles",
                  "timing_pass_cycles", "pulse_contrast_mohm", "pulse_median_wave_ptp_mohm",
                  "pulse_contrast_q25_mohm", "pulse_contrast_q75_mohm",
                  "arm_contrast_mohm", "arm_median_wave_ptp_mohm", "cycle_set_sha256"]
    a = flat.loc[flat.model.eq("layer60_fixedlung"), cols].rename(columns={
        "strict_common_cycles": "common_cycles", "timing_pass_cycles": "N",
        "pulse_contrast_mohm": "back_contrast_mohm",
        "pulse_median_wave_ptp_mohm": "back_median_wave_ptp_mohm"})
    if len(a) != 16 or a.duplicated(KEY).any():
        raise ValueError("В фазовом наборе ожидались четыре размера в четырёх группах")
    a["pulse_status"] = np.select(
        [a.size_mm.eq(60), a.N.lt(5), a.common_cycles.lt(5)],
        ["no_reproducible_60mm_pulse", "insufficient_timing_cycles", "insufficient_strict_pairs"],
        default="conditional_phase_candidate",
    )
    return a


FLAT_MODELS = ("halfspace60", "layer60_fixedlung", "sequential60_then100140", "joint_loo200", "joint_all")


def flat_scalar_fields():
    f = pd.read_csv(HERE / "flat_fields.csv")
    f = f[f.model.isin(FLAT_MODELS)].copy()
    same = f.model.eq("halfspace60")
    f["J_ohm"] = np.where(same, f.j_common_ohm, f.j_wall_ohm)
    f["component"] = np.where(same, "medium", "wall")
    f = f.rename(columns={"baseline_train_sizes_mm": "calibration_mm",
                          "rho_wall_ohm_m": "rho_ohm_m", "baseline_status": "fit_status"})
    return f[KEY + ["model", "component", "calibration_mm", "fit_status", "rho_ohm_m",
                    "J_ohm", "predicted_Z_ohm"]]


def fem_scalar_fields():
    f = pd.read_csv(HERE / "fem60_fields.csv")
    parts = []
    for scenario, component, col in [
        ("soft_only", "soft", "rho_soft_ohm_m"), ("fat_only", "fat", "rho_fat_ohm_m"),
        ("common_absolute", "wall", "rho_soft_ohm_m"),
        ("common_multiplier", "soft", "rho_soft_ohm_m"), ("common_multiplier", "fat", "rho_fat_ohm_m"),
    ]:
        h = f[f.scenario.eq(scenario)].copy()
        h["model"], h["component"], h["calibration_mm"] = "fem_" + scenario, component, "60"
        h = h.rename(columns={col: "rho_ohm_m", "j_scenario_ohm": "J_ohm"})
        parts.append(h[KEY + ["model", "component", "calibration_mm", "fit_status", "rho_ohm_m",
                              "J_ohm", "predicted_Z_ohm"]])
    return pd.concat(parts, ignore_index=True)


def historical_common():
    h = pd.read_csv(STUDY / "small_arrays/fused_holdouts.csv")
    h = h[(h.pair == "back_arm") & (h.side == "right")].copy()
    h["model"] = "fem_common_100"
    h["component"] = "wall"
    h["calibration_mm"] = "100"
    h["fit_status"] = "fit"
    h = h.rename(columns={"rho_common_ohm_m": "rho_ohm_m", "J_common_ohm": "J_ohm"})
    return h[KEY + ["model", "component", "calibration_mm", "fit_status", "rho_ohm_m",
                    "J_ohm", "predicted_Z_ohm"]]


def nominal_tissues():
    fields = pd.read_csv(STUDY / "small_arrays/tissue_fields.csv")
    ref = fields[(fields.scenario == "gabriel100_proxy") & (fields.frequency_hz == 100000)]
    if not ref.groupby("tissue").rho_ohm_m.nunique().eq(1).all():
        raise ValueError("Неоднозначные исходные удельные сопротивления")
    return ref.groupby("tissue").rho_ohm_m.first().to_dict()


def scalar_pulses(fields, observations):
    """Один свободный параметр или фиксированное отношение свойств на той же базе."""
    keys = KEY + ["model", "component"]
    if fields.duplicated(keys).any():
        raise ValueError("Повтор строки чувствительности")
    a = fields.merge(observations, on=KEY, validate="many_to_one")
    if len(a) != len(fields):
        raise ValueError("Для части расчётов отсутствует соответствующее окно записи")
    ok = a.pulse_status.eq("conditional_phase_candidate") & a.rho_ohm_m.gt(0) & a.J_ohm.abs().gt(1e-12)
    a["delta_rho_signed_ohm_m"] = np.nan
    a["delta_rho_ptp_ohm_m"] = np.nan
    scale = a.loc[ok, "rho_ohm_m"] / (1000 * a.loc[ok, "J_ohm"])
    a.loc[ok, "delta_rho_signed_ohm_m"] = scale * a.loc[ok, "back_contrast_mohm"]
    a.loc[ok, "delta_rho_ptp_ohm_m"] = scale.abs() * a.loc[ok, "back_median_wave_ptp_mohm"]
    interval = a.loc[ok, ["pulse_contrast_q25_mohm", "pulse_contrast_q75_mohm"]].mul(scale, axis=0)
    a.loc[ok, "delta_rho_signed_q25_ohm_m"] = interval.min(axis=1)
    a.loc[ok, "delta_rho_signed_q75_ohm_m"] = interval.max(axis=1)
    a["Z_error_pct"] = 100 * (a.predicted_Z_ohm / a.measured_Z_ohm - 1)
    return a.sort_values(["participant", "posture", "model", "size_mm", "component"])


def mixture_factors(fat_fraction, contrast):
    """Точные коэффициенты rho_soft/rho_eff при двух заданных законах смешения."""
    if not (0 <= fat_fraction <= 1 and contrast > 0):
        raise ValueError("Недопустимые доля жира или отношение удельных сопротивлений")
    return {"parallel": 1 - fat_fraction + fat_fraction / contrast,
            "series": 1 / (1 - fat_fraction + fat_fraction * contrast)}


def save_csv(frame, name):
    frame.to_csv(HERE / name, index=False, float_format="%.12g", lineterminator="\n")


def ct_mixtures(pulses):
    ct = pd.read_csv(HERE / "ct_composition.csv")
    primary = ct[ct.primary & ct.side.eq("right")].set_index("participant")
    ref = nominal_tissues()
    q = ref["fat"] / ref["soft_background"]
    rows = []
    for a in pulses[pulses.model.isin(["layer60_fixedlung", "fem_common_absolute"])].itertuples():
        roi = primary.loc[a.participant]
        f = roi.fat_fraction_soft_plus_fat
        for law, soft_factor in mixture_factors(f, q).items():
            for comp, factor in [("soft", soft_factor), ("fat", q * soft_factor)]:
                rows.append(dict(participant=a.participant, posture=a.posture, size_mm=a.size_mm,
                                 effective_model=a.model, law=law, component=comp,
                                 fat_fraction=f, fixed_fat_to_soft_rho=q, factor=factor,
                                 rho_effective_ohm_m=a.rho_ohm_m, rho_ohm_m=factor * a.rho_ohm_m,
                                 delta_rho_eff_signed_ohm_m=a.delta_rho_signed_ohm_m,
                                 delta_rho_signed_ohm_m=factor * a.delta_rho_signed_ohm_m,
                                 delta_rho_eff_ptp_ohm_m=a.delta_rho_ptp_ohm_m,
                                 delta_rho_ptp_ohm_m=factor * a.delta_rho_ptp_ohm_m,
                                 pulse_status=a.pulse_status))
    return pd.DataFrame(rows)



def bilateral_inverse(cycles):
    """Два синхронных задних отведения, две изменяемые ткани, справочная базовая точка."""
    fields = pd.read_csv(STUDY / "small_arrays/tissue_fields.csv")
    fields = fields[fields.scenario.eq("gabriel100_proxy") & fields.role.eq("primary")]
    Jcols = ["soft_background", "fat"]
    base = nominal_tissues()
    rho = np.array([base[t] for t in Jcols])
    rows = []
    recorded = cycles[cycles.pair.eq("bilateral") & cycles.status.ne("missing_record")]
    for (u, pose, size), h in recorded.groupby(KEY):
        if len(h) != 2:
            raise ValueError("В двусторонней пробе ожидались оба канала")
        h = h.set_index("channel").loc[["BEI1", "BEI2"]]
        if h.cycle_set_sha256.nunique(dropna=False) != 1 or h.status.nunique() != 1:
            raise ValueError("Несовпадение циклов или статуса правого и левого каналов")
        a = fields[(fields.participant == u) & (fields.size_mm == size)]
        J = a.pivot(index="placement", columns="tissue", values="J_logrho_ohm").loc[
            ["back_right", "back_left"], Jcols].to_numpy()
        C = h.signed_contrast_mohm.to_numpy(dtype=float)
        A = np.diag(rho) @ np.linalg.inv(J) / 1000
        eligible = (size != 60 and h.strict_common_cycles.ge(5).all() and np.isfinite(C).all())
        delta = A @ C if eligible else [np.nan, np.nan]
        gain = np.abs(A).sum(axis=1)
        rows.append(dict(participant=u, posture=pose, size_mm=size,
                         strict_common_cycles=h.strict_common_cycles.iloc[0],
                         right_contrast_mohm=C[0], left_contrast_mohm=C[1],
                         rho_soft_nominal_ohm_m=rho[0], rho_fat_nominal_ohm_m=rho[1],
                         right_Jsoft_ohm=J[0,0], right_Jfat_ohm=J[0,1],
                         left_Jsoft_ohm=J[1,0], left_Jfat_ohm=J[1,1],
                         delta_rho_soft_ohm_m=delta[0], delta_rho_fat_ohm_m=delta[1],
                         condition=np.linalg.cond(J),
                         soft_worst_shift_per_1mohm_ohm_m=gain[0],
                         fat_worst_shift_per_1mohm_ohm_m=gain[1],
                         source_status=h.status.iloc[0], eligible=eligible))
    return pd.DataFrame(rows)


def main():
    observations = measurements()
    fields = pd.concat([flat_scalar_fields(), fem_scalar_fields(), historical_common()], ignore_index=True)
    pulse = scalar_pulses(fields, observations)
    save_csv(pulse, "rho_by_size.csv")
    save_csv(ct_mixtures(pulse), "rho_ct_mixtures.csv")
    save_csv(bilateral_inverse(pd.read_csv(HERE / "cycle_manifest.csv")), "rho_bilateral.csv")
    print(f"{len(pulse)} строк производных и параметров, {observations.common_cycles.ge(5).sum()} пригодных записей")


if __name__ == "__main__":
    main()

