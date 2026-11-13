"""Estimate two tissue pulses from the nine size-specific median impedance curves."""

import json

from compare import HERE, SIZES, csvout, digest, load_measurements, load_scenarios, predict
import matplotlib.pyplot as plt
import numpy as np


MAIN = (50000, "blood_proxy")
FAT_RANGE_PCT = (0.0, 0.01, 0.05)
TISSUES = ("Мягкие ткани", "Лёгкие", "Кость", "Сердце", "Жир")


def limit_range(wave, cap):
    """Least-squares projection of a centered wave onto a peak-to-peak limit."""
    if np.ptp(wave) <= cap:
        return wave
    if cap == 0:
        return np.zeros_like(wave)
    # The bounds bracket every possible lower endpoint of a centered wave.
    left, right = -cap, 0.0
    for _ in range(60):
        lower = (left + right) / 2
        if np.clip(wave, lower, lower + cap).mean() < 0:
            left = lower
        else:
            right = lower
    return np.clip(wave, right, right + cap)


def fit_scenario(rows, observed):
    j = np.array([row["J_logrho_ohm"] for row in rows])
    rho = np.array(rows[0]["rho_ohm_m"])
    all_sizes = np.arange(len(SIZES))
    rhs = np.column_stack((observed, j[:, 4]))
    _, estimates, condition = predict(j, [0, 1], all_sizes, all_sizes, rhs)
    without_fat = estimates[:, :-1]
    fat_transfer = estimates[:, -1]
    # Only the component of the fat sensitivity outside the two-tissue span
    # can improve the fit. Estimate that component, then restrict its range.
    residual_fat = j[:, 4] - j[:, :2] @ fat_transfer
    if np.linalg.norm(residual_fat) <= 1e-12 * np.linalg.norm(j[:, 4]):
        raise ValueError("The fat sensitivity lies in the two-tissue span")
    residual = observed - j[:, :2] @ without_fat
    free_fat = (residual_fat @ residual) / (residual_fat @ residual_fat)
    free_fat -= free_fat.mean()

    cases = []
    for cap in FAT_RANGE_PCT:
        fat = limit_range(free_fat, cap / 100)
        estimate = without_fat - fat_transfer[:, None] * fat
        signal = j[:, :2] @ estimate + j[:, 4, None] * fat
        error = signal - observed
        delta = rho[[0, 1, 4], None] * np.vstack((estimate, fat))
        max_range_change = rho[:2] * np.abs(fat_transfer) * cap / 100
        assert abs(fat.mean()) < 1e-12 and np.ptp(fat) <= cap / 100 + 1e-12
        assert np.all(np.abs(np.ptp(delta[:2], axis=1)
                             - rho[:2] * np.ptp(without_fat, axis=1))
                      <= max_range_change + 1e-12)
        cases.append((
            dict(fat_range_limit_pct=cap, fat_range_fitted_pct=100 * float(np.ptp(fat)),
                 range_ohm_m=np.ptp(delta, axis=1).tolist(),
                 min_ohm_m=delta.min(axis=1).tolist(), max_ohm_m=delta.max(axis=1).tolist(),
                 max_range_change_from_fixed_fat_ohm_m=max_range_change.tolist(),
                 rmse_mohm=1000 * float(np.sqrt(np.mean(error**2))),
                 rmse_by_size_mohm=(1000 * np.sqrt(np.mean(error**2, axis=1))).tolist()),
            delta,
        ))

    return dict(rho0_ohm_m=dict(zip(TISSUES, rho.tolist())),
                normalized_two_tissue_condition=condition,
                fat_transfer_to_two_tissues=fat_transfer.tolist(),
                observed_range_mohm=(1000 * np.ptp(observed, axis=1)).tolist(),
                fixed_fat_tissue_signal_range_mohm=(
                    1000 * np.abs(j[:, :2]) * np.ptp(without_fat, axis=1)).tolist()), cases


def plot_waveforms(phase, cases):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    labels = ("Постоянное ρ жира", "Размах ρ жира до 0,01 %", "Размах ρ жира до 0,05 %")
    styles = (("#182235", "-"), ("#007d8c", "--"), ("#aa4d16", "-."))
    for i, ax in enumerate(axes):
        for (_, delta), label, (color, linestyle) in zip(cases, labels, styles):
            ax.plot(100 * phase, 1000 * delta[i], label=label,
                    color=color, linestyle=linestyle, linewidth=2)
        ax.axhline(0, color="#64748b", linewidth=0.7, alpha=0.6)
        ax.set_title(TISSUES[i])
        ax.set_xlabel("Фаза интервала R–R, %")
        ax.set_ylabel(r"Изменение $\rho$, $10^{-3}$ Ом·м")
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ",").replace("-", "−"))
        ax.set_xlim(0, 100)
        ax.grid(alpha=0.23)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.suptitle("Расчёт пульсовых изменений удельного сопротивления у У1\n"
                 "Девять сборок МГТУ, сценарий 50 кГц, ρ сердца 1,35 Ом·м")
    fig.savefig(HERE / "two_tissue_waveforms.png", dpi=180)
    plt.close(fig)


def main():
    path, cycles, observed, _, _ = load_measurements()
    phase = np.arange(observed.shape[1]) / observed.shape[1]
    records = []
    summaries = []
    for (freq, heart), rows in sorted(load_scenarios().items()):
        scenario = dict(frequency_hz=freq, heart_scenario=heart)
        context, cases = fit_scenario(rows, observed)
        summaries.append(dict(**scenario, **context, cases=[case for case, _ in cases]))
        for case, delta in cases:
            for fraction, (soft, lung, fat) in zip(phase, delta.T):
                records.append(dict(**scenario, fat_range_limit_pct=case["fat_range_limit_pct"],
                                    phase_RR=fraction, soft_delta_rho_ohm_m=soft,
                                    lung_delta_rho_ohm_m=lung, fat_delta_rho_ohm_m=fat))
        if (freq, heart) == MAIN:
            plot_waveforms(phase, cases)
    csvout("two_tissue_waveforms.csv", records)
    result = dict(subject="У1", status="exploratory_hypothesis_not_validated",
                  sizes_mm=SIZES.tolist(), cycles_per_size=[len(c) for c in cycles],
                  pulse_input_sha256=digest(path), scenarios=summaries)
    (HERE / "two_tissue_fit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summaries[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
