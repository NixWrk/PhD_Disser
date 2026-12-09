"""Sample filtered impedance at a CT frame's RR fraction or elapsed time after QRS."""
import numpy as np


def sample_impedance_phases(signal_ohm, rr_pairs, sample_rate_hz, phase_fractions, ct_rr_ms, clock):
    """Return milliseconds after electrical QRS and impedance (ohm), one row per beat.

    rr_pairs holds consecutive QRS sample indices [start, end) for each accepted
    beat. phase_fractions and ct_rr_ms supply one value per CT frame, including
    its reference frame if needed. No interpolation between beats is permitted.
    No anatomical timing event, sign convention or amplitude scale is fitted.
    """
    signal = np.asarray(signal_ohm, dtype=float)
    pairs = np.asarray(rr_pairs)
    fractions = np.asarray(phase_fractions, dtype=float)
    ct_periods = np.asarray(ct_rr_ms, dtype=float)
    if signal.ndim != 1 or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("Expected a single sampled channel and a positive sampling rate")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not pairs.size or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("Expected integer QRS sample pairs")
    if np.any(pairs[:, 0] < 0) or np.any(pairs[:, 1] >= len(signal)) or np.any(pairs[:, 1] <= pairs[:, 0]):
        raise ValueError("QRS indices must enclose positive RR intervals within the signal")
    if fractions.ndim != 1 or not fractions.size or fractions.shape != ct_periods.shape:
        raise ValueError("Each requested CT phase requires one fraction and one CT RR")
    if not np.all((fractions >= 0) & (fractions < 1)) or not np.all(np.isfinite(ct_periods) & (ct_periods > 0)):
        raise ValueError("Invalid phase fraction or CT RR duration")

    ms_per_sample = 1000 / float(sample_rate_hz)
    rr_ms = (pairs[:, 1:] - pairs[:, :1]) * ms_per_sample
    if clock == "percent_rr":
        offsets_ms = rr_ms * fractions
    elif clock == "ms_from_qrs":
        offsets_ms = np.broadcast_to(ct_periods * fractions, (len(pairs), len(fractions)))
    else:
        raise ValueError(f"Unknown phase clock: {clock}")
    if np.any(offsets_ms >= rr_ms):
        raise ValueError("A requested phase lies outside an accepted electrical beat")

    sample_indices = pairs[:, :1] + offsets_ms / ms_per_sample
    samples = np.interp(sample_indices, np.arange(signal.size), signal)
    if not np.isfinite(samples).all():
        raise ValueError("A requested phase has missing impedance samples")
    return offsets_ms, samples
