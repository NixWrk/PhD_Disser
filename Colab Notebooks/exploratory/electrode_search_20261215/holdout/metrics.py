"""Fixed scoring rules for ЭС1.5 В. Lag and contrasts are diagnostic only."""
import numpy as np
from scipy import signal


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def ratio(a, b):
    return float(a/b) if b else None


def corr(x, y):
    x, y = x-x.mean(), y-y.mean()
    return ratio(x @ y, np.linalg.norm(x)*np.linalg.norm(y))


def contrast(x):
    """20–35% minus 0–5% of the same QRS interval on the 200-point phase grid."""
    return x[..., 40:70].mean(axis=-1) - x[..., :10].mean(axis=-1)


def lag(x, y, duration_ms):
    """Positive for later observed y. Linear cross-correlation with fixed energy denominator."""
    n = round(duration_ms)
    if rms(x-x.mean()) == 0 or rms(y-y.mean()) == 0:
        return None, None, None
    samples = np.arange(n) * len(x) / n
    def grid(v):
        z = np.interp(samples, np.arange(len(v)), v)
        return z-z.mean()
    p, q = grid(x), grid(y)
    c = signal.correlate(q, p, mode="full", method="fft")[n-151:n+150]
    c /= np.linalg.norm(q)*np.linalg.norm(p)
    j = int(np.argmax(np.abs(c)))
    near = np.flatnonzero(abs(c) >= .95*abs(c[j]))
    return j-150, float(c[j]), int(near[-1]-near[0])


def sign_hit(a, b):
    return int(np.sign(a) == np.sign(b)) if a != 0 and b != 0 else None


def evaluate(pred, y, n_ms, lo, hi, beats, obs):
    err = pred-y
    rel = ratio(rms(err), rms(y))
    d, strength, spread = lag(pred, y, n_ms)
    dx, dy = contrast(pred), contrast(y)
    return dict(rmse_mohm=rms(err), mae_mohm=float(abs(err).mean()), bias_mohm=float(err.mean()),
                relative=rel, explained=1-rel**2 if rel is not None else None,
                observed_rms_mohm=rms(y), predicted_rms_mohm=rms(pred),
                contrast_pred_mohm=dx, contrast_obs_mohm=dy, sign_match=sign_hit(dx,dy),
                corr0=corr(pred,y), lag_ms=d, lag_corr=strength, lag95_span_ms=spread,
                bracket_fraction=float(np.mean((lo <= y) & (y <= hi))),
                mean_width_mohm=float(np.mean(hi-lo)), cycle_rmse_mohm=rms(beats-obs),
                cycle_relative=ratio(rms(beats-obs), rms(obs)))


def sensitivity(x, obs, w, duration, seed=15122026, count=400):
    """Paired cycle resampling; calibration, labels, and timing rule remain fixed."""
    indices = np.random.default_rng(seed).integers(len(obs), size=(count, len(obs)))
    out = []
    for ind in indices:
        p = np.median(x[ind], axis=0) @ w
        y = np.median(obs[ind], axis=0)
        error = rms(p-y)
        d = lag(p, y, np.median(duration[ind]))[0]
        out.append([error, ratio(error,rms(y)), contrast(p), contrast(y), d])
    result = {}
    for key, vals in zip(("rmse_mohm", "relative", "pred_contrast", "obs_contrast", "lag_ms"),
                         zip(*out)):
        finite = [v for v in vals if v is not None]
        if finite:
            result[key+"_q05"], result[key+"_q95"] = np.quantile(finite, [.05,.95])
        else:
            result[key+"_q05"] = result[key+"_q95"] = None
    return result


def extreme_run(z):
    """Longest contiguous repetition of the observed minimum or maximum."""
    def run(v):
        edges = np.flatnonzero(np.diff(np.r_[False, z == v, False]))
        return int(max(np.diff(edges.reshape(-1, 2), axis=1).ravel(), default=0))
    return max(run(z.min()), run(z.max()))


def waveform_quality(curves):
    med = np.median(curves, axis=0)
    leave_out = [corr(v, np.median(np.delete(curves, j, axis=0), axis=0))
                 for j,v in enumerate(curves)]
    ok = sum(v is not None and v >= .5 for v in leave_out)
    amp = np.ptp(curves, axis=1)
    resid = rms(curves-med)
    return dict(ptp_mohm=float(np.ptp(med)), ptp_cycle_sd_mohm=float(np.std(amp, ddof=1)),
                template_rms_mohm=rms(med), scatter_mohm=resid,
                template_over_scatter=ratio(rms(med), resid), stable_shape=ok,
                stable_sign=int(np.count_nonzero(contrast(curves)*contrast(med)>0)),
                positive=int(np.sum(contrast(curves)>0)), negative=int(np.sum(contrast(curves)<0)),
                template_contrast_mohm=contrast(med))


def quality(z, ce, cph, main, paired, filtered, pairs):
    """No effect on the stored selection, forecast or primary denominator."""
    index = np.concatenate([np.arange(a,b) for a,b in pairs])
    v = z[index]
    even, odd = v[index%2==0], v[index%2==1]
    result = waveform_quality(main)
    result.update(base_ohm=np.median(v), within_sd_ohm=np.std([np.median(z[a:b]) for a,b in pairs], ddof=1),
                  extreme_run_ms=extreme_run(v), even_odd_half_mohm=500*(np.median(even)-np.median(odd)),
                  paired_change_rms_mohm=rms(main-paired),
                  ce_corr=corr(filtered[index],ce[index]), cph_corr=corr(filtered[index],cph[index]))
    flags = []
    if result["extreme_run_ms"] >= 5:
        flags.append("repeated_extreme")
    if result["stable_shape"] * 2 < len(main):
        flags.append("weak_shape")
    if result["stable_sign"] * 4 < len(main)*3:
        flags.append("variable_sign")
    if result["scatter_mohm"] >= result["template_rms_mohm"]:
        flags.append("scatter")
    if any(v is not None and abs(v) >= .7 for v in (result["ce_corr"], result["cph_corr"])):
        flags.append("contact_association")
    result["flags"] = "|".join(flags) or "none"
    return result
