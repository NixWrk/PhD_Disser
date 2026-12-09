"""Sensitivity to a phase offset and the finite acquisition window of CT.

A positive offset samples the electrical ensemble later. The same offset is
applied at the anchor and every other frame. A selected offset is chosen on
the nine first-beat CT frames; test volumes never enter that choice. Rectangular
and triangular windows are sensitivity scenarios, not a reconstruction kernel.
"""
import argparse

import numpy as np

from phase_direction import BASE, phase, reference, write_table


OFFSETS = np.arange(-10.,10.25,.5)
WAVE_GRID = phase.GRID*100
KERNELS = ("point","box","triangle")


def observe(wave, frames, offset, kernel):
    p = reference(frames,"phase_percent") + offset
    if kernel == "point":
        return np.interp(p, WAVE_GRID, wave, period=100)
    if kernel not in ("box","triangle"):
        raise ValueError(f"Unknown acquisition window {kernel}")
    half_width = 50*reference(frames,"temporal_resolution_ms")/reference(frames,"rr_interval_ms")
    # Midpoint quadrature over the support of a symmetric unit-area kernel.
    u = (np.arange(1000)+.5)/500 - 1
    weights = np.ones_like(u) if kernel=="box" else 1-np.abs(u)
    y = np.interp(p[:,None]+half_width[:,None]*u, WAVE_GRID, wave, period=100)
    return np.average(y,axis=1,weights=weights)


def voltage_curve(rows, set_id):
    nodes = sorted((float(r["factor"]),float(r["represented_ml"]),float(r["Z_ohm"]))
                   for r in rows if r["set_id"]==set_id and r["role"]=="curve")
    f,v,z = np.array(nodes).T
    np.testing.assert_array_equal(f,[.9,.95,.975,1,1.025,1.05,1.1])
    y = 1000*(z-z[3])
    if not (np.all(np.diff(y)>0) or np.all(np.diff(y)<0)):
        raise ValueError(f"Inverse curve for {set_id} is not monotone")
    order = np.argsort(y)
    return y[order], (v-v[3])[order]


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def scores(observed, y, x, kv, beta, train_lv, test_lv):
    dz = observed-observed[0]
    n = len(train_lv)
    test_z = dz[n:]
    predicted = beta*dz/kv
    interval_z = np.diff(test_z)
    directions = int(np.sum(np.sign(np.diff(predicted[n:]))==np.sign(np.diff(test_lv))))
    sampled = beta*np.interp(test_z,y,x,left=np.nan,right=np.nan)
    roots = np.isfinite(sampled)
    return dict(train_rmse_linear_ml=rms(predicted[:n]-train_lv),
                test_rmse_linear_ml=rms(predicted[n:]-test_lv),n_same_direction_of_two=directions,
                test_dz_1_11_mohm=interval_z[0],test_dz_11_21_mohm=interval_z[1],
                test_dz_21_minus_anchor_mohm=test_z[2],
                test_n_in_10pct=int(sum(roots)),test_21_in_10pct=bool(roots[2]),
                test_rmse_10pct_ml=rms(sampled-test_lv) if roots.all() else None)


def select_train(rows):
    # Resolve exact ties by the smallest magnitude of the shift, then its sign.
    return min(rows,key=lambda r:(r["train_rmse_linear_ml"],abs(r["offset_pct_rr"]),r["offset_pct_rr"]))


def compare_postures(signals):
    out = []
    for size in phase.SIZES:
        seated, = (s for s in signals if s.size==size and s.posture=="seated")
        lying, = (s for s in signals if s.size==size and s.posture=="lying")
        for channel in ("arm","rear"):
            a, b = getattr(seated,channel), getattr(lying,channel)
            corr = np.array([np.corrcoef(a,np.roll(b,-int(2*t)))[0,1] for t in OFFSETS])
            best = int(np.argmax(corr))
            out.append(dict(rear_size_mm=size,channel=channel,comparison="lying_shifted_vs_seated",
                            pearson_r_zero=corr[OFFSETS==0][0],best_offset_pct_rr=OFFSETS[best],
                            pearson_r_best=corr[best],at_boundary=bool(abs(OFFSETS[best])==10)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    train,test = phase.load_ct()
    chamber = phase.fit_map(train)
    train_lv = reference(train,"LV_volume_mL")-chamber.lv0
    test_lv = reference(test,"LV_volume_mL")-chamber.lv0
    kv = {r["set_id"]:float(r["kv_mohm_per_ml"]) for r in phase.table(BASE/"matched_sensitivity.csv")}
    cases = phase.table(BASE/"range10_probes.csv")
    baseline = {r["set_id"]:r for r in phase.table(BASE/"range10_summary.csv")}
    profiles, choices = [], []
    signals = phase.november_signals()
    for signal in (s for s in signals if s.size==100):
        for role in ("ref","h1p5"):
            set_id = f"{signal.posture}_{role}"
            y,x = voltage_curve(cases,set_id)
            for kernel in KERNELS:
                experiment = []
                for offset in OFFSETS:
                    obs = observe(signal.arm,train+test,offset,kernel)
                    result = scores(obs,y,x,kv[set_id],chamber.slope,train_lv,test_lv)
                    row = dict(set_id=set_id,kernel=kernel,offset_pct_rr=offset,**result)
                    experiment.append(row)
                    if kernel=="point" and offset==0:
                        archived = baseline[set_id]
                        assert result["test_n_in_10pct"] == int(archived["n_unique"])
                        np.testing.assert_allclose(result["test_rmse_linear_ml"],float(archived["linear_rmse_ml"]),rtol=0,atol=1e-8)
                        if archived["rmse_ml"]:
                            np.testing.assert_allclose(result["test_rmse_10pct_ml"],float(archived["rmse_ml"]),rtol=0,atol=1e-8)
                profiles.extend(experiment)
                zero, = (r for r in experiment if r["offset_pct_rr"]==0)
                # Selection uses first-beat RMSE only. All other fields describe transfer.
                for tag, row in (("fixed_zero",zero),("first_rr_selected",select_train(experiment))):
                    choices.append(dict(selection=tag,**row))
    write_table("lag_profile.csv",profiles,args.check)
    write_table("lag_choices.csv",choices,args.check)
    comparisons = compare_postures(signals)
    write_table("posture_wave_similarity.csv",comparisons,args.check)
    # Estimate only the relative timing of the arm waves, using the other
    # two recordings. The held-out 100 mm record and all CT volumes are absent
    # from offset selection. Seated phase zero is an explicit convention.
    electrical_lag = float(np.median([r["best_offset_pct_rr"] for r in comparisons
                                      if r["channel"]=="arm" and r["rear_size_mm"] in (140,200)]))
    matched = [s for s in signals if s.size==100]
    waves = {s.posture:s.arm for s in matched}
    shifted = np.interp(WAVE_GRID+electrical_lag,WAVE_GRID,waves["lying"],period=100)
    transfer_r = np.corrcoef(shifted,waves["seated"])[0,1]
    transfer = []
    for sig in matched:
        tau = electrical_lag if sig.posture=="lying" else 0.
        obs = observe(sig.arm,train+test,tau,"point")
        for role in ("ref","h1p5"):
            set_id = sig.posture+"_"+role
            y,x = voltage_curve(cases,set_id)
            transfer.append(dict(set_id=set_id,offset_pct_rr=tau,
                                 cross_posture_100_r_after_transfer=transfer_r,
                                 **scores(obs,y,x,kv[set_id],chamber.slope,train_lv,test_lv)))
    write_table("posture_transfer.csv",transfer,args.check)
    print(f"{len(profiles)} offset scenarios, {len(choices)} fixed or first-beat comparisons.")


if __name__=="__main__":
    main()
