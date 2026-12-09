"""Rank, interpolation and RR-boundary controls on a common first-RR support."""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.interpolate import PchipInterpolator
import tissue_delay as experiment

METHODS = ("linear", "pchip")


def interpolation(method, times, values):
    if method == "linear":
        return lambda u: experiment.interpolate(times, values, u)
    return PchipInterpolator(times, values, extrapolate=False)


def rank_with_intercept(values):
    if not len(values):
        return 0
    design = np.column_stack((np.ones(len(values)), values))
    return int(np.linalg.matrix_rank(design))


def score(archive):
    t,h,n,rr = experiment.ct_inputs()
    t1,t2=t[:n],t[n:]
    fields=experiment.fem_inputs()
    limits=fields["seated_ref"]["back"][0][[0,-1]]
    for leads in fields.values():
        np.testing.assert_array_equal(limits,leads["back"][0][[0,-1]])
    train={m:interpolation(m,t1,h[:n]) for m in METHODS}
    full={m:interpolation(m,t,h) for m in METHODS}
    second={m:interpolation(m,t2,h[n:]) for m in METHODS}
    for method in METHODS:
        np.testing.assert_allclose(full[method](t),h,rtol=0,atol=1e-12)
        assert np.isnan(full[method]([t[0]-1,t[-1]+1])).all()

    def support(times,methods):
        valid=np.ones(len(times),dtype=bool)
        for m in methods:
            current=train[m](times)
            valid &= (current>=limits[0]) & (current<=limits[1])
            for lag in experiment.LAGS:
                valid &= np.isfinite(train[m](times-lag))
        return valid

    grid=np.arange(200)*rr[0]/200
    keep=support(grid,METHODS)
    tt=grid[keep]
    np.testing.assert_array_equal(np.flatnonzero(keep),np.arange(114,137))
    ranks=[];fits=[];contrasts=[];summaries=[]
    for label,valid in (("primary_linear",support(t1,["linear"])),("common",support(t1,METHODS))):
        measured=t1[valid]
        np.testing.assert_array_equal(measured,t1[[5]])  # the 62% image
        for method in METHODS:
            for lag in experiment.LAGS:
                y=train[method](measured-lag)
                exact=np.isclose((measured-lag)[:,None],t1,rtol=0,atol=1e-7).any(axis=1)
                ranks.append(dict(support=label,method=method,lag_ms=lag,n_observed_frames=len(y),
                    observed_phase_pct=62,observed_time_ms=measured.item(),h_delayed_ml=y.item(),
                    rank_with_intercept=rank_with_intercept(y),n_parameters=2,
                    rank_after_centering=int(np.linalg.matrix_rank((y-y.mean())[:,None])),
                    n_exact_delayed_and_observed=int(exact.sum()),rank_exact_pairs=rank_with_intercept(y[exact])))

    for pose,beats,filtered in experiment.recordings(archive):
        train_obs=experiment.observed(filtered["back"],beats,tt,rr[0])
        obs={ch:experiment.observed(signal,beats,t2-rr[0],rr[1]) for ch,signal in filtered.items()}
        for name in (pose+"_ref",pose+"_h1p5"):
            leads=fields[name]
            geometry={ch:experiment.interpolate(*field[:2],h[n:]) for ch,field in leads.items()}
            assert np.isfinite(geometry["arm"]).all() and np.array_equal(np.isfinite(geometry["back"]),[False,True,True])
            zero={}
            for method in METHODS:
                rear=experiment.interpolate(*leads["back"][:2],train[method](tt))
                for lag in experiment.LAGS:
                    old=train[method](tt-lag)
                    beta,rmse=experiment.calibrate(old,train_obs,rear)
                    design=np.column_stack((np.ones(len(tt)),old))
                    coeff,_,dim,_=np.linalg.lstsq(design,train_obs-rear,rcond=None)
                    assert dim==2
                    np.testing.assert_allclose(coeff[1],beta,rtol=0,atol=1e-12)
                    if lag==0: zero[method]=beta
                    fits.append(dict(set_id=name,method=method,lag_ms=lag,n_grid=len(tt),
                        first_phase_pct=57,last_phase_pct=68,first_ms=tt[0],last_ms=tt[-1],
                        n_measured_ct=1,grid_rank=int(dim),back_intercept_mohm=coeff[0],
                        beta_mohm_per_ml=beta,beta_method_zero=zero[method],beta_linear_zero=zero["linear"],
                        calibration_rmse_mohm=rmse,source_sd_ml=old.std()))
                    u=t2-lag
                    delayed=full[method](u)
                    bridge=(u>t1[-1]) & (u<t2[0])
                    # Preserve the full PCHIP everywhere outside the unsampled
                    # inter-frame interval. Only its interior shape is switched.
                    hybrid=np.where(bridge,full["linear"](u),delayed)
                    local=second[method](u)
                    for mode,idx in experiment.MODES.items():
                        ja,jb=(float(sum(leads[ch][2][idx])) for ch in ("arm","back"))
                        for ch in ("arm","back"):
                            g=ja/jb if ch=="arm" else 1.
                            for policy,b in (("refit",beta),("fixed_method0",zero[method]),("fixed_linear0",zero["linear"])):
                                key=dict(set_id=name,mode=mode,method=method,lag_ms=lag,channel=ch,slope=policy)
                                errors=[]; signs=[]; hybrids=[]; locals_=[]
                                for i,j in experiment.PAIRS:
                                    measured=obs[ch][j]-obs[ch][i]
                                    geom=geometry[ch][j]-geometry[ch][i]
                                    predicted=geom+g*b*(delayed[j]-delayed[i])
                                    alternative=geom+g*b*(hybrid[j]-hybrid[i])
                                    same_rr=geom+g*b*(local[j]-local[i])
                                    contrasts.append(dict(**key,from_pct=experiment.phase.TEST[i],to_pct=experiment.phase.TEST[j],
                                        from_source_ms=u[i],to_source_ms=u[j],from_on_bridge=bool(bridge[i]),
                                        to_on_bridge=bool(bridge[j]),from_before_second_R=bool(u[i]<rr[0]),
                                        to_before_second_R=bool(u[j]<rr[0]),observed_mohm=measured,geometry_mohm=geom,
                                        beta_used=b,predicted_mohm=predicted,residual_mohm=measured-predicted,
                                        hybrid_bridge_linear_mohm=alternative,full_minus_hybrid_mohm=predicted-alternative,
                                        only_second_rr_mohm=same_rr))
                                    if j==i+1 and np.isfinite(predicted):
                                        errors.append(measured-predicted);signs.append(np.sign(predicted))
                                        hybrids.append(np.sign(alternative))
                                        if np.isfinite(same_rr): locals_.append(np.sign(same_rr))
                                targets=np.sign(np.diff(obs[ch]))
                                targets=targets[np.isfinite(np.diff(geometry[ch]))]
                                pattern=lambda a:"".join("+" if v>0 else "-" if v<0 else "0" for v in a)
                                summaries.append(dict(**key,n_adjacent=len(errors),observed_signs=pattern(targets),
                                    predicted_signs=pattern(signs),n_correct=int(sum(targets==signs)),
                                    rmse_mohm=np.sqrt(np.mean(np.square(errors))),hybrid_signs=pattern(hybrids),
                                    second_rr_only_n=len(locals_)))
    assert len(contrasts)==4*2*7*2*2*3*3
    for r in contrasts:
        for k,v in r.items():
            if isinstance(v,(float,np.floating)) and not np.isfinite(v): r[k]=None
    return {"rank":ranks,"fits":fits,"contrasts":contrasts,"summary":summaries}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    for name,rows in score(args.archive).items():
        experiment.fwd.export(f"tissue_delay_interpolation_{name}.csv",rows,args.check)
        print(name,len(rows))
