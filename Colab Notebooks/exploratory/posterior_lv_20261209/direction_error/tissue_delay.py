"""Forward tissue-delay experiment on a fixed millisecond clock (see tissue_delay.md)."""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import forward_residual as fwd
from ecg_timing import rec
from phase_clocks import sample_impedance_phases

phase = fwd.phase
LAGS = (0, 20, 40, 60, 80, 100, 120)
PAIRS = ((0, 1), (1, 2), (0, 2))
MODES = {"soft_fat_common": [0, 4], "lung": [1]}


def interpolate(x, y, at):
    return np.interp(at, x, y, left=np.nan, right=np.nan)


def centered(x):
    return x - np.mean(x)


def ct_inputs():
    train, test = phase.load_ct()
    frames = train + test
    t = np.array([r["time_from_first_r_ms"] for r in frames])
    h = np.array([r["whole_heart_volume_mL"] for r in frames])
    h = h - h[0]
    rr = [train[0]["rr_interval_ms"], test[0]["rr_interval_ms"]]
    for r in frames:
        i = r["cycle_index"]
        np.testing.assert_allclose(r["time_from_first_r_ms"],
            i*rr[0]+rr[i]*r["phase_percent"]/100, rtol=0, atol=1e-8)
    assert np.all(np.diff(t)>0) and tuple(r["phase_percent"] for r in test)==phase.TEST
    return t, h, len(train), rr


def recordings(archive):
    signals = {s.posture:s for s in phase.november_signals() if s.size==100}
    cycles = phase.table(fwd.HERE/"ecg_rr.local.csv")
    for (subject,pose,pair,size),data in rec.iter_exports(archive):
        if (subject,pair,size)!=("U1","back_arm",100):
            continue
        sig=signals[pose]
        selected=[r for r in cycles if r["record_id"]==sig.record]
        beats=np.array([(int(r["rr_start_index0"]),int(r["rr_end_index0"])) for r in selected])
        assert len(beats)==sig.n and {r["cycle_set_sha256"] for r in selected}=={rec.cycle_hash(beats)}
        filtered={}
        for ch,col,wave in (("arm",4,sig.arm),("back",3,sig.rear)):
            filtered[ch]=rec.filtered(data[:,col],"primary")
            np.testing.assert_allclose(np.median(rec.stack(filtered[ch],beats),axis=0),wave,rtol=0,atol=1e-8)
        yield pose,beats,filtered


def observed(wave, beats, ms, cycle_ms):
    _, stack=sample_impedance_phases(wave,beats,rec.FS,ms/cycle_ms,
                                      np.full(len(ms),cycle_ms),"ms_from_qrs")
    return 1000*np.median(stack,axis=0)


def fem_inputs():
    arm=[r for r in phase.table(fwd.STUDY/"range10_probes.csv") if r["q"]=="4096" and r["role"]=="curve"]
    back=[r for r in phase.table(fwd.STUDY/"volume_probes.csv") if r["q"]=="4096" and r["lead"]=="posterior"]
    plans={d:phase.read_json(fwd.PRIVATE/d/p) for d,p in
           (("range10","range10.local.json"),("volume","plan.local.json"))}
    states={r["state_id"]:r for r in phase.table(fwd.STUDY/"rear_sets.csv")}
    fields={}
    for name in fwd.STATES:
        rho=[float(states[name][f"rho_{t}_ohm_m"]) for t in ("soft","lung","bone","heart","fat")]
        fields[name]={"arm":fwd.curve(name,"arm",arm,rho,plans),"back":fwd.curve(name,"posterior",back,rho,plans)}
    return fields


def calibrate(h_lag, back_signal, back_geometry):
    # One free DC offset, one tissue coefficient. Only first-RR back values enter.
    x=centered(h_lag)
    y=centered(back_signal-back_geometry)
    assert np.all(np.isfinite(y)) and x@x>1e-12
    beta=(x@y)/(x@x)  # mOhm per mL of delayed whole-heart change (back lead)
    return beta, np.sqrt(np.mean((y-beta*x)**2))


def calculate(archive):
    t,h,ntrain,rr=ct_inputs()
    t1,h1=t[:ntrain],h[:ntrain]
    t2,h2=t[ntrain:],h[ntrain:]
    fields=fem_inputs()
    known=phase.table(fwd.HERE/"clock_contrasts.csv")
    grid=np.arange(200)*rr[0]/200
    hg=interpolate(t1,h1,grid)
    xb=fields[fwd.STATES[0]]["back"][0]
    for leads in fields.values(): np.testing.assert_array_equal(xb,leads["back"][0])
    keep=(grid>=t1[0]+max(LAGS)) & (hg>=xb[0]) & (hg<=xb[-1])
    train_t,train_h=grid[keep],hg[keep]
    np.testing.assert_array_equal(np.flatnonzero(keep),np.arange(113,139))
    template=[]; samples=[]; fits=[]; contrasts=[]; summary=[]
    for lag in LAGS:
        for i,tv in enumerate(t2):
            u=tv-lag
            k=max(1,np.searchsorted(t,u))
            template.append(dict(lag_ms=lag,test_pct=phase.TEST[i],ct_time_ms=tv,source_time_ms=u,
                source_before_second_R=bool(u<rr[0]),ct_left_ms=t[k-1],ct_right_ms=t[k],
                current_h_minus14_ml=h2[i],delayed_h_minus14_ml=interpolate(t,h,u)))
    for pose,beats,filtered in recordings(archive):
        actual={ch:observed(y,beats,t2-rr[0],rr[1]) for ch,y in filtered.items()}
        rear_train=observed(filtered["back"],beats,train_t,rr[0])
        for ch,z in actual.items():
            for i,j in PAIRS:
                row,=[r for r in known if (r["posture"],r["channel"],r["clock"],int(r["from_pct"]),int(r["to_pct"]))
                      ==(pose,ch,"ms_from_qrs",phase.TEST[i],phase.TEST[j])]
                np.testing.assert_allclose(z[j]-z[i],float(row["delta_mohm"]),rtol=0,atol=1e-8)
        for name in (pose+"_ref",pose+"_h1p5"):
            curves=fields[name]
            geometry={ch:interpolate(x,y,h2) for ch,(x,y,_) in curves.items()}
            assert np.isfinite(geometry["arm"]).all() and np.array_equal(np.isfinite(geometry["back"]),[False,True,True])
            back_geom=interpolate(*curves["back"][:2],train_h)
            for tv,hv,obs,geom in zip(train_t,train_h,rear_train,back_geom):
                samples.append(dict(set_id=name,ct_rr=1,t_ms_after_R=tv,h_minus14_ml=hv,
                    observed_back_mohm=obs,geometry_back_mohm=geom,
                    **{f"h_lag{lag}_ml":interpolate(t1,h1,tv-lag) for lag in LAGS}))
            for mode,idx in MODES.items():
                ja,jb=(float(sum(curves[ch][2][idx])) for ch in ("arm","back"))
                zero={}
                for lag in LAGS:
                    old=interpolate(t1,h1,train_t-lag)
                    delayed=interpolate(t,h,t2-lag)
                    assert np.isfinite(delayed).all() and np.isfinite(old).all()
                    beta,rmse=calibrate(old,rear_train,back_geom)
                    if lag==0:
                        beta0=beta
                        np.testing.assert_array_equal(delayed,h2)
                    key=dict(set_id=name,mode=mode,lag_ms=lag)
                    fits.append(dict(**key,n_beats=len(beats),n_grid=len(old),train_from_ms=train_t[0],
                        train_to_ms=train_t[-1],template_span_ml=np.ptp(old),template_sd_ml=np.std(old),
                        back_beta_mohm_per_ml=beta,dlnrho_per_ml=beta/(1000*jb),j_arm_ohm=ja,j_back_ohm=jb,
                        calibration_rmse_mohm=rmse,train_dlnrho_span=abs(beta)*np.ptp(old)/(1000*abs(jb))))
                    for ch in ("arm","back"):
                        gain=ja/jb if ch=="arm" else 1.
                        adjacent=[]; fixed_adj=[]
                        for i,j in PAIRS:
                            obs=actual[ch][j]-actual[ch][i]
                            geom=fwd.finite_difference(geometry[ch][i],geometry[ch][j])
                            u=delayed[j]-delayed[i]
                            tissue=gain*beta*u
                            pred=geom+tissue if geom is not None else None
                            fixed=geom+gain*beta0*u if geom is not None else None
                            def residual(model): return obs-model if model is not None else None
                            if lag==0: zero[ch,i,j]=pred
                            p0=zero[ch,i,j]
                            sign_ok=np.sign(pred)==np.sign(obs) if pred is not None else None
                            if j==i+1 and pred is not None:
                                adjacent.append((int(sign_ok),residual(pred),residual(p0)))
                                fixed_adj.append((int(np.sign(fixed)==np.sign(obs)),residual(fixed)))
                            contrasts.append(dict(**key,channel=ch,from_pct=phase.TEST[i],to_pct=phase.TEST[j],
                                observed_mohm=obs,geometry_mohm=geom,delayed_delta_h_ml=u,
                                delta_dlnrho=beta*u/(1000*jb),tissue_mohm=tissue,
                                predicted_mohm=pred,residual_mohm=residual(pred),direction_match=sign_ok,
                                zero_predicted_mohm=p0,change_predicted_vs_zero_mohm=pred-p0 if pred is not None else None,
                                change_abs_error_vs_zero_mohm=abs(residual(pred))-abs(residual(p0)) if pred is not None else None,
                                fixed_beta0_predicted_mohm=fixed,fixed_beta0_residual_mohm=residual(fixed)))
                        ok,errors,e0=np.asarray(adjacent).T
                        rmse_adj=np.sqrt(np.mean(errors**2))
                        summary.append(dict(**key,channel=ch,n_adjacent_available=len(ok),n_correct=int(sum(ok)),
                            adjacent_rmse_mohm=rmse_adj,change_rmse_vs_zero_mohm=rmse_adj-np.sqrt(np.mean(e0**2)),
                            fixed_beta0_n_correct=sum(x[0] for x in fixed_adj),
                            fixed_beta0_adjacent_rmse_mohm=np.sqrt(np.mean([x[1]**2 for x in fixed_adj]))))
    assert len(contrasts)==4*2*7*2*3 and len(samples)==4*len(train_t)
    # Inject a known signed rear response and DC. The recovered coefficient,
    # and zero coefficient when only geometry is present, must hold at each lag.
    for lag in LAGS:
        old=interpolate(t1,h1,train_t-lag)
        geom=interpolate(*fields["lying_ref"]["back"][:2],train_h)
        for beta in (0.,-0.18):
            recovered,error=calibrate(old,geom+37.+beta*old,geom)
            np.testing.assert_allclose([recovered,error],[beta,0.],rtol=0,atol=1e-12)
    assert np.isnan(interpolate(t,h,[t[0]-1,t[-1]+1])).all()
    return {"template":template,"training":samples,"calibration":fits,"contrasts":contrasts,"summary":summary}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",required=True,type=Path,help="Original Scorp_19_11_26.zip")
    cli.add_argument("--check",action="store_true")
    opts=cli.parse_args()
    for name,rows in calculate(opts.archive).items():
        fwd.export("tissue_delay_"+name+".csv",rows,opts.check)
        print(name,len(rows))
