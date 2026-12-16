"""Compare only within a single recorded trial. Never estimate rho or combine traces."""
from inputs import np, require, ES, BACK, REF, table
from directions import S, F, L, H


def measured(chest, singles, refined):
    trials = table(ES/"sessions/pairs.csv")
    quality = {(r["record"],r["channel"]):r for r in table(ES/"holdout/quality.csv")}
    transfer = {(r["record"],r["model"]):r for r in table(ES/"paired/transfer.csv")}
    back = {(r["participant"],r["posture"],r["pair"],r["size_mm"]):r
            for r in table(BACK/"pulse_levels_20261119.csv") if r["window"]=="inspiration_candidate"}
    a = {g.base:g.last for g in chest}
    b = {(g.subject,g.names[0]):g.last[0] for g in singles}
    both = {g.base:g.last for g in refined if g.case==REF}
    out, slopes = [], []
    seen = set()
    for r in trials:
        p,pose,record = r["participant"],r["posture"],r["record"]
        key = p,pose,r["date"],record
        require(key not in seen, "duplicate trial")
        seen.add(key)
        ok = r["pulse"]=="candidate"
        y = dict(subject=p,date=r["date"],trial=record,posture=pose,start_s=r["start_s"],stop_s=r["stop_s"],
                 selection=r["selection"],base_status=r["base"],pulse_status=r["pulse"],cycles=r["cycles"],
                 flags=r["flags"])
        obs = pulse = rho = None
        if r["date"]=="2026-10-05":
            den,num = "A","T"+str(int(record)-10)
            require(p=="U2" and (r["bei1"],r["bei2"])==("arms","teps"+num[1:]) and ok,
                    "chest order")
            matrix = a[p+"_A_"+num]
            source,kind = "TEPS","template_RMS"
            q = [quality[record,c] for c in ("1","2")]
            require(all(x["n"]==r["cycles"] for x in q), "matched cycles")
            obs = [float(x["base_ohm"]) for x in q]
            pulse = [float(x["template_rms_mohm"]) for x in q]
            for label,j in (("soft",S),("fat",F),("lung",L),("heart",H)):
                ref = transfer[record,label]
                k = matrix[1,j]/matrix[0,j]
                require(ref["n"]==r["cycles"],"pulse sample")
                np.testing.assert_allclose([k,pulse[1],abs(k)*pulse[0]],
                    [float(ref[t]) for t in ("k","observed_rms_mohm","predicted_rms_mohm")],rtol=1e-8)
                rmse = float(ref["rmse_mohm"])
                require(abs(pulse[1]-abs(k)*pulse[0])<=rmse+1e-7, "RMS triangle")
                slopes.append(dict(subject=p,trial=record,lead=num,cycles=r["cycles"],model=label,
                                   signed_ratio=k,zero_RMSE_mOhm=pulse[1],RMSE_mOhm=rmse,
                                   over_zero=rmse/pulse[1],lag_diagnostic_ms=ref["lag_ms"]))
            rho = transfer[record,"heart"]["corr0"]
        else:
            require(r["date"]=="2026-11-19","unregistered date")
            typ,size = record.rsplit("_",1)
            require(typ in ("back_arm","bilateral") and size in ("60","100","140","200"),
                    "posterior trial")
            arms = typ=="back_arm"
            require((r["bei1"],r["bei2"])==("right"+size,"arms" if arms else "left"+size),"back order")
            den,num = ("A","R"+size) if arms else ("R"+size,"L"+size)
            # If no joint solution exists, show the limitation in every affected row.
            setup = p+"_"+den+"_"+num
            if setup in both:
                matrix,source = both[setup],"III"
            else:
                matrix,source = np.stack((b[p,den],b[p,num])),"separate_CEM"
            kind = "median_cycle_PTP"
            z = back.get((p,pose,typ,size))
            if z is None:
                require(r["base"]==r["pulse"]=="missing_window", "missing posterior window")
            else:
                require(r["cycles"]==z["common_cycles"] and all(
                    float(r[k])==float(z[k]) for k in ("start_s","stop_s")), "window mismatch")
                order = ("2","1") if arms else ("1","2")
                obs = [float(z["ch"+c+"_median_Z_ohm"]) for c in order]
                if ok:
                    require(int(r["cycles"])>=5,"too few cycles")
                    pulse = [float(z["ch"+c+"_pulse_ptp_median_mohm"]) for c in order]
                    rho = z["paired_waveform_r"]
        z_ratio = matrix[1,0]/matrix[0,0]
        h_ratio = matrix[1,H]/matrix[0,H]
        measured_Z = obs[1]/obs[0] if obs else None
        measured_pulse = pulse[1]/pulse[0] if pulse else None
        require((pulse is not None)==ok,"unjustified pulse")
        out.append(dict(y,ratio=num+"/"+den,model=source,metric=kind,
                        Z_observed=measured_Z,Z_model=z_ratio,
                        Z_model_over_observed=z_ratio/measured_Z if obs else None,
                        pulse_observed=measured_pulse,pulse_heart_only=h_ratio if ok else None,
                        heart_over_observed=h_ratio/measured_pulse if ok else None,
                        normalized_heart_over_observed=(h_ratio/z_ratio)/(measured_pulse/measured_Z) if ok else None,
                        waveform_r=rho))
    require(len(seen)==31 and len(back)==23 and len(slopes)==24, "trial coverage")
    return out, slopes
