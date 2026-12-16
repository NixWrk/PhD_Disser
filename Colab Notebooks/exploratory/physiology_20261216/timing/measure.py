"""Время от автоматической метки QRS, размах и повторяемость двух отведений."""
from recordings import (OUT, HERE, V, ES, SC, nov, oct5, october, november, BANDS,
                        check, write, dump, sha, table, filter_bei)
import platform
import numpy as np
import scipy


def one_match(t, peaks, limit=80):
    q = peaks[abs(peaks-t)<=limit]
    return int(q[0]) if len(q)==1 else None


def timing(d, events):
    ref = d["ref"]
    check(len(ref)>1 and np.all(np.diff(ref)>0), "ambiguous reference")
    adjacent = set(zip(ref[:-1], ref[1:]))
    a,b = d["bounds"]
    check(all((s,t) in adjacent and a<=s<t<=b and 450<=t-s<=1800 for s,t in d["pairs"]),
          "missing or joined cycle")
    check(all(p[1]<=q[0] for p,q in zip(d["pairs"],d["pairs"][1:])), "overlap")
    markers = sorted(set(np.ravel(d["pairs"]).astype(int)))
    second = {}
    for t in markers:
        last = d["ecg"][t-80:t+81]
        check(len(last)==161 and np.isfinite(last).all(), "ECG gap")
        other = one_match(t,d["other"])
        alt = one_match(t,d["alt"])
        if other is not None:
            second[t] = other
        events.append(dict(sample=t, polarity=int(np.sign(last[80]-np.median(last))),
                            second_ms=None if other is None else other-t,
                            notch50_ms=None if alt is None else alt-t))
    check(len(set(second.values()))==len(second), "second-channel match reused")
    return second


def metrics(segment):
    check(len(segment)>1 and np.isfinite(segment).all() and np.ptp(segment)>1e-9, "bad BEI")
    low,high = int(np.argmin(segment)), int(np.argmax(segment))
    return dict(rr_ms=len(segment)-1, ptp_mohm=np.ptp(segment), tmin_ms=low, tmax_ms=high,
                min_mohm=segment[low]-segment[0], max_mohm=segment[high]-segment[0],
                edge=int(low in (0,len(segment)-1) or high in (0,len(segment)-1)))


def phase(z, pairs):
    # 0, 0.5, ..., 100 % между действительными граничными метками.
    return np.stack([np.interp(np.linspace(s,t,201),np.arange(s,t+1),z[s:t+1]) for s,t in pairs])


def features(z,pairs):
    return [metrics(z[s:t+1]) for s,t in pairs]


def quant(values):
    return np.percentile(values,[25,50,75])


def summaries(vals, name):
    return {f"{name}_{suffix}":v for suffix,v in zip(("q25","med","q75"),quant(vals))}


def correlation(y, ref):
    check(min(np.ptp(y),np.ptp(ref))>1e-9, "flat template")
    return np.corrcoef(y,ref)[0,1]


def repeat(waves):
    # При сравнении цикла с остальными исключаем его из медианного шаблона.
    waves = waves - waves.mean(axis=1,keepdims=True)
    ref = np.stack([np.median(np.delete(waves,i,axis=0),axis=0) for i in range(len(waves))])
    return np.array([correlation(y,r) for y,r in zip(waves,ref)]), np.sqrt(np.mean((waves-ref)**2,axis=1))


def delta(waves,start,stop):
    check(0<=start<stop<=100 and waves.shape[1]==201, "phase contract")
    return waves[:,2*stop]-waves[:,2*start]


def leave_one_out(v):
    return np.array([np.median(np.delete(v,i)) for i in range(len(v))])


def transitions(waves, alt, keys, row, detail, cases):
    for rr,start,stop in keys:
        v = delta(waves["main"],start,stop)
        resid = abs(v-np.median(v))
        loo = abs(v-leave_one_out(v))
        filt = [abs(delta(w,start,stop)-v) for tag,w in waves.items() if tag!="main"]
        indices,second = alt
        drift = abs(delta(second,start,stop)-v[indices]) if len(indices) else None
        info = dict(**row,rr=rr,start_pct=start,stop_pct=stop)
        detail.append(dict(**info,n=len(v),**summaries(v,"delta_mohm"),
                    mad_mohm=np.median(resid),p90_abs_mohm=np.percentile(resid,90),
                    max_abs_mohm=max(resid),loo_p90_mohm=np.percentile(loo,90),
                    loo_within_1=int(np.sum(loo<=1)),loo_within_5=int(np.sum(loo<=5)),
                    loo_within_10=int(np.sum(loo<=10)),max_filter_mohm=np.max(filt),
                    second_n=len(indices),max_second_mohm=None if drift is None else max(drift)))
        for i in range(len(v)):
            cases.append(dict(**info,beat=i+1,delta_mohm=v[i],loo_abs_mohm=loo[i],
                         max_filter_mohm=np.max(filt,axis=0)[i]))
    return detail[-len(keys):]


def compact(rows):
    return [{k:float(round(v,6)) if isinstance(v,(float,np.floating)) else v
             for k,v in r.items()} for r in rows]


def compare_prior(d,j,amplitudes,w):
    if d["november"]:
        r = d["prior"]
        q = [float(r[f"ch{j}_pulse_ptp_{key}_mohm"]) for key in ("q25","median","q75")]
        check(np.max(abs(quant(amplitudes)-q))<5.1e-7,"19.11 amplitude mismatch")
    elif j==2:
        u = w[:,:-1]
        ref = np.median(u-u.mean(axis=1,keepdims=True),axis=0)
        check(abs(np.sqrt(np.mean(ref**2))-float(d["prior"]["observed_rms_mohm"]))<1e-7,
              "05.10 wave mismatch")
        contrast = ref[40:70].mean()-ref[:10].mean()
        check(abs(contrast-float(d["prior"]["contrast_obs_mohm"]))<1e-7, "05.10 sign mismatch")


def summarize(row,d,j,second,keys,output,curves):
    pairs = d["pairs"]
    n = len(pairs)
    ident = dict(trial=row["trial"],bei=j,lead=row[f"bei{j}"])
    z = d["z"][:,j-1]
    bank = {tag:filter_bei(z,d["fs"],tag,d["november"]) for tag in BANDS}
    series = {tag:features(sig,pairs) for tag,sig in bank.items()}
    w = {tag:phase(sig,pairs) for tag,sig in bank.items()}
    y = bank["main"]
    full = series["main"]
    def arr(key,tag="main"):
        return np.array([u[key] for u in series[tag]])
    compare_prior(d,j,arr("ptp_mohm"),w["main"])
    corr, rms = repeat(w["main"][:,:-1])
    indices, other_pairs = [],[]
    for i,(s,t) in enumerate(pairs):
        if s in second and t in second and np.isfinite(y[second[s]:second[t]+1]).all():
            indices.append(i)
            other_pairs.append((second[s],second[t]))
    alt = phase(y,other_pairs) if indices else None
    detail = transitions(w,(indices,alt),keys,ident,output["transitions"],output["increments"])
    for i,((s,t),feat) in enumerate(zip(pairs,full)):
        output["cycles"].append(dict(**ident,beat=i+1,start=s,stop=t,**feat,
                          loo_r=corr[i],loo_rmse_mohm=rms[i]))
    for tag in BANDS:
        output["bands"].append(dict(**ident,band=tag,ptp_med_mohm=np.median(arr("ptp_mohm",tag)),
             tmin_med_ms=np.median(arr("tmin_ms",tag)), tmax_med_ms=np.median(arr("tmax_ms",tag)),
             **{"max_change_"+k:np.max(abs(arr(k,tag)-arr(k))) for k in ("ptp_mohm","tmin_ms","tmax_ms")}))
    adjacent = np.array([p[1]==q[0] for p,q in zip(pairs,pairs[1:])])
    diff = np.abs(np.diff(arr("ptp_mohm")))[adjacent]
    # Общая ось в мс. Все кривые заканчиваются не позднее ближайшего следующего QRS.
    time = curves["ms"]
    a = np.stack([y[s+time]-y[s] for s,t in pairs])
    check(np.isfinite(a).all(), "window extends into invalid samples")
    curves[f"bei{j}"] = a
    curves[f"phase{j}"] = w["main"] - w["main"][:,[0]]
    output["summary"].append(dict(**ident,n=n,**summaries(arr("rr_ms"),"rr_ms"),
        **summaries(arr("ptp_mohm"),"ptp_mohm"), **summaries(arr("tmin_ms"),"tmin_ms"),
        **summaries(arr("tmax_ms"),"tmax_ms"),edge_n=sum(arr("edge")),
        ptp_mad_mohm=np.median(abs(arr("ptp_mohm")-np.median(arr("ptp_mohm")))),
        adjacent_n=len(diff),adjacent_abs_med_mohm=np.median(diff) if len(diff) else None,
        loo_r_med=np.median(corr),loo_r_min=min(corr),loo_rmse_med_mohm=np.median(rms),
        filter_ptp_med_shift_mohm=max(abs(np.median(arr("ptp_mohm",tag))-np.median(arr("ptp_mohm"))) for tag in BANDS),
        filter_tmin_med_shift_ms=max(abs(np.median(arr("tmin_ms",tag))-np.median(arr("tmin_ms"))) for tag in BANDS),
        loo_p90_min_mohm=min(r["loo_p90_mohm"] for r in detail),
        loo_p90_max_mohm=max(r["loo_p90_mohm"] for r in detail)))
    return (arr("tmin_ms"), arr("tmax_ms"), arr("ptp_mohm")), {
        tag:arr("tmin_ms",tag) for tag in BANDS}


def evaluate(row,d,keys,output):
    events = []
    second = {} if not d else timing(d,events)
    n = len(d["pairs"]) if d else None
    status = "missing_window" if not d else "insufficient" if n<5 else "descriptive"
    def absdiff(k):
        return [abs(e[k]) for e in events if e[k] is not None]
    dif = absdiff("second_ms")
    notches = absdiff("notch50_ms")
    output["coverage"].append(dict(**row,full=None if not d else d["full"],used=n,status=status,
        selected=None if not d else d["j"],markers=len(events),positive=sum(e["polarity"]>0 for e in events),
        second_n=len(dif),abs_second_med_ms=np.median(dif) if dif else None,
        abs_second_max_ms=max(dif,default=None),notch50_n=len(notches),abs_notch_max_ms=max(notches,default=None)))
    output["events"] += [dict(trial=row["trial"],**e) for e in events]
    if status!="descriptive":
        return
    pairs = d["pairs"]
    ms = np.arange(-100,min(t-s for s,t in pairs)+1)
    curves = dict(ms=ms,ecg=np.stack([d["ecg"][s+ms] for s,t in pairs]))
    results = [summarize(row,d,j,second,keys,output,curves) for j in (1,2)]
    np.savez_compressed(OUT/(row["trial"]+".npz"),**curves)
    channel = dict(trial=row["trial"],first=row["bei1"],second=row["bei2"],n=n)
    for band in BANDS:
        dif = results[1][1][band]-results[0][1][band]
        output["paired_bands"].append(dict(**channel,band=band,**summaries(dif,"dtmin_ms"),
                         positive=int(sum(dif>0)),negative=int(sum(dif<0))))
    for name,v1,v2 in zip(("dtmin_ms","dtmax_ms","dptp_mohm"),results[0][0],results[1][0]):
        diff = v2-v1
        channel.update(summaries(diff,name))
        channel[name+"_positive"] = int(sum(diff>0))
        channel[name+"_negative"] = int(sum(diff<0))
    output["paired"].append(channel)


def run():
    output = {k:[] for k in ("coverage","events","cycles","summary","transitions","increments","bands",
                             "paired","paired_bands")}
    deps = [HERE/"recordings.py",HERE/"measure.py",V,SC/"scorpion_qc.py",SC/"inspect_scorpion_bin.py",
            ES/"sessions/pairs.csv", ES/"holdout/records.py", ES/"holdout/scores.csv", ES/"holdout/windows.csv",
            nov.BACK/"pulse_20261119.py",nov.BACK/"pulse_levels_20261119.csv",nov.BACK/"bin_intervals_20261119.csv",
            nov.BACK/"verify_exports_20261119.py",nov.BACK/"summarize_pulse_20261119.py",
            nov.BACK/"analyze_recordings_20261119.py",nov.BACK/"ecg_assignment_20261119.csv",nov.HERE/"signals.py"]
    audit = dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,
                 dependencies={p.name:sha(p) for p in deps})
    keys = [(int(r["rr"]),int(r["start"]),int(r["stop"])) for r in table(V)]
    check(keys==[(1,14,23),(1,23,33),(1,33,43),(1,43,53),(1,53,62),(1,62,72),(1,72,82),
                 (1,82,92),(2,1,11),(2,11,21)], "V revision")
    for get in (october,november):
        for row,d in get(audit):
            evaluate(row,d,keys,output)
    check(len(output["coverage"])==31 and len(output["summary"])==46, "coverage")
    check(len(output["cycles"])*10==len(output["increments"]), "phase grid")
    for k,rows in output.items():
        dest = HERE if k in ("coverage","summary","paired") else OUT
        write(dest/(k+".csv"),compact(rows))
    results = [OUT/(r["trial"]+".npz") for r in output["paired"]]
    results += [(HERE if k in ("coverage","summary","paired") else OUT)/(k+".csv") for k in output]
    dump(OUT/"audit.json",dict(**audit,files={p.name:sha(p) for p in results}))
    print({k:len(rows) for k,rows in output.items()})


if __name__=="__main__":
    run()
