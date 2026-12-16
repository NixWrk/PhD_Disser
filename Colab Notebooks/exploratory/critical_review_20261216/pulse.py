"""Signed one-source templates, scored only within a recording. No time alignment."""
import numpy as np
from recover import ES,REFERENCE,require,sha,read,rows,save
from effects import nuisance

def rms(u):return np.sqrt(np.mean(u**2))

def pulse(scens,data):
    p=ES.parents[1]/".notebook-runs"/ES.name/"holdout"
    a=p/"labels_v1"
    t=p/"forecast_v1/score"
    for name,h in [("arms.npz","8aca8f66cf39571c9e826178d66738e2d5b986306f260857355417473051d791"),
                   ("labels.json","630671cc690497b3db85443f1d1b25a4c0ee79b949366716c58071cf2e256d75")]:
        require(sha(a/name)==read(a/"arm_lock.json")[name]==h)
    require(sha(t/"observations.npz")==read(t/"receipt.json")["files"]["observations.npz"]==
            "57531b040eb24c8bef751d445fbdd7b09c23fd23cd67420513d6dd8a51a77de2")
    old={r["record"]:r for r in rows(ES/"paired/scalar_limit.csv")}
    prev={(r["record"],r["model"]):r for r in rows(ES/"paired/transfer.csv")}
    res=[]
    with np.load(a/"arms.npz",allow_pickle=False) as arms,np.load(t/"observations.npz",allow_pickle=False) as chest:
        for record,d in old.items():
            key=record+"_main"
            n=int(d["n"])
            require(len(read(a/"labels.json")["records"][record]["windows"]["main"]["accepted"])==n)
            x=arms[key][:,:,0]
            y=chest[key]
            require(x.shape==y.shape==(n,200))
            x,y=np.median(x,axis=0),np.median(y,axis=0)
            k=x@y/(x@x)
            opt=rms(y-k*x)
            require(abs(k-float(d["k_fit_same_trial"]))<1e-9 and abs(opt-float(d["min_mohm"]))<1e-7)
            require(abs(rms(y-x*float(d["k_lung"]))-float(d["lung_mohm"]))<1e-7)
            if record not in ("013","014"):continue
            base="U2_A_T"+record[-1]
            for source,idx in [("soft",0),("fat",1),("lung",2),("heart",3)]:
                gains=[]
                errors=[]
                for s in scens:
                    j=data[base,s][:,3:,3]
                    p1,p2=np.column_stack((nuisance(j),j[:,7]))[:,idx]
                    gain=p2/p1
                    err=rms(y-gain*x)
                    require(abs(err-np.hypot(opt,(k-gain)*rms(x)))<1.e-10,"projection")
                    gains.append(gain)
                    errors.append(err)
                i=scens.index(REFERENCE)
                res.append(dict(trial=record,cycles=n,source=source,k_ref=gains[i],k_min=min(gains),k_max=max(gains),
                         reference_rmse_mohm=errors[i],min_rmse_mohm=min(errors),max_rmse_mohm=max(errors),
                         zero_mohm=rms(y),same_trial_k=k,same_trial_floor_mohm=opt,
                         historical_rmse_mohm=prev[record,source]["rmse_mohm"]))
    save("pulse.csv",res)
