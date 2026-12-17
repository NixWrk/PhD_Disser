"""Didactic linear test only. No subject waveform, estimated tissue property or new FEM."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from itertools import combinations
ROOT=Path(__file__).resolve().parent
T=80
COEFF=np.array([.6,.7,.5,.4])
COLS=["V","z","S","F"]
QUANTITY=np.array([6,.5,-.001,-.001])
DELAY=(0,0,8,16)

def wave(delays):
    t=(np.arange(T)[:,None]-np.array(delays)[None,:])/T
    return (1-np.cos(2*np.pi*t))/2

def design(B,delays,idx):
    # The per-channel mean is unknown in a pulse measurement.
    q=wave(delays)
    q-=q.mean(axis=0)
    return (B[list(idx),None,:]*q[None,:,:]).reshape(-1,len(COLS))

def score(B,idx,true,fitted):
    X=design(B,fitted,idx)
    hidden=sorted(set(range(3))-set(idx))
    y=design(B,true,idx)@COEFF
    # Normalize by sqrt(N) so that noise is in mOhm RMS irrespective of channel count.
    u,s,vt=np.linalg.svd(X/np.sqrt(len(X)),full_matrices=False)
    rank=int(np.linalg.matrix_rank(X))
    a=np.linalg.lstsq(X,y,rcond=None)[0]
    def rms(v):return float(np.sqrt(np.mean(v**2)))
    fit=rms(X@a-y)
    test=rms(design(B,fitted,hidden)@a-design(B,true,hidden)@COEFF) if hidden else np.nan
    bounds=lsq_linear(X,y,bounds=(-1,1),method="bvls",tol=1.e-12)
    if not bounds.success:raise ArithmeticError("bounded fit")
    b=bounds.x
    bounded=rms(X@b-y)
    if bounded+1.e-8<fit:raise ArithmeticError("nesting")
    heldout=rms(design(B,fitted,hidden)@b-design(B,true,hidden)@COEFF) if hidden else np.nan
    amp=np.nan
    if rank==4:
        amp=.01/s[-1]
        delta=np.linalg.lstsq(X,.01*np.sqrt(len(X))*u[:,-1],rcond=None)[0]
        if not np.isclose(np.linalg.norm(delta),amp,rtol=1.e-6):raise ArithmeticError("gain")
    else:
        probe=COEFF+.15*vt[-1]
        assert max(abs(X@probe-X@COEFF))<1.e-10 and np.max(np.abs(probe))<1
    return dict(rank=rank,min_singular_rms=s[-1],error_norm_at_001=amp,
            bounded_rms=bounded,bounded_hidden=heldout,
            bounded_edge=int(np.any(abs(b)>1-1.e-8)),
            bounded_V_error_ml=(b[0]-COEFF[0])*QUANTITY[0] if rank==4 else np.nan,
            training_rms=fit,hidden_rms=test,amplitude_error=np.linalg.norm(a-COEFF),
            outside=int((abs(a)>1+1.e-8).any()),V_error_ml=(a[0]-COEFF[0])*QUANTITY[0] if rank==4 else np.nan)

def run():
    data=pd.read_csv(ROOT/"sensitivity.csv")
    data=data[(data.grid==2)&(data.policy=="nearest")]
    results=[]
    for rr in (1,2):
        for size in (100,200):
            leads=["A","T4","R"+str(size)]
            setup="U1_"+"_".join(leads)
            sub=data[(data.rr==rr)&(data.setup==setup)].pivot(index="lead",columns="term",values="slope")
            B=sub.loc[leads,COLS].to_numpy()*QUANTITY
            for n in (1,2,3):
                for idx in combinations(range(3),n):
                    for tag,truth,fitted in [
                        ("common",[0]*4,[0]*4),
                        ("known",DELAY,DELAY),
                        ("one_tick",DELAY,(0,0,9,16)),
                        ("swapped",DELAY,(0,0,16,8))]:
                        row=score(B,idx,truth,fitted)
                        if tag=="common":assert row["rank"]<=len(idx)
                        if tag=="known" and row["rank"]==4:
                            assert row["amplitude_error"]<1.e-9 and row["training_rms"]<1.e-9
                        results.append(dict(rr=rr,setup=setup,observed="+".join(leads[i] for i in idx),
                                            count=n,lags=tag,**row))
    out=pd.DataFrame(results)
    out.to_csv(ROOT/"timing_demo.csv",index=False,float_format="%.11g",lineterminator="\n")
    print(out.groupby(["count","lags"]).agg(n=("rank","size"),rank_lo=("rank","min"),
          rank_hi=("rank","max"),out=("outside","sum"),V_max=("V_error_ml",lambda x:x.abs().max())).round(4))
    return out
if __name__=="__main__":
    run()
