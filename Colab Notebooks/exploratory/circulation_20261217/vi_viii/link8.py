"""КО3.5. Изменение свойств трёх областей и условные наблюдения. Без решения поля."""
import numpy as np
from waves.pulse_inverse import SOURCES, Layout, Beat, Timing, fit, rms
from waves.experiment import OPERATOR
from coupling import HERE, pd, couple, laws
from design import save

def signals():
    table, pulse=couple(pd.read_csv(HERE/"flow/demo.csv"))
    assert tuple(SOURCES)==("lung","soft","fat")
    t=pulse.time_s.to_numpy()
    assert len(t)==1601 and np.allclose(t,np.arange(1601)*.0005,rtol=0,atol=1.e-12)
    out={}
    for law in laws.LAWS:
        for reg in SOURCES:
            r=table[(table.law==law)&(table.region==reg)&(table.outside==0)]
            if len(r)!=1 or (reg=="lung" and r.base_rho.iloc[0]!=11.):
                raise ValueError("unverified mixture")
        # По 80 отсчётов. Положительное направление при снижении ρ.
        v=-1000.*pulse[[f"{name}_{law}_dln_R" for name in SOURCES]].to_numpy()[:-1:20]
        out[law]=v-v.mean(0)
    return t[-1],out

def evaluate(signals,period,name,law,lag=0.,common=False,drop=None):
    v=signals[law].copy()
    observed=OPERATOR @ signals["fricke"].T
    if common:
        v[:,2]=v[:,1]*np.ptp(v[:,2])/np.ptp(v[:,1])
    op=OPERATOR.copy()
    if drop is not None:
        op[:,drop]=0.
    layout=Layout(period,0.,len(v),op,v-v.min(0))
    case=Beat("synthetic","one",1,layout,observed)
    timing=Timing((0.,0.,lag),1.)
    visible=case.channels([0,1])
    hidden=case.channels([2])
    amp=np.ptp(v,axis=0)
    result=fit(visible,[timing],upper=(100.,100.,100.)).best
    def direct(b):
        return rms(b.layout.design(timing)@amp-b.pulse())
    if np.min(result.amplitudes)<-1.e-12:raise ArithmeticError('negative amplitude')
    a=np.maximum(result.amplitudes,0.)  # округление у нулевой границы только при выводе
    return dict(case=name,prior_visible=direct(visible),prior_hidden=direct(hidden),
                fitted_visible=result.error,fitted_hidden=result.error_on(hidden),
                rank=result.rank,initial_lung=amp[0],initial_soft=amp[1],initial_fat=amp[2],
                fitted_lung=a[0] if drop!=0 else "",fitted_soft=a[1] if drop!=1 else "",
                fitted_fat=a[2] if drop!=2 else "",unit="1000_dln",status="synthetic_only")

def report():
    period,s=signals()
    r=[evaluate(s,period,k,k) for k in laws.LAWS]
    target,=[v for v in r if v["case"]=="fricke"]
    for k in ("prior_visible","prior_hidden","fitted_visible","fitted_hidden"):
        if target[k]>1.e-9:raise ArithmeticError("exact observation")
    r.extend([evaluate(s,period,"common","fricke",common=True),
              evaluate(s,period,"fat_10ms","fricke",lag=.01)])
    for i,reg in enumerate(SOURCES):
        r.append(evaluate(s,period,"omit_"+reg,"fricke",drop=i))
    return r

if __name__=="__main__":
    result=report()
    save("link.csv",result)
    for x in result:
        print(x["case"],*(f"{x[k]:.6g}" for k in ("prior_visible","prior_hidden",
              "fitted_visible","fitted_hidden","rank")))
