"""Cardiac sensitivities of existing configurations. Does not launch any field solver."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
HOME=Path(__file__).resolve().parent
REVIEW=HOME.parent/"critical_review_20261217"
sys.path.insert(0,str(REVIEW))
from source import inverse_root, read, verify, check

COLUMNS=["V","x","y","z","rx","ry","rz","D","H","S","F","A","J","L"]
STEP=[6,.5,.5,.5,.01,.01,.01,.01,-.001,-.001,-.001,-.001,-.001,.001]
UNITS=["ml","mm","mm","mm","rad","rad","rad","1"]+["dlnrho"]*6
def table():
    inv=inverse_root()
    groups=read(inv/"complete.json")["groups"]
    df=pd.read_csv(inv/"stencils.csv")
    idx=df.set_index(["setup","rr","level","policy","lead","column"])
    check(idx.index.is_unique and len(idx)==1280,"stencil coverage")
    audit=[]
    for name,g in groups.items():
        rr,level,policy,scenario=name.split("_",3)
        if scenario!="archive":continue
        lab=(int(rr),int(level),policy)
        d=read(verify(inv/name/"protocol.json",g["protocol.json"]))
        check(d["rr"]==int(rr) and d["y_unit"]=="mOhm" and d["frequency_hz"]==100000,"axis")
        for setup,one in d["setups"].items():
            for lead,ch in one["channels"].items():
                for j,(col,step,unit) in enumerate(zip(COLUMNS,STEP,UNITS,strict=True)):
                    check(d["units"][col]==unit and d["box"][col][0]<=step<=d["box"][col][1],"units")
                    val=ch["J"][col]
                    short=dict(setup=setup,rr=lab[0],grid=lab[1],policy=policy,lead=lead,
                        term=col,unit=unit,step=step,slope=val,tangent_mohm=step*val)
                    if j<8:
                        old=idx.loc[(setup,*lab,lead,col)]
                        check(abs(old.step-step)<1.e-12 and np.isclose(old.small,val,atol=1.e-8,rtol=1.e-9),"step check")
                        short.update(slope_x2=old.large,flip_step=int(old.opposite))
                    else:
                        tissue={"H":"heart","S":"soft_background","L":"lung","F":"fat"}.get(col)
                        if tissue:
                            rho=d["rho"][tissue]
                            short.update(rho_ohm_m=rho,slope_per_ohm_m=val/rho)
                    audit.append(short)
    a=pd.DataFrame(audit)
    check(len(a)==2240 and np.isfinite(a.slope).all(),"cardiac table")
    return a
def export():
    a=table()
    a.to_csv(HOME/"sensitivity.csv",index=False,float_format="%.11g",lineterminator="\n")
    # Primary analysis: each configuration with only its own four contacts.
    single=a[(a["grid"]==2)&(a.policy=="nearest")&(a.setup=="U1_"+a.lead)]
    cols=["lead","term","unit","step"]
    first,second=(single[single.rr==i][cols+["slope","tangent_mohm","flip_step"]] for i in [1,2])
    pair=first.merge(second,on=cols,suffixes=("_1","_2"),validate="one_to_one")
    pair["flip_anchor"]=(pair.slope_1*pair.slope_2<0).astype(int)
    check(len(pair)==56,"paired anchors")
    pair.to_csv(HOME/"anchors.csv",index=False,float_format="%.11g",lineterminator="\n")
    print(pair.groupby("lead").flip_anchor.sum())
    print(single.pivot(index=["lead","rr"],columns="term",values="slope")[COLUMNS[:9]].round(5).to_string())
    return a
if __name__=="__main__":
    export()
