"""Further descriptive stress tests. No shot-to-shot pooling or new field solution."""
from itertools import product
import numpy as np
from scipy.optimize import nnls
from recover import SC, ES, SK, SRC, REFERENCE, require, save, rows
from effects import records, nuisance, scale
from check_tables import passed

def signed_test(m,t):
    # Equal ohm weights. All components of m and t are positive in these finite cases.
    # Mimic a *decrease* in heart rho by nonpositive changes elsewhere.
    require((m>0).all() and (t>0).all())
    _,dist=nnls(m,t)
    slopes=m[1]/m[0]
    ratio=t[1]/t[0]
    if min(slopes)<=ratio<=max(slopes):
        analytic=0.
    else:
        analytic=min(abs(t[1]-p*t[0])/np.hypot(1,p) for p in slopes)
    require(abs(analytic-dist)<1e-10,"cone distance")
    return analytic

def conditions(setups,scenarios,data):
    results=[]
    for base in setups:
        if len(base.split("_"))!=3:continue
        samples=[]
        for sc in scenarios:
            x=data[base,sc]
            for i in [1,2,3]:
                j=x[:,3:,i]
                n=nuisance(j)
                t=j[:,7]
                dist=signed_test(n,t)
                # Same sign for three tissues versus either sign with fixed fat or linked soft/fat.
                checks=[]
                for soft in (n[:,0],n[:,0]+n[:,1]):
                    m=np.column_stack((soft,n[:,2]))
                    co=np.linalg.solve(m,-t)
                    require(max(abs(m@co+t))<1e-9)
                    checks.extend((np.linalg.cond(m),max(abs(co))))
                samples.append((sc,i,dist,dist/np.linalg.norm(t),*checks))
        selected=[x for x in samples if x[1]==3]
        ref,=[x for x in selected if x[0]==REFERENCE]
        results.append(dict(setup=base,ref_dist_mohm=ref[2],ref_frac=ref[3],
               min_L2_mohm=min(x[2] for x in selected),max_L2_mohm=max(x[2] for x in selected),
               min_three_states=min(x[2] for x in samples),max_three_states=max(x[2] for x in samples),
               max_cond_fat_fixed=max(x[4] for x in selected),max_step_fat_fixed=max(x[5] for x in selected),
               max_cond_linked=max(x[6] for x in selected),max_step_linked=max(x[7] for x in selected)))
    save("conditions.csv",results)

def channels(scens,data):
    # One constant gain tested across two successive acquisitions on the same input.
    trials=sorted((r["record"],b,obs) for r,b,obs in records() if r["date"]=="2026-10-05")
    require([a[0] for a in trials]==["013","014"])
    rows_out=[]
    for i,channel in enumerate(["BEI1","BEI2"]):
        q=[np.array([data[b,sc][i,0,-1] for sc in scens])/obs[i] for _,b,obs in trials]
        err=scale(np.array(list(product(*q))))
        lo=max(min(x) for x in q)
        hi=min(max(x) for x in q)
        require(lo>hi and abs(min(err)-(lo-hi)/(lo+hi))<1.e-12)
        rows_out.append(dict(channel=channel,trial013_min=min(q[0]),trial013_max=max(q[0]),
                    trial014_min=min(q[1]),trial014_max=max(q[1]),minimax_pct=min(err)*100))
    save("gain.csv",rows_out)

def signs(setups,scens,data):
    table=[]
    for b in ("U2_T3_T4","U1_A_T4","U2_A_T4"):
        h0=data[b,REFERENCE][:,2]
        for s in scens:
            if s==REFERENCE:continue
            dh=data[b,s][:,2]-h0
            raw=abs(dh)
            rel=abs(dh/h0)
            def smaller(x):
                d=x[0]-x[1]
                if not passed(*d[1:]) or not all(passed(*row[1:]) for row in dh):return "unresolved"
                return b.split("_")[1+int(d[3]>0)]
            gap=rel[0]-rel[1]
            table.append(dict(setup=b,scenario=s,abs_1_mohm=raw[0,3],abs_2_mohm=raw[1,3],smaller_abs=smaller(raw),
                       relative_1_pct=rel[0,3]*100,relative_2_pct=rel[1,3]*100,smaller_relative=smaller(rel),
                       gap_L1=gap[1],gap_L2_inherit=gap[2],gap_L2=gap[3]))
    save("order.csv",table)

def history():
    k=[r for r in rows(SK/"intervals/kr1.csv") if r["keep"]=="TB"]
    require(len(k)==40 and sum(int(r["refused"]) for r in k)==9 and sum(int(r["inside"]) for r in k)==16)
    old=[r for r in rows(SK/"coverage/summary.csv") if r["shape"]=="native" and r["mode"]=="move"]
    require({(int(r["rr"]),int(r["n"]),int(r["full"])) for r in old}=={(1,8,8),(2,2,2)})
    signs=[r for r in rows(SK/"run/nonlinear.csv") if r["case"] in ("pairvm","pairvp")]
    require(len(signs)==2 and len({(r["yT"],r["yB"]) for r in signs})==1 and
            max(float(r["max_error"]) for r in signs)<.002 and
            max(float(r["g_ml"]) for r in signs)-min(float(r["g_ml"]) for r in signs)>14.98)
    legacy=[float(r["FEM_max_pct"]) for r in rows(SC/"second.csv") if r["scenario"]=="second"]
    require(len(legacy)==4 and round(min(legacy),1)==32.0 and round(max(legacy),1)==44.3)
    records=list(rows(ES/"sessions/pairs.csv"))
    require(len(records)==31)
    for r in records:
        require("arms" in (r["bei1"],r["bei2"]) or ("right" in r["bei1"] and "left" in r["bei2"]))
    scalar=list(rows(ES/"paired/scalar_limit.csv"))
    require(len(scalar)==6 and sum(int(r["n"]) for r in scalar)==79)
    require(sum((float(r["min_mohm"])**2 for r in scalar))>0)
    for r in scalar:
        a,b,c=map(float,(r["lung_mohm"],r["min_mohm"],r["gain_component_mohm"]))
        require(abs(a*a-b*b-c*c)<1.e-5 and b<=a)
