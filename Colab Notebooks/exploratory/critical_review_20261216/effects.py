"""Descriptive comparisons, scale checks and a local identifiability test."""
from collections import defaultdict
import numpy as np
from recover import ES,SRC,REFERENCE,rows,save,require
from check_tables import passed

def effects(setups,scenarios,data):
    comparisons=[]
    shifts=[]
    for base in setups:
        ref=data[base,REFERENCE]
        leads=base.split("_")[1:]
        names=[s for s in scenarios if s!=REFERENCE]
        diff=np.array([data[base,s]-ref for s in names])
        for i,k in enumerate(leads):
            z=diff[:,i,0,-1]
            step=diff[:,i,2,-1]
            target=ref[i,2,-1]
            full=ref[i,0,-1]
            j=ref[i,3:,-1]
            rates=np.abs(step/target)*100
            def delta(name):return data[base,name][i,0,-1]-full
            core,layer,both=map(delta,["reference_core","reference_layer10","reference_both"])
            sc={k:delta(k+"_soft") for k in sorted({s.split("_")[0] for s in names if s.endswith("_soft")})}
            shifts.append(dict(setup=base,lead=k,Z_ohm=full,heart_mohm=target,J_arms=sum(j[:3]),J_joint=j[3],
                J_rest_soft=j[4],J_lung=j[5],J_fat=j[8],J_heart=j[7],min_ohm=min(z),max_ohm=max(z),
                max_abs_variant=names[np.argmax(abs(z))],heart_max_abs_mohm=max(abs(step)),
                heart_max_pct=max(rates),heart_max_variant=names[np.argmax(rates)],
                heart_pass_count=sum(passed(*row[i,2,1:]) for row in diff),
                mix=delta("reference_mixed10"),core=core,layer=layer,both=both,interaction=both-core-layer,
                layer_minus_mix=layer-delta("reference_mixed10"),**sc))
        if len(leads)!=2:continue
        for key,col,normalized in [("Z_ohm",0,False),("dH_mohm",2,False),("dH_relative",2,True)]:
            v=abs(diff[:,:,col,:])
            if normalized:
                v=v/abs(ref[:,col,:])
            gap=v[:,0,:]-v[:,1,:]
            counts=defaultdict(int)
            for i,g in enumerate(gap):
                ok=passed(*g[1:]) and all(passed(*diff[i,j,col,1:]) for j in range(2))
                require(all(passed(*ref[j,2,1:]) for j in range(2)))
                if ok:counts[leads[int(g[3]>0)]]+=1
                else:counts["uncertain"]+=1
            comparisons.append(dict(setup=base,metric=key,first=leads[0],second=leads[1],
                        first_smaller=counts[leads[0]],second_smaller=counts[leads[1]],uncertain=counts["uncertain"],
                        first_peak=max(v[:,0,-1]),second_peak=max(v[:,1,-1])))
    save("channels.csv",shifts)
    save("comparisons.csv",comparisons)
    for x in comparisons:
        if x["metric"]=="dH_relative":continue
        metric="Z_ohm" if x["metric"]=="Z_ohm" else "heart_step_mohm"
        existing=[r for r in rows(SRC[2]/"analysis/within.csv") if r["base"]==x["setup"] and r["metric"]==metric]
        require(len(existing)==29 and all(sum(r["smaller_L2"]==x[k] for r in existing)==x[k+"_smaller"]
                     for k in ("first","second")),x["setup"]+" "+metric)

def records():
    # Keep one observed pair within its single recording. Never pool sessions.
    q={(r["record"],r["channel"]):r for r in rows(ES/"holdout/quality.csv")}
    back={(r["participant"],r["posture"],r["size_mm"]):r for r in
          rows(ES.parent/"back_measurement_20261123/pulse_levels_20261119.csv")
          if r["window"]=="inspiration_candidate" and r["pair"]=="back_arm"}
    for r in rows(ES/"sessions/pairs.csv"):
        key=r["record"]
        if key in ("013","014") and r["date"]=="2026-10-05":
            obs=[q[key,str(i)] for i in [1,2]]
            require(r["participant"]=="U2" and r["bei1"]=="arms" and r["bei2"]=="teps"+key[-1]
                    and all(x["n"]==r["cycles"] for x in obs))
            yield r,"U2_A_T"+key[-1],[float(x["base_ohm"]) for x in obs]
        elif key in ("back_arm_100","back_arm_200") and r["date"]=="2026-11-19":
            size=key[-3:]
            obs=back[r["participant"],r["posture"],size]
            require(obs["common_cycles"]==r["cycles"] and r["bei2"]=="arms" and r["bei1"]=="right"+size
                    and all(float(obs[k])==float(r[k]) for k in ("start_s","stop_s")))
            yield r,r["participant"]+"_A_R"+size,[float(obs["ch2_median_Z_ohm"]),float(obs["ch1_median_Z_ohm"])]

def scale(x):
    # For q = model/observed > 0, minimize max |t*q - 1| over one common scale t.
    require(np.min(x)>0)
    return (np.max(x,axis=1)-np.min(x,axis=1))/(np.max(x,axis=1)+np.min(x,axis=1))

def baselines(scenarios,data):
    report=[]
    for r,base,obs in records():
        x=np.array([data[base,s][:,0,-1] for s in scenarios])
        q=x/np.asarray(obs)
        bound=scale(q)
        require(np.allclose(bound,abs(q[:,0]-q[:,1])/q.sum(axis=1),rtol=0,atol=1.e-14))
        require(np.allclose(bound,abs(2*q/q.sum(axis=1,keepdims=True)-1).max(axis=1),rtol=0,atol=1.e-14))
        ref=x[scenarios.index(REFERENCE)]
        per_grid=np.array([min(scale(np.array([data[base,s][:,0,u] for s in scenarios])/obs)) for u in (1,2,3)])
        report.append(dict(setup=base,date=r["date"],trial=r["record"],position=r["posture"],
            start_s=r["start_s"],stop_s=r["stop_s"],cycles=r["cycles"],pulse=r["pulse"],flags=r["flags"],
            A_observed=obs[0],A_ref=ref[0],A_min=min(x[:,0]),A_max=max(x[:,0]),
            other_observed=obs[1],other_ref=ref[1],other_min=min(x[:,1]),other_max=max(x[:,1]),
            delta_A_best_ohm=min(abs(x[:,0]-obs[0])),delta_other_best_ohm=min(abs(x[:,1]-obs[1])),
            unscaled_minimax_pct=100*min(abs(q-1).max(axis=1)),common_scale_minimax_pct=100*min(bound),
            scale_minimizer=scenarios[np.argmin(bound)],lower_across_L1_L2_pct=100*min(per_grid),
            A_max_coverage_pct=100*max(0,1.0-min(abs(x[:,0]-obs[0]))/abs(ref[0]-obs[0]))))
    require(len(report)==10 and len(set((x["setup"],x["date"],x["position"]) for x in report))==10)
    save("observed.csv",report)

def nuisance(j):
    # One shared relative change for all soft parts, a second for all fat, a third for lung.
    return np.column_stack((j[:,:5].sum(axis=1),j[:,8]+(j[:,10] if j.shape[1]==11 else 0),j[:,5]))

def alias(j,cols):
    mat=nuisance(j)[:,list(cols)]
    target=-j[:,7]
    s=np.linalg.svd(mat,compute_uv=False)
    require(s[-1]>s[0]*1.e-11,"numerically dependent nuisance directions")
    x=np.linalg.solve(mat,target)
    verify=np.linalg.lstsq(mat,target,rcond=None)[0]
    require(np.allclose(verify,x,rtol=1.e-8,atol=1.e-10))
    error=max(abs(mat@x-target))
    require(error<1.e-9)
    return mat,s[-1],s[0]/s[-1],x,error

def ambiguity(setups,scenarios,data,first):
    out=[]
    def test(b,sc,cols,levels):
        cases=[alias(j,cols) for j in levels]
        a,s,k,x,e=cases[-1]
        extra=["","",""]
        for i,y in zip(cols,x,strict=True):extra[i]=y
        drift=max((np.linalg.norm(cases[i][0]-cases[j][0],ord=2) for i,j in [(0,1),(1,2),(0,2)]),default=0) if len(cases)>1 else None
        out.append(dict(setup=b,scenario=sc,level="L0" if drift is None else "L2",
              channels=len(x),soft_x1000=extra[0],fat_x1000=extra[1],lung_x1000=extra[2],
              sigma_min_ohm=s,condition=k,max_norm_drift_ohm=drift,below_sigma="" if drift is None else int(drift<s),
              residual_mohm=e,max_abs_x1000=max(abs(x))))
    for b in setups:
        if len(b.split("_"))!=3:continue
        for sc in scenarios:
            test(b,sc,(0,1),[data[b,sc][:,3:,i] for i in (1,2,3)])
    for (b,sc,l,v,m),(_,j) in first.items():
        if m=="base" and len(j)==3:test(b,sc,(0,1,2),[j])
    require(len(out)==428)
    save("ambiguity.csv",out)
