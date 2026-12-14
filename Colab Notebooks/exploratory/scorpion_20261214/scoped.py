"""Bounded comparisons of designs and diagnostic linear combinations. No wave fitting."""
import argparse
from itertools import combinations
import numpy as np
from sensitivity import sensitivity as sens
from absolute import PEOPLE, POSES, FITS, classify, require, digest, HERE, sha
from evaluate import export, validate
from refine import updated, plan, collect

T = ("soft","lung","bone","heart","fat")


def admissible():
    # Keep historical exclusions visible. Never admit a nearby result by clipping it.
    manifest=HERE/"sensitivity/sources.csv"
    require(digest(manifest)=="65a3b1e2b6e1414dc9a19654311309eb6e3d42398bb180ce09c70ffa0be5bf2d","input list changed")
    for entry in sens.read(manifest)[:3]:
        path=HERE.parent/entry["file"]
        require(sha(path)==entry["sha256"] or digest(path)==entry["sha256"] or
                (path==sens.VOLUME and digest(path)=="7e09920bfcd174d383d76256e2bc574ba98e6e56f1e6f3f972b2a72052328634"),"state table changed")
    states,_,stl=sens.inputs()
    accepted,log={},[]
    for key,r in states.items():
        v=[float(r[f"rho_{t}_ohm_m"]) for t in T]
        try:
            status,_=classify(v,mode="primary",frequency_hz=100000,device="Scorpion")
        except ValueError as ex:
            status=str(ex)
        matched=r["matches_ref_0p03_ohm"]=="True"
        use=matched and status in ("interior_candidate","bound_active")
        if use:
            accepted[key]=stl[key]
        log.append(dict(state=key,similar_rear=matched,scope=status,used=use))
    require(len(accepted)==5,"scope changed")
    return accepted,log


def by_state(data):
    result={}
    for u in PEOPLE:
        for p in POSES:
            fields={}
            for lead in FITS:
                row=data[u,lead,p]
                j=dict(zip(T,row["J"]))
                j.update(wall=j["soft"]+j["fat"],Z=row["Z"])
                fields["A" if lead=="arm" else lead]=j
            result[u+"_"+p]=fields
    return result


def scalar(fields,terms):
    q=np.array([d["R100"][t]/d["A"][t] for d in fields.values() for t in terms])
    require(np.all(q>0),"positive sensitivities required")
    return 2/(min(q)+max(q))


def compare(train,probe,kv):
    rows=[]
    for mode,terms in sens.TARGETS.items():
        for source,fit in (("STL",train),("direct",probe)):
            g=scalar(fit,terms)
            for group,states in (("STL",train),("direct",probe)):
                for key,d in states.items():
                    r=sens.transfer(d,("R100",),np.array([g]))
                    vv={}
                    if group=="STL":
                        a,b=kv[key,"arm"],kv[key,"posterior"]
                        require(np.all(np.abs(a)>1e-8),"singular volume response")
                        vv=dict(zip(("kv_retained","kv_retained_wide","kv_retained_coarse"),1-g*b/a))
                    rows.append(dict(mode=mode,fit=source,evaluated=group,state=key,g=g,
                        max_abs_tissue_residual=max(abs(r[t+"_retained"]) for t in terms),
                        heart_rho_retained=r["heart_retained"],noise_gain=r["noise_gain"],
                        **{k:vv.get(k,"") for k in ("kv_retained","kv_retained_wide","kv_retained_coarse")},
                        **{t+"_retained":r[t+"_retained"] for t in ("wall","soft","lung","fat")}))
    return rows


def designs(fields):
    result=[]
    for n in (2,3):
        for leads in combinations(sens.LEADS,n):
            for mode in sens.TARGETS:
                for scale in ("mOhm","relative"):
                    trials=[sens.design(v,leads,mode,scale) for v in fields.values()]
                    floor=min(t["sigma_min"] for t in trials)
                    result.append(dict(leads="+".join(leads),n=n,mode=mode,scale=scale,
                        status=sens.synchrony(leads),worst_sigma_min=floor,
                        max_kappa=max(t["kappa"] for t in trials) if floor else "",
                        min_span_deg=min(t["span_deg"] for t in trials),
                        max_span_deg=max(t["span_deg"] for t in trials)))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    base=validate()
    field=by_state(base)
    solutions=updated(base)
    responses=collect(plan(solutions))
    revised=by_state({(u,l,p):responses[u,l,tuple(sol["rho"])]
                      for (u,p),sol in solutions.items() for l in FITS})
    stl,scope=admissible()
    gain=compare(stl,field,sens.volume_slopes())
    second=[r for r in compare(stl,revised,sens.volume_slopes())
            if not (r["fit"]==r["evaluated"]=="STL")]
    for name,rows in [("included",scope),("coefficients",gain),("designs",designs(field)),
                      ("coefficients_second",second),("designs_second",designs(revised))]:
        export(name+".csv",rows,args.check)
    for mode in ("linked","free"):
        for fit in ("STL","direct"):
            for experiment in ("STL","direct"):
                v=[r for r in gain if (r["mode"],r["fit"],r["evaluated"])==(mode,fit,experiment)]
                k=[r["kv_retained"] for r in v]
                print(mode,fit,experiment,round(v[0]["g"],5),
                      round(max(r["max_abs_tissue_residual"] for r in v),5),min(k),max(k))


if __name__=="__main__":
    main()
