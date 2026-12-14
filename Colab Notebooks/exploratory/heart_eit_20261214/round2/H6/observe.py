"""HEIT-R2-H6. Observability of the heart term, not inference of LV volume."""
import argparse
import json
import platform
import numpy as np
import scipy
from inverse import (check, projection, diameter, interval, noise_floor, serial,
                     necessary_scale, support)
from sources import (HERE, OLD, PRIVATE, SCALES, SERIES, DEPENDENCY, FIRST, bounds,
                     digest, limits, tr, first, operators, matrix, records)

EPS=(0.,.01,1.,5.)
BASE=("inhale",4096)
GEOM=tr.original()


def encode(x):
    return json.dumps(x,default=serial,sort_keys=True,allow_nan=False,ensure_ascii=False,
                      separators=(",",":"))


def summaries(path,rows,verify):
    tr.table(path,rows,check=verify)


def cases(rho, J, cfg, deep, y, M, kind, stats, db, variant="ct", v_target=False):
    """One identifiable linear subspace, a structural diameter and, if present, an observation."""
    D=SCALES[cfg]
    if J.shape[1]==5:
        D=np.r_[D,1.]
    box=bounds(rho,D,deep)
    W=M["mix"]
    A=W@J
    weights=np.abs(W).sum(1)
    # The supplied mix is either a row selection, or a single linear combination.
    # An additional, computed channel is never counted as a new independent observation.
    ref=4 if v_target else 3
    gain=J[0,ref]
    check(gain!=0 and np.all(weights>0),"bad target or mix")
    ell=np.eye(len(D))[ref]
    p=projection(A,D,gain*ell)
    px=projection(A,D,ell)
    np.testing.assert_allclose(p["q"],gain*px["q"],atol=1e-10)
    np.testing.assert_allclose(p["null"],gain*px["null"],atol=1e-10)
    target="V" if v_target else "H"
    key=f'{kind["key"]}|{kind["reference"]}|{variant}|{M["name"]}|{cfg}|{int(deep)}|{target}'
    check(key not in db,"duplicate analysis")
    record=dict(design=A,scale=D,box=box,rho=rho,projection_c=p,projection_parameter=px,
                target_coefficient=gain,source_matrix=J,mix=W,weights=weights)
    db[key]=record
    b=dict(**kind,shape=variant,method=M["name"],target=target,scale=cfg,deep_bound=int(deep),
           n_rows=len(A),rank=p["rank"],nullity=p["nullity"],condition=p["cond"],
           J_target=gain,norm_projected_c_ohm=np.linalg.norm(p["row"]),
           norm_null_c_ohm=np.linalg.norm(p["null"]),fraction_row=p["row_ratio"],
           fraction_null=p["null_ratio"],gain_c=np.linalg.norm(p["q"]@W),
           gain_parameter_per_ohm=np.linalg.norm(px["q"]@W),
           q_T=p["q"][0] if np.array_equal(W,np.eye(2)) else "",
           q_B=p["q"][1] if np.array_equal(W,np.eye(2)) else "",
           single_H_or_V_fraction=A[0,ref]/gain if len(A)==1 else "",
           single_noise=np.linalg.norm(W[0]) if len(A)==1 else "",
           single_SNR=abs(A[0,ref]/gain)/np.linalg.norm(W[0]) if len(A)==1 else "",
           private_key=key)
    datum=None if y is None else W@y
    floor=None if datum is None else noise_floor(A,D,box,datum,weights)
    if datum is not None and np.array_equal(W,np.eye(2)):
        record["support"]=support(A,datum,box)
        check(record["support"]["needed"]<=floor+1e-6,"support bound")
        if variant=="ct":
            record["necessary_scale"]=necessary_scale(A,datum,bounds(rho,np.full(4,10.),deep))
    b.update(floor_mohm=floor,log_needed=record.get("necessary_scale",""),
             soft_lower_bound_mohm=record.get("support",{}).get("needed",""))
    # A full excursion of a single parameter can be hidden once the two
    # sets of noisy predictions overlap. Other coordinates may move either way.
    b["full_width_from_mohm"]=""
    if datum is None:
        spans=box[:,1]-box[:,0]
        delta=np.c_[-spans,spans]
        delta[ref,:]=spans[ref]
        threshold=noise_floor(A,D,delta,np.zeros(len(A)),2*weights)
        b["full_width_from_mohm"]=threshold
        record["threshold_mohm"]=threshold
        witness=diameter(A,D,box,ell,threshold,weights)
        np.testing.assert_allclose(witness["width"],spans[ref],atol=1.e-10,rtol=0)
        if threshold>1.e-7:
            smaller=diameter(A,D,box,ell,threshold/2,weights)
            check(smaller["width"] < spans[ref]-1.e-10,"non-minimal threshold")
    record["runs"]={}
    for eps in EPS:
        structural=diameter(A,D,box,ell,eps,weights)
        obs=None if datum is None else interval(A,D,box,ell,datum,eps,weights)
        if datum is not None:
            check((obs is None)==(floor>eps+1.e-7),"LP inconsistency")
        for cert in (structural,obs):
            if cert is None:
                continue
            check(cert["width"]<=structural["width"]+1e-9, "bound")
            for name in ("low","high"):
                x=cert["x_"+name]
                check(np.all(x>=box[:,0]-1.e-9) and np.all(x<=box[:,1]+1.e-9),"endpoints")
                vals=np.asarray(rho,dtype=float).copy()
                vals[[0,1,4,3]]*=np.exp(x[:4])
                if deep:
                    check(vals[1]>=limits.anchor[1]-1e-10,"inflated lower limit")
                for val,(lo,hi) in zip(vals,limits.bounds("primary")):
                    check(lo-1.e-9<=val<=hi+1.e-9,"physical bounds")
                cert["rho_"+name]=vals
                cert["c_"+name+"_ohm"]=gain*cert[name]
            if eps==0:
                check(cert["separation_mohm"]<1e-7,"exact data")
        record["runs"][str(eps)]=dict(structural=structural,conditional=obs)
        stats.append(dict(**b,tolerance_mohm=eps,
                  diameter_parameter=structural["width"],diameter_c_ohm=abs(gain)*structural["width"],
                  status=("design_only" if datum is None else "infeasible" if obs is None else "feasible"),
                  low_parameter=obs["low"] if obs else "",high_parameter=obs["high"] if obs else "",
                  low_c_ohm=min(obs["c_low_ohm"],obs["c_high_ohm"]) if obs else "",
                  high_c_ohm=max(obs["c_low_ohm"],obs["c_high_ohm"]) if obs else "",
                  width_c_ohm=abs(gain)*obs["width"] if obs else ""))


def mixes(J):
    S=J[0,0]/J[1,0]
    yield dict(name="pair",mix=np.eye(2))
    yield dict(name="T",mix=np.array([[1.,0.]]))
    yield dict(name="B",mix=np.array([[0.,1.]]))
    for name,k in (("soft",S),("printed_example",GEOM[1]["k"]),("derived_example",GEOM[0]["k"])):
        yield dict(name=name,mix=np.array([[1.,-k]]))


def ctx(r,reference="anchor4096"):
    return dict(method_source="Scorpion_20261022",series=r["series"],file=r["file"],state=r["state"],
                first_ms=r["first_ms"],stop_ms=r["stop_ms"],lead=tr.LABELS[r["index"]],
                cycles=r["n"],key=r["key"],reference=reference)


def contrast(r,groups,sph,stats,db,individual):
    c=tr.CASES[r["index"]]
    row=groups[BASE][c]
    J=matrix(row)[:2]
    rho=row["rho_ohm_m"]
    y=r["mean_mohm"]
    for mix in mixes(J):
        cases(rho,J,"uniform",True,y,mix,ctx(r),stats,db)
    pair=dict(name="pair",mix=np.eye(2))
    for cfg in ("small","narrow"):
        cases(rho,J,cfg,True,y,pair,ctx(r),stats,db)
    cases(rho,J,"uniform",False,y,pair,ctx(r),stats,db)
    D=SCALES["uniform"]
    box=bounds(rho,D)
    for n,beat in enumerate(r["contrasts_mohm"]):
        floor=noise_floor(J,D,box,beat,np.ones(2))
        copy=interval(J,D,box,np.eye(4)[3],beat,0,np.ones(2))
        individual.append(dict(key=r["key"],index=n,minimum_mohm=floor,exact=copy))
    if r["state"]!="deep":
        return
    for (name,q),g in groups.items():
        if (name,q)==BASE:
            continue
        a=g[c]
        cases(a["rho_ohm_m"],matrix(a)[:2],"uniform",True,y,pair,ctx(r,name+str(q)),stats,db)
    for drive in (-1,1):
        cases(rho,tr.pair(row,drive),"uniform",True,y,pair,ctx(r,"drive"+str(drive)),stats,db)
    # Isolate a shape change, then add a separate column obtained with that same sphere.
    for q in (4096,1024):
        for op,shape,vol in ((sph[q][:2,:4],"fixed_sphere",False),
                             (sph[q][:2],"sphere",False),(sph[q][:2],"sphere",True)):
            cases(rho,op,"uniform",True,y,pair,ctx(r,"sphere"+str(q)),stats,db,shape,vol)
    for mix in list(mixes(J))[3:]:
        cases(rho,sph[4096][:2],"uniform",True,y,mix,ctx(r,"sphere4096"),stats,db,"sphere",True)


def design(series,groups,stats,db):
    # All of these additional rows are hypothetical. No inter-file vector of observations.
    ref=groups[BASE][tr.CASES[0]]
    J=matrix(ref)
    D=SCALES["uniform"]
    p=projection(J[:2],D,np.eye(4)[3])
    idea=p["null"]/np.linalg.norm(p["null"])*abs(J[0,3])*D[3]/D
    key="design_"+series
    S=dict(method_source="Scorpion_geometry",series=series,file="",state="scenario",
           first_ms="",stop_ms="",lead="140",cycles=0,key=key,reference="anchor4096")
    extra=np.array([matrix(groups[BASE][tr.CASES[i]])[1] for i in [1,2]])
    for name,op in [
        ("pair",J[:2]),("cross_T",J[[0,1,2]]),("cross_B",J[[0,1,3]]),("both_cross",J),
        ("B100",np.vstack([J[:2],extra[0]])),("B60",np.vstack([J[:2],extra[1]])),
        ("B100_B60",np.vstack([J[:2],extra])),("ideal",np.vstack([J[:2],idea]))]:
        cases(ref["rho_ohm_m"],op,"uniform",True,None,dict(name=name,mix=np.eye(len(op))),S,stats,db)

def compute():
    models=operators()
    data=records(models)
    stats,db,individual=[],{},[]
    for series,groups,sph,inp,info in models.values():
        for r in data:
            if r["series"]==series:
                contrast(r,groups,sph,stats,db,individual)
        design(series,groups,stats,db)
    # Keep beat-level data private. Report coverage only for the zero-error
    # contrast in the primary system, not for untested scenarios.
    for row in stats:
        primary=(row["method_source"]=="Scorpion_20261022" and row["reference"]=="anchor4096"
                 and row["method"]=="pair" and row["scale"]=="uniform" and row["deep_bound"]==1
                 and row["tolerance_mohm"]==0)
        subset=[v for v in individual if v["key"]==row["key"]] if primary else []
        passed=[v["exact"] for v in subset if v["exact"] is not None]
        row.update(n_exact_beats=len(passed) if primary else "",
                   n_full_beats=sum(abs(v["width"]-.01)<1.e-10 for v in passed) if primary else "",
                   beat_min_floor_mohm=min((v["minimum_mohm"] for v in subset),default=""),
                   beat_max_floor_mohm=max((v["minimum_mohm"] for v in subset),default=""))
    inputs=dict(H3=DEPENDENCY,H6_stage1=FIRST,
                registry=limits.SHA,files=tr.SOURCES,
                scripts={p.name:digest(p) for p in (tr.SC/"limits.py",tr.SC/"ct_fem/result.json",
                       first.V2/"scorpion_qc.py",first.V2/"session_20261022.py",
                       first.V2/"audit_scorpion_session.py")},
                versions=[platform.python_version(),np.__version__,scipy.__version__],
                spheres={v[0]:v[4] for v in models.values()})
    return stats,dict(operators=db,records=data,beats=individual,inputs=inputs)


def run(verify):
    stats,private=compute()
    PRIVATE.mkdir(parents=True,exist_ok=True)
    results=HERE/"observable.csv"
    summaries(results,stats,verify)
    for name,value in private.items():
        p=PRIVATE/(name+".json")
        payload=(encode(value)+"\n").encode()
        if verify:
            check(p.read_bytes()==payload,"private mismatch "+name)
        else:
            p.write_bytes(payload)
    print("summaries",len(stats),"operators",len(private["operators"]),
          "windows",len(private["records"]),"cycles",len(private["beats"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    run(cli.parse_args().check)
