"""Audit denominators, actual vs conditional narrowing and the error needed to admit CT."""
import sys
from source import (CT, KEY, inverse_root, reference, read,
                    verify, check, save, write, pd, np)
from projection_check import check_group

GROUP = ["setup", *KEY, "stage"]
SCORES = ["volume","common","lung","fat","arms","join","xyz","turn","deform","free_heart"]
REF = {tuple(int(getattr(r,k)) for k in KEY):float(r.external_ml) for r in reference().itertuples()}


def flag(x):
    return x==True


def full_rows(df):
    return df[df.keep==df.setup.str[3:].str.replace("_","+",regex=False)].copy()


def audit_counts(r):
    ok=r.status=="ok"
    good=r[ok]
    hit=flag(good.hit_H)
    sign=~flag(good.zero_possible)
    return dict(n=len(r),ok=int(ok.sum()),empty=int((r.status=="empty").sum()),
                numerical=int((r.status=="numerical").sum()),hits=int(hit.sum()),
                lost=int((~hit).sum()),any_edge=int(flag(good.edge).sum()),
                H_edge=int(flag(good.edge_H).sum()),narrower=int(flag(good.narrower).sum()),
                narrower_hit=int((hit&flag(good.narrower)).sum()),
                H_pass=int(flag(good.H_candidate).sum()),zero=int((~sign).sum()),
                wrong_sign=int((sign&flag(good.opposite_H)).sum()),
                hit_and_sign=int((hit&sign).sum()),rank_tied=int(flag(r.indistinguishable).sum()),
                width=good.width_H.mean(),mae=good.error_H.abs().mean(),
                zero_mae=good.baseline_H.abs().mean())


def summarize(df,keys):
    for group,block in df.groupby(keys,sort=False):
        yield dict(**dict(zip(keys,group,strict=True)),**audit_counts(block))


def check_hidden(df):
    # Hidden row compatibility tests are individual, never interpreted as a joint fit.
    idx = df.set_index(GROUP+["keep"])
    check(idx.index.is_unique,"duplicate fits")
    edges=[]
    for r in full_rows(df).itertuples(index=False):
        channels = r.keep.split("+")
        if len(channels)==1:
            continue
        key = tuple(getattr(r,n) for n in GROUP)
        for omitted in channels:
            before="+".join(c for c in channels if c!=omitted)
            p=idx.loc[key+(before,)]
            both=(p.status=="ok" and r.status=="ok")
            if p.status=="ok" and p.hidden_bad==0 and r.status!="numerical":
                check(p.tests==1 and p.miss==int(r.status=="empty"),"held-out feasibility")
            if both:
                check(r.low_H>=p.low_H-1.e-6 and r.high_H<=p.high_H+1.e-6,"nesting")
                check(not flag(r.hit_H) or flag(p.hit_H),"restored lost target")
            gain=p.width_H-r.width_H if both else np.nan
            edges.append(dict(setup=r.setup,rr=r.rr,start=r.start,stop=r.stop,stage=r.stage,
                        added=omitted,before=before,prior_hit=flag(p.hit_H),after_hit=flag(r.hit_H),
                        empty=p.status=="ok" and r.status=="empty",lost=flag(p.hit_H) and not flag(r.hit_H),
                        gain=gain,hit_gain=bool(gain>1.e-6 and flag(r.hit_H))))
    return pd.DataFrame(edges)


def summaries(df,diagnostics):
    full=full_rows(df)
    a=full.merge(pd.DataFrame(diagnostics),on=GROUP,validate="1:1")
    check(len(a)==2860 and (flag(a.indistinguishable)==(a["rank"]==a.other)).all(),"column ranks")
    check((a.status!="numerical").all() and (a.hidden_bad==0).all(),"numerical results")
    check((flag(a.zero_possible)==(a.need_zero<=a.tolerance+1.e-9)).all(),"zero test")
    check((flag(a.hit_H)==(a.need_H<=a.tolerance+1.e-9)).all(),"coverage test")
    cols=GROUP+["status","low_H","high_H","width_H","hit_H","zero_possible","narrower",
                "edge","edge_H","H_candidate","rank","other","need_H","need_zero","tolerance"]
    write("base.csv",a[cols])
    save("by_setup.csv",summarize(full,["rr","setup","stage"]))
    edges=check_hidden(df)
    by=[]
    for keys,g in edges.groupby(["rr","setup","stage","added","before"]):
        by.append(dict(zip(["rr","setup","stage","added","before"],keys),
                       attempts=len(g),paired=g.gain.count(),new_empty=g["empty"].sum(),
                       hit_before=g.prior_hit.sum(),hit_after=g.after_hit.sum(),
                       lost=g.lost.sum(),narrower_hit=g.hit_gain.sum(),
                       mean_gain=g.gain.mean(),mean_gain_hit=g.loc[g.after_hit,"gain"].mean()))
    save("addition.csv",by)
    matched=[]
    for (rr,setup),block in df[(df.stage=="join")&df.setup.isin(
            ["U1_A_T4_R100","U1_A_T4_R200"])].groupby(["rr","setup"]):
        complete=setup[3:].replace("_","+")
        chain=["T4",complete[2:],complete]
        m=block[block.keep.isin(chain)].copy()
        common=m.groupby(["start","stop"]).status.transform(lambda g: (g=="ok").all())
        check((m.groupby(["start","stop"]).size()==3).all(),"lead chain")
        for keep in chain:
            sub=m[m.keep==keep]
            pair=m[(m.keep==keep)&common]
            matched.append(dict(rr=rr,setup=setup,keep=keep,n=len(sub),
                        hits=flag(sub.hit_H).sum(),empty=(sub.status=="empty").sum(),
                        zero=flag(sub.zero_possible).sum(),matched_n=len(pair),
                        matched_width_ml=pair.width_H.mean()))
    save("matched.csv",matched)


def load_group(base,label,tables):
    folder=base/label
    doc=read(verify(folder/"protocol.json",tables["protocol.json"]))
    df=pd.read_csv(verify(folder/"analysis.csv",tables["analysis.csv"]))
    check(len(doc["setups"])==11 and df.rr.eq(doc["rr"]).all(),"study group")
    return df,doc


def main():
    inv=inverse_root()
    groups=read(inv/"complete.json")["groups"]
    check(len(groups)==28,"groups")
    score=[]
    counts=[]
    nominal=[]
    diagnostics=[]
    for label,tables in groups.items():
        rr,level,policy,scenario=label.split("_",3)
        df,doc=load_group(inv,label,tables)
        checks,stats=check_group(df,doc,REF)
        counts.append(dict(group=label,**stats))
        if (level,policy,scenario)==("2","nearest","archive"):
            nominal.append(df)
            diagnostics.extend(checks)
        taken=full_rows(df)
        for row in summarize(taken,["rr","stage"]):
            score.append(dict(level=level,policy=policy,scenario=scenario,**row))
    results=pd.DataFrame(counts)
    check(results.tests.sum()==107360,"denominator")
    print("V",results.sum(numeric_only=True).to_dict(),"max",results.max_delta_ml.max(),flush=True)
    save("independent.csv",counts)
    save("scenarios.csv",score)
    summaries(pd.concat(nominal,ignore_index=True),diagnostics)


def precision():
    inv=inverse_root()
    groups=read(inv/"complete.json")["groups"]
    path=CT.parent/"physiology_20261216/private/precision"
    file,=[f for f in path.glob("*/verified.json") if read(f)["version"]==inv.name]
    data=read(file)
    score=[]
    counts=[]
    for rr in (1,2):
        label=f"{rr}_2_nearest_archive"
        _,doc=load_group(inv,label,groups[label])
        for tau in (1,5,10,20,40):
            name=f"rr{rr}_tau{tau}.csv"
            df=pd.read_csv(verify(file.parent/name,data["files"][name]))
            _,stats=check_group(df,doc,REF,uniform=tau)
            counts.append(dict(rr=rr,tau=tau,**stats))
            for row in summarize(full_rows(df),["rr","setup","stage"]):
                score.append(dict(tau=tau,**row))
    results=pd.DataFrame(counts)
    check(results.tests.sum()==30800,"denominator")
    print("precision",results.sum(numeric_only=True).to_dict(),"max",results.max_delta_ml.max())
    save("precision_qc.csv",counts)
    save("precision.csv",score)


if __name__=="__main__":
    if sys.argv[1:]==["precision"]:
        precision()
    else:
        check(len(sys.argv)==1,"run without arguments or with precision")
        main()
