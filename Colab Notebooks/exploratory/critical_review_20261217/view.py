"""A local two-panel reader. Only reviewed scalar outputs are embedded."""
from source import (HERE,CT,inverse_root,read,verify,check,pd)
import json

STEPS=("volume","common","join","xyz","deform","free_heart")


def examples():
    m=pd.read_csv(HERE/"boundary.csv")
    v=pd.read_csv(HERE/"transitions.csv")
    selected=lambda x:x[(x["case"]=="U1_T4_R100")&(x.lead=="T4")&(x.policy=="nearest")]
    a=selected(m).merge(selected(v)[["rr","start","stop","size","external_ml"]],on=["rr","start","stop"],validate="1:1")
    check(len(a)==10,"reference leads")
    return a.sort_values(["rr","start"])[["rr","start","stop","external_ml","size","full","soft_mean",
                "lung_mean","fat_mean","remainder"]].round(6).values.tolist()


def scenarios():
    inv=inverse_root()
    path=CT.parent/"physiology_20261216/private/precision"
    file,=[f for f in path.glob("*/verified.json") if read(f)["version"]==inv.name]
    data=read(file)
    series={}
    for rr in (1,2):
        for tau in (1,5,10,20,40):
            name=f"rr{rr}_tau{tau}.csv"
            df=pd.read_csv(verify(file.parent/name,data["files"][name]))
            f=df[(df.keep!="prior") & df.stage.isin(STEPS)]
            for (name,stage,keep),batch in f.groupby(["setup","stage","keep"]):
                key="|".join([name[3:],keep,stage,str(tau)])
                dest=series.setdefault(key,[])
                for row in batch.sort_values("start").itertuples():
                    check(row.rr==rr and row.status in ("ok","empty","numerical"),"result")
                    if row.status!="ok":
                        dest.append(None if row.status=="empty" else "failure")
                    else:
                        dest.append([round(row.low_H,6),round(row.high_H,6),int(row.hit_H),
                                     int(row.zero_possible),int(row.edge),int(row.H_candidate)])
    check(len(series)==33*len(STEPS)*5 and all(len(v)==10 for v in series.values()),"view coverage")
    return series


def test_case():
    df=pd.read_csv(HERE/"counterexample.csv")
    block=df[(df.rr==2)&(df.step==6)].set_index("keep")
    data=pd.read_csv(HERE/"two_sided.csv")
    g=data[(data.rr==2)&(data.step==6)]
    check(len(block)==7 and block.other_at_one.all() and len(g)==3,"finite probes")
    return dict(lines=[[k,round(v.linear_low,6),round(v.linear_high,6),int(v.linear_hit)]
                       for k,v in block.iterrows()],gap=float(block.max_gap.max()),
                direct=g[["lead","direct","opposite"]].values.tolist())


if __name__=="__main__":
    template=(HERE/"template.html").read_text(encoding="utf-8")
    bundle=dict(geometry=examples(),iv=scenarios(),test=test_case())
    text=json.dumps(bundle,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    check(template.count("__DATA__")==1 and "<" not in text,"unsafe data")
    dest=HERE/"private"
    dest.mkdir(exist_ok=True)
    (dest/"review.html").write_text(template.replace("__DATA__",text),encoding="utf-8",newline="\n")
    print("verified views",len(bundle["iv"]))
