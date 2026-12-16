"""Cross-check released aggregates against local cycles and finite responses."""
from pathlib import Path
import math
import csv
import hashlib
import json
from statistics import median
from collections import defaultdict

HERE=Path(__file__).resolve().parent


def rows(k):
    with (HERE/k).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def check(v,why):
    if not v:raise ValueError(why)


def close(x,y):
    check(abs(float(x)-float(y))<2.e-6,"difference")


def time_check():
    data=defaultdict(dict)
    for r in rows("timing/private/cycles.csv"):
        key=r["trial"],int(r["beat"])
        check(r["bei"] not in data[key],"duplicate")
        data[key][r["bei"]]=float(r["tmin_ms"])
    check(len(data)==210 and all(set(d)=={"1","2"} for d in data.values()),"paired cohort")
    for p in rows("timing/paired.csv"):
        times=[r["2"]-r["1"] for (k,_),r in data.items() if k==p["trial"]]
        check(len(times)==int(p["n"]),"denominator")
        close(median(times),p["dtmin_ms_med"])
    d=defaultdict(dict)
    for r in rows("timing/private/increments.csv"):
        key=tuple(r[k] for k in ("trial","rr","start_pct","stop_pct","bei"))
        check(r["beat"] not in d[key],"cycle alias")
        d[key][r["beat"]]=(float(r["delta_mohm"]),float(r["loo_abs_mohm"]))
    errors=defaultdict(dict)
    for (*group,channel), values in d.items():
        for beat,(value,err) in values.items():
            diff=abs(value-median(x[0] for k,x in values.items() if k!=beat))
            close(diff,err)
            errors[(*group,beat)][channel]=diff
    check(len(errors)==2100 and all(set(a)=={"1","2"} for a in errors.values()),"intervals")
    for x in rows("timing/tolerance.csv"):
        diffs=[max(error.values()) for k,error in errors.items() if k[0]==x["trial"]]
        check(len(diffs)==int(x["comparisons"]), "count")
        for t in (1,5,10,20,40):
            check(sum(a<=t for a in diffs)==int(x["within_"+str(t)]),"tolerance")
    return len(data),len(errors)


def arm_check():
    rows3=rows("arms/effects.csv")
    cases=[]
    for r in rows("arms/overview.csv"):
        name=(r["subject"],r["channel"])
        if r["leads"]!=name[1]+"+R100":
            continue
        sub={t["effect"]:t for t in rows3 if (t["subject"],t["channel"])==name and t["leads"]==r["leads"]}
        for k in ("Z_F2","H_F2"):
            a={key:float(v[k]) for key,v in sub.items()}
            close(a["reference_add_both"]-a["reference_add_layer10"]-a["reference_add_core"],
                  a["reference_core_x_layer"])
            close(a["radius_x_both_joint"]-a["radius_shape_at_soft"]-a["reference_add_both"],a["radius_x_both"])
            close(a["radius_x_both_joint"],r["dZ_mohm" if k=="Z_F2" else "dH_mohm"])
        check(r["A_present"]=="0" and int(r["Z_pass"])==29 and int(r["H_pass"])==29,"arm scope")
        cases.append(name)
    check(set(cases)=={("U1","T4"),("U2","T4"),("U2","T3")},"setups")
    return len(cases)


def checks():
    print("cycles and pairs",time_check())
    print("arm contrasts",arm_check())
    for name in ("lung","soft","heart","arms","timing"):
        values=rows(name+"/evidence.csv")
        check(bool(values) and all(t.get("source") and t.get("locator") for t in values),name)
        print(name,len(values))
    for f,h in json.loads((HERE/"private/view.json").read_bytes()).items():
        check(hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h,f)
    print("view verified")


if __name__=="__main__":
    checks()
