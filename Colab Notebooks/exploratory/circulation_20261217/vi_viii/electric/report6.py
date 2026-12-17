"""Воспроизведение результатов контрольного пересчёта VI. Без запуска поля."""
import pilot6 as p,group7,final6 as final,export6,accept6,group6
from pilot6 import read,sha,check,HERE,PR,PILOTS,validate


def check_all():
    old,grant=p.locate()
    home=final.revised(old)
    proof=final.collect(home,grant)
    direct,fast=final.controls(home,grant,proof)
    check(direct["passed"] and fast["n"]==direct["total"]==99,"admission")
    stats=[]
    for i,k in enumerate(PILOTS):
        d=home/k
        req=read(d/"request.json")
        ans=validate(d,req)
        ag=fast["comparisons"][i]
        check(ag["batch"]==k and ag["direct"]==ans["response"],"response")
        for r in ans["rows"]:
            stats.append(dict(pilot=i,subject=req["subject"],anchor=req["anchor"],level=req["level"],
                      points=req["points"],policy=req["policy"],nodes=req["nodes"],
                      family=proof["packets"][k]["family"] or "initial",max_matrix_error_ohm=ag["max_t"],**r))
    export6.table(HERE,"repeated.csv",stats)
    export6.table(HERE,"limits.csv",[dict(comparison=k,**v) for k,v in direct["checks"].items()])
    print("checked",len(stats),direct["total"],fast["max_t"],max(v["ratio"] for v in direct["checks"].values()))


if __name__=="__main__":check_all()
