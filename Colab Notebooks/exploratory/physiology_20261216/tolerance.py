"""Descriptive robustness checks after V only. No human time series is passed to the solver."""
from pathlib import Path
import copy
import csv
import json
import sys
import time
import unittest

HERE=Path(__file__).resolve().parent
CODE=HERE.parent/"hidden_ct_20261215/inverse_series/electric"
sys.path.insert(0,str(CODE))
import inverse5 as v
from field5 import read, write, sha, check, encode

IDENTITY="e27f7fd0fb3b51a25fcd31e54f5b82af7b05c8af92aef026b12ceee630664d77"
VERSION="91ea3713aa10fb51abb73d933a989e8cd05757e341e481e8bcb5a54ce6fe4a26"
CONTROL=CODE/"private/controller"/IDENTITY
LIMITS=(1.,5.,10.,20.,40.)
REFERENCE="2_nearest_archive"


def cohort(doc,tau):
    changed=copy.deepcopy(doc)
    check(tau in LIMITS,"predefined precision")
    changed["proof"]["tolerance"]=v.h(["mOhm","conditional_change",tau])
    for setup in changed["setups"].values():
        for row in setup["channels"].values():
            row["tau"]=tau
    v.transfer.validate(changed)
    return changed


def key(r):
    return r["setup"],int(r["start"]),int(r["stop"]),r["stage"],r["keep"]


def flag(x):
    return x in (True,"True")


def compare(old,new,equal=False):
    check(set(old)==set(new), "changed cohort")
    for item,a in old.items():
        b=new[item]
        if "numerical" in (a["status"],b["status"]):
            continue
        if equal:
            check(a["status"]==b["status"], "different base status")
        if a["status"]=="ok":
            check(b["status"]=="ok","larger allowance caused refusal")
            for name,sign in (("low_H",1),("high_H",-1)):
                diff=(float(a[name])-float(b[name]))*sign
                check(diff>=-1.e-6 and (not equal or abs(diff)<1.e-6), "loss of nesting")
            check(not flag(a["hit_H"]) or flag(b["hit_H"]),"lost reference")


def select(group):
    return {key(r):r for r in group if r["stage"] in v.catalog.STAGES}


def summarize(data,rr,tau):
    grouped={}
    for (setup,_,_,stage,keep),r in data.items():
        if keep==setup[3:].replace("_","+"):
            grouped.setdefault((setup,stage),[]).append(r)
    check(len(grouped)==11*14,"incomplete cells")
    for (setup,stage),rows in grouped.items():
        n={1:8,2:2}[rr]
        check(len(rows)==n,"cohort count")
        good=[r for r in rows if r["status"]=="ok"]
        yield dict(rr=rr,setup=setup,stage=stage,tau_mohm=tau,attempts=n,ok=len(good),
                   empty=sum(r["status"]=="empty" for r in rows),
                   numerical=sum(r["status"]=="numerical" for r in rows),
                   hits=sum(flag(r["hit_H"]) for r in good),
                   exact_zero_allowed=sum(flag(r["zero_possible"]) for r in good),
                   constrained=sum(float(r["width_H"])<120.-1.e-6 for r in good),
                   narrower=sum(flag(r["narrower"]) for r in good),
                   H_pass=sum(flag(r["H_candidate"]) for r in good),
                   width_ml=sum(float(r["width_H"]) for r in good)/len(good) if good else None,
                   error_ml=sum(abs(float(r["error_H"])) for r in good)/len(good) if good else None)


def run():
    receipt=read(CONTROL/"complete.json")
    check(receipt["fields"]==VERSION and receipt["count"]==107360,"version")
    root=v.OUT/receipt["inverse"]
    check(sha(root/"complete.json")==receipt["summary"],"inverse digest")
    version=read(root/"complete.json")
    dest=HERE/"private/precision"/v.h([receipt,sha(Path(__file__))])
    dest.mkdir(parents=True,exist_ok=True)
    records,errors=[],0
    for rr in (1,2):
        section=f"{rr}_{REFERENCE}"
        files=version["groups"][section]
        for name in ("analysis.csv","protocol.json"):
            check(sha(root/section/name)==files[name],"changed cohort")
        doc=read(root/section/"protocol.json")
        check(doc["rr"]==rr and doc["box"]==v.limits_for("archive"),"wrong box")
        prior=select(v.catalog.read(root/section/"analysis.csv"))
        for tau in LIMITS:
            if (HERE/"private/precision/STOP").exists():
                raise RuntimeError("pause")
            obj=cohort(doc,tau)
            rows=[]
            for setup in obj["setups"]:
                batch=v.products(obj,setup,v.catalog.STAGES)
                rows.extend(batch["rows"])
            current=select(rows)
            check(len(current)==len(rows)==len(v.transfer.times(doc))*44*14,"missing tests")
            compare(prior,current,equal=tau==1.)
            prior=current
            errors+=sum(r["status"]=="numerical" or r["hidden_bad"] for r in rows)
            records.extend(summarize(current,rr,tau))
            write(dest/f"rr{rr}_tau{int(tau)}.csv",v.table(rows))
            print(rr,tau,len(rows),flush=True)
    check(len(records)==1540,"denominators")
    write(dest/"summary.csv",v.table(records))
    write(dest/"verified.json",encode(dict(version=receipt["inverse"],numerical=errors,
          files={p.name:sha(p) for p in dest.glob("*.csv")})))
    print("verified",dest.name,errors)


class Checks(unittest.TestCase):
    def test_tau(self):
        from test_series_v import sample
        a=sample(2)
        b=cohort(a,20.)
        self.assertEqual(next(iter(b["setups"].values()))["channels"]["T4"]["tau"],20.)
        self.assertEqual(next(iter(a["setups"].values()))["channels"]["T4"]["tau"],1.)
        with self.assertRaises(ValueError):
            cohort(a,0.)

    def test_nesting(self):
        a=dict(status="ok",low_H=-20,high_H=2,hit_H=True)
        b=dict(a,low_H=-30)
        compare({0:a},{0:b})
        with self.assertRaises(ValueError):
            compare({0:b},{0:a})
        with self.assertRaises(ValueError):
            compare({0:b},{0:dict(status="empty")})


if __name__=="__main__":
    if sys.argv[1:]==["--run"]:
        with v.q.lock(HERE/"private/precision"):
            run()
    elif sys.argv[1:]==["--follow"]:
        end=time.time()+21*86400
        while not (CONTROL/"complete.json").exists():
            check(time.time()<end and not (HERE/"private/precision/STOP").exists(),"deadline or stop")
            if (CONTROL/"checkpoint.json").exists():
                check(read(CONTROL/"checkpoint.json")["stage"]!="stopped","V stopped")
            time.sleep(60)
        with v.q.lock(HERE/"private/precision"):
            run()
    else:
        unittest.main()
