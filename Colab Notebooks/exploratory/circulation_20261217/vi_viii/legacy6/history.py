"""ЭС3.3. Сверка сохранённых базовых Z без расчёта поля."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
from size import kernel as k, protocol6 as p
from runner7.adapter7 import _transfer

HERE = Path(__file__).resolve().parent
II = p.EXP / "electrode_search_20261215/refinement"
D = II / "private/runs" / p.II
VERSION = "91ea3713aa10fb51abb73d933a989e8cd05757e341e481e8bcb5a54ce6fe4a26"
V = p.CT / "inverse_series/electric/private/runs" / VERSION
COMPLETE = "3ebec4eb8cafb00bf9316378263dd7b0e6166f7f3d12613024da8441dccade12"
IV = "2e94bcda9eceea0d3f4a57d6602e24ce7b548a1c4d9e17b1ac8e0ac4cf2b3efa"
check = p.check


def plans():
    old = p.pinned(D/"plan.json",p.II)
    plan = p.pinned(V/"plan.json",VERSION)
    complete = p.pinned(V/"complete.json",COMPLETE)
    check(old["rho"]["base"] == plan["rho"] == k.RHO and plan["mesh"] == p.II
          and plan["study"]=="V" and plan["subject"]=="U1"
          and plan["device"]==old["device"]=="Scorpion"
          and plan["frequency"]==old["frequency"]==100000
          and complete["version"]==VERSION and len(complete["products"])==88, "history")
    return old,plan,complete


def saved(job,source):
    old,plan,complete = source
    key = job["id"]
    folder = V/key
    receipt = p.pinned(folder/"accepted.json", complete["products"][key])
    data = receipt["payload"]
    check(receipt["id"]==key and receipt["version"]==VERSION and data["attempt"] in ("try1","try2"),
          "receipt")
    folder /= data["attempt"]
    ans = p.pinned(folder/"response.json",data["sha"])
    req = p.pinned(folder/"input.json",ans["input_sha"])
    level = job["level"]
    meta = old["inputs"][f"U1_L{level}_fresh"]
    check(ans["id"]==req["id"]==key and req["version"]==ans["version"]==VERSION
          and req["level"]==level and req["variant"]=="fresh"
          and req["subject"]=="U1" and req["device"]=="Scorpion" and req["frequency"]==100000
          and req["rho"]==k.RHO and req["kernel"]==p.CORE_SHA
          and req["driver"]==plan["programs"]["one5.m"]
          and req["leads"]==plan["cases"][job["case"]]["leads"]
          and req["column"]==p.POLICIES.index(job["policy"])+1
          and all(req["files"][key]["sha"]==sha for key,sha in meta["files"].items()),"origin")
    return req,_transfer(ans,2*len(req["leads"]))


def comparison(stage,case,lead,rr,policy,z1,z2):
    gap = abs(z1-z2)
    limit = .02+.005*abs(z2)
    return dict(stage=stage,case=case,lead=lead,rr=rr,policy=policy,L1_ohm=z1,L2_ohm=z2,
                gap_ohm=gap,limit_ohm=limit,ratio=gap/limit,passed=int(gap<=limit))


def audit():
    source = plans()
    ref = p.pinned(V.parents[1]/"iv/electrical.json",IV)
    table=defaultdict(dict)
    for job in source[1]["tasks"]:
        r,z = saved(job,source)
        case,rr,policy,level = (job[q] for q in ("case","rr","policy","level"))
        a = ref[f"{case}_{rr}_{level}_{policy}"]
        check(a["leads"]==r["leads"],"leads")
        np.testing.assert_allclose(z,a["anchor_z"],rtol=0,atol=1.e-7)
        for lead,m,n in zip(r["leads"],z,a["anchor_z"],strict=True):
            table["V",case,lead,rr,policy][level]=m
            table["IV",case,lead,rr,policy][level]=n
    check(len(table)==160,"coverage")
    result=[comparison(*key,v[1],v[2]) for key,v in sorted(table.items())]
    f = D/"comparison.csv"
    check(p.sha(f)=="111084b8071e3ad3f9066f7d7a47ec0f12998b7a00c860092d73156b84663c53","II")
    with f.open(encoding="utf-8-sig",newline="") as stream:
        for x in csv.DictReader(stream):
            if (x["subject"],x["level"],x["metric"],x["parameter"])==("U1","2","Z_ohm","base"):
                row = comparison("II","U1_"+x["leads"].replace("+","_"),x["channel"],"","",
                                 float(x["previous"]),float(x["fresh"]))
                check(row["passed"]==int(x["total_pass"]),"II_total")
                result.append(row)
    version="b811bed3d7a3c024d6b0cb9e490fb55dd83bcfd5c83e420720426171cdad2fd8"
    third=II.parent/"arm_series/electric/private/runs"/version
    manifest=p.pinned(third/"plan.json",version)
    check(manifest["rho"]["base"][:9]==k.RHO and manifest["frequency"]==100000
          and manifest["device"]=="Scorpion" and manifest["second"]["comparison"]==p.sha(f),"III")
    values=defaultdict(dict)
    for level,sha in enumerate(("46d17778d17c2c5e80f635f7547a4712bdf8d7fb3954b3acb3a9fae48e665731",
                                "0ec5f1be0cf6c3e18f0d0db0a79d9bfbfd2f9940cb55fdddff01bec7b745a67f"),1):
        key=f"U1_L{level}_reference_soft_fresh"
        receipt=p.pinned(third/key/"accepted.json",sha)
        check(receipt["id"]==key and receipt["version"]==version,"III_receipt")
        for name,value in receipt["payload"]["answers"].items():
            row=value["modes"]["base"]
            check(row["level"]==level and row["subject"]=="U1" and row["mode"]=="base"
                  and value["integration"]=="fresh" and row["rho"]==manifest["rho"]["base"],"III_origin")
            for lead,z in zip(row["leads"],_transfer(row,2*len(row["leads"])),strict=True):
                values[name.removesuffix("_reference_soft"),lead][level]=z
    result.extend(comparison("III",case,lead,"","",v[1],v[2]) for (case,lead),v in values.items())
    return result


def save(name,rows):
    with (HERE/name).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    rows=audit()
    save("baseline.csv",rows)
    for stage in ("II","III","IV","V"):
        part=[r for r in rows if r["stage"]==stage]
        print(stage,len(part),sum(r["passed"] for r in part),max(r["ratio"] for r in part))
