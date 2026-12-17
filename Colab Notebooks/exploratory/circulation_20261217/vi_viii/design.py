"""VI. Полный состав опытов без допуска по одному только названию отведения."""
from pathlib import Path
import csv, json, hashlib
from collections import Counter
import itertools
from size.protocol6 import ANCHORS, POINTS, POLICIES, STEPS, STATUS, check, digest, sha

HOME = Path(__file__).resolve().parent
BASE = HOME.parent
EX = BASE.parent
PRIV = HOME / "private"
PERSONS = ("U1", "U2", "U3")
PINS = {"records.csv": "4708a5bb73955bb07abf81b6ab8c5f6b145d0b749abaf1f4435dbd5cde957e6e",
        "coverage.csv":"3cebb500abaa9cc21832e578837e136c415565db2a7e7f81262804245e5134e4"}

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as s:
        return list(csv.DictReader(s))

def save(name, table):
    with (HOME/name).open("w",encoding="utf-8",newline="") as s:
        w=csv.DictWriter(s,fieldnames=list(table[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(table)

def source():
    for path,pin in PINS.items():
        check(hashlib.sha256((BASE/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==pin,path)
    g=rows(BASE/"coverage.csv")
    logs=rows(BASE/"records.csv")
    check(len(logs)==58 and len(g)==78,"inventory")
    keys={(r["person"],r["lead"]) for r in g}
    check(len(keys)==78 and keys==set(itertools.product(PERSONS,{r["lead"] for r in g})),"coverage")
    return g,logs

def physical():
    inventory,logs=source()
    work=[]
    def add(person,code,leads,role,record="",notes=""):
        check(1<=len(leads)<=3 and len(set(leads))==len(leads),"ports")
        work.append(dict(set_id=person+"_"+code,person=person,leads="+".join(leads),
                         role=role,record_id=record,notes=notes))
    for g in inventory:
        # Even if the lead occurs on a recording, testing a lone set of pads is a geometric control.
        ln=g["lead"]
        add(g["person"],"S_"+ln,[ln],"single",notes="reciprocity" if ln=="A_rev" else "")
    links=[]
    for r in logs:
        person=r["person"]
        record="/".join([person,r["date"],r["posture"] or "unmarked",r["record"]])
        code="P_"+record.split("/",1)[1].replace("/","_")
        channels=[r[k] for k in ("BEI1","BEI2") if r[k]]
        check(all((person,k.rstrip("?")) in {(g["person"],g["lead"]) for g in inventory}
                  for k in channels),"unknown lead")
        if len(channels)==2:
            role="pair_pending" if "?" in "".join(channels) else "record_pair"
            add(person,code,[k.rstrip("?") for k in channels],role,record,r["comment"])
            target=work[-1]["set_id"]
        else:
            target=person+"_S_"+channels[0]
        links.append(dict(record_id=record,BEI1=r["BEI1"],BEI2=r["BEI2"],set_id=target,
                          condition=r["comment"],requires_window=int(r["record"]=="004" and
                                                                r["date"]=="2026-10-22")))
    for person in PERSONS:
        for back in ("R100","R200"):
            for leads in (["T4",back],["A","T4",back]):
                add(person,"M_"+"_".join(leads),leads,"model_only",notes="IV_V_comparison")
    check(len({w["set_id"] for w in work})==len(work),"set ids")
    check(len(set(x["record_id"] for x in links))==58,"duplicated recording")
    check(set(r["set_id"] for r in links)<=set(w["set_id"] for w in work),"link")
    return work,links

def matrix():
    work,links=physical()
    batches=[]
    for w in work:
        for k,(_,pct,ms) in ANCHORS.items():
            if k.split("_")[0]!=w["person"]:continue
            for level,policy,q in itertools.product((1,2),POLICIES,POINTS):
                ident=f"{w['set_id']}_{k.split('_')[1]}_L{level}_{policy}_Q{q}"
                flag="main" if (level,q)==(2,4096) else "numerical_control"
                batches.append(dict(batch_id=ident,set_id=w["set_id"],anchor=k,level=level,
                                    policy=policy,points=q,role=flag))
    check(len(set(b["batch_id"] for b in batches))==len(batches),"batch ids")
    return work,links,batches

def manifest():
    work,links,batches=matrix()
    save("sets.csv",work)
    save("links.csv",links)
    save("batches.csv",batches)
    name="protocol.json"
    contract=dict(stage="VI",device="Scorpion",frequency_hz=100000,steps_ml=STEPS,
        shape="isotropic_about_centroid",rho="fixed",duration="no_interpolation",
        changes="one_anchor_at_a_time",posture="preserve_record_do_not_change_CT_posture",
        protocol_role=STATUS,source=PINS,delta_mohm="1000*(Z(step)-Z(0))",
        observation_tolerance_mohm=1.,anchors=ANCHORS,grids=[1,2],points=POINTS,policy=POLICIES,
        prepared_only=True,sets=len(work),links=len(links),batches=len(batches),
        digests={k:sha(HOME/k) for k in ("sets.csv","links.csv","batches.csv","design.py")})
    (HOME/name).write_text(json.dumps(contract,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    for p in PERSONS:
        print(p,Counter(x["role"] for x in work if x["person"]==p),
            Counter(x["role"] for x in batches if x["anchor"].startswith(p)))
    print("prepared",len(work),len(links),len(batches),sha(HOME/name))

if __name__=="__main__":
    manifest()
