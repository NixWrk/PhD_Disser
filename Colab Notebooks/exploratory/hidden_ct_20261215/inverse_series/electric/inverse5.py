"""Separate protocols for estimating ΔH, revealing held-out channels, and scoring."""
from pathlib import Path
import sys
import gzip
import json
from itertools import product
from runpy import run_path
from functools import lru_cache

from field5 import (HERE, PRIVATE, IV, CT, STEPS, POLICIES, sha, read, write, digest, encode, q,
                    check, np, limits, placements, BASES, ROOT, SLOTS, II_QC, bridge)
from domain4 import PREP, record
sys.path.insert(0,str(HERE.parent))
import transfer
import bounds
import catalog
from audit import references
table = run_path(str(HERE.parent/"run.py"))["table"]

OUT = PRIVATE/"inverse"
# Prescribed controls, NOT calibrated physiological ranges or instrument accuracy.
BASE = dict(vol=60., travel=3., tissue=.001, tau=1., coarse=False)
MODES = {"archive":BASE, "long_steps":dict(BASE,coarse=True)}
for field in ("vol","travel","tissue","tau"):
    for mult,label in ((.5,"half"),(2.,"double")):
        MODES[field+"_"+label] = dict(BASE,**{field:mult*BASE[field]})
MODES["tissue_x10"] = dict(BASE,tissue=.01)
ISOLATED = {"only_"+k:("V",k) for k in (*SLOTS,"x","y","z","rx","ry","rz","D") if k!="H"}
STAGES = {**catalog.STAGES,**ISOLATED}
# All grid and replacement checks in the base design. Additional controls
# use only the prospectively selected L2 / nearest setting.
TRIALS = [(rr,level,policy,mode) for rr,level,policy in product((1,2),(1,2),POLICIES)
          for mode in MODES if mode=="archive" or (level,policy)==(2,"nearest")]


def limits_for(mode):
    p = MODES[mode]
    t = p["tissue"]
    mm = p["travel"]
    v = p["vol"]
    box = {k:[-t,t] for k in SLOTS}
    box.update(L=[0.,t],H=[-t,0.],V=[-v,v])
    for key in ("x","y","z"):
        box[key]=[-mm,mm]
    for key in ("rx","ry","rz","D"):
        box[key]=[-mm/50.,mm/50.]
    return box


def h(obj):
    return digest(encode(obj))


def group_id(key):
    return "_".join(map(str,key))


def protocol(rr,level,policy,mode,fields,solutions,sources):
    box = limits_for(mode)
    test = MODES[mode]
    anchor = IV.parent/"private/runs"/PREP/f"one_ct_rr{rr}.json"
    check(sha(anchor)==transfer.anchor_digest(rr),"one-CT origin")
    mesh = fields.grid[level]["files"]
    geom = ROOT/BASES[rr]/"ready.json"
    check(sha(geom)==fields.plan["bases"][str(rr)] and
          read(geom)["settings"]["inputs"]["H"+str({1:0,2:9}[rr])]==read(anchor)["mask_sha256"],
          "source identity")
    proof = dict(iv=bridge.V4,mesh=mesh["mesh"]["sha"],geometry=sha(geom),single_ct=sha(anchor),
                 bounds=h([box,limits.SHA,mode]),tolerance=h(["mOhm",test["tau"],mode]),
                 operator=fields.version,state=h([bridge.V4,rr,level,policy]),base_qc=II_QC)
    worker = dict(**transfer.FIXED,rr=rr,proof=proof,rho=dict(zip(limits.MATERIALS,limits.anchor)),
                  units={k:transfer.UNITS[k] for k in box},box=box,setups={},shape="native",
                  composition="fixed",policy=policy)
    for setup, info in fields.cases.items():
        key = f"{setup}_r{rr}_{policy}_L{level}"
        answer,z,J,_ = solutions[key]
        source = sources[group_id((setup,rr,level,policy))]
        check(source["leads"]==info["leads"] and len(source["y"])==len(transfer.times(worker)), "trial")
        pads = h([mesh["pads"]["sha"],mesh["support"]["sha"],info["leads"]])
        rows = {}
        for i,lead in enumerate(info["leads"]):
            coeff = {k:float(J[k+"2" if test["coarse"] and k in STEPS else k][i]) for k in box}
            obs = [dict(rr=cycle,start=a,stop=b,y=source["y"][i0][i],record=setup+"_RR"+str(rr),
                        session=proof["state"]) for i0,(cycle,a,b) in enumerate(transfer.times(worker))]
            rows[lead] = dict(setup=setup,channel=lead,depends=[lead],J=coeff,observations=obs,
                              tau=test["tau"],source_sha256=h([answer["input_sha"],lead,coeff,obs]))
        worker["setups"][setup] = dict(caution=info["caution"],pads_sha256=pads,channels=rows)
    edges = transfer.validate(worker)
    check(set(edges)=={"heart","lung"} and set(transfer.supported(worker))==set(catalog.STAGES)
          and len(encode(worker))<=1024**2, "model eligibility")
    return worker


def estimate(doc,setup,index,stages):
    rows = doc["setups"][setup]["channels"]
    leads = setup.split("_")[1:]
    return bounds.predict(stages,doc["box"],{k:rows[k]["J"] for k in leads},
                          {k:rows[k]["observations"][index]["y"] for k in leads},
                          {k:rows[k]["tau"] for k in leads})


def predictions(doc,setup,stages):
    # No reference mask, chamber value, timing fit or derivative from other phases.
    return [estimate(doc,setup,i,stages) for i in range(len(transfer.times(doc)))]


@lru_cache(maxsize=1)
def truth():
    return references()


def summarize(raw,doc,setup):
    rows = []
    for result, key in zip(raw, transfer.times(doc), strict=True):
        billed = bounds.score(result,truth()[key])
        for r, item in zip(billed,result.values(),strict=True):
            hidden = list(item["hidden"].values())
            compatible = all(t["status"]=="ok" and t["compatible"] for t in hidden)
            valid = r["status"]=="ok"
            ok = valid and r["narrower"] and r["hit_H"] and compatible and not r["edge"]
            r.update(setup=setup,rr=key[0],start=key[1],stop=key[2],shape="native",H_candidate=ok,
                     tests=len(hidden),miss=sum(t["status"]=="ok" and not t["compatible"] for t in hidden),
                     hidden_bad=sum(t["status"]!="ok" for t in hidden),
                     edge_H=bool(valid and any("V" in a[:-1].split("+") for side in ("low","high")
                                               for a in item[side]["active"])),
                     indistinguishable=item["rank"]==item["nuisance_rank"])
            rows.append(r)
    return rows


def validate(payload,doc,setup,stages):
    times = transfer.times(doc)
    leads = setup.split("_")[1:]
    names = {"+".join(k) or "prior" for k in catalog.subsets(leads)}
    rows = payload["rows"]
    check(len(rows)==len(times)*len(stages)*len(names)==len(payload["detail"]),"scope")
    check({(r["rr"],r["start"],r["stop"],r["stage"],r["keep"]) for r in rows}==
          {(*t,s,k) for t,s,k in product(times,stages,names)},"incomplete subset")
    for r, detail in zip(rows,payload["detail"],strict=True):
        check(r["setup"]==setup and r["status"] in ("ok","empty","numerical") and
              all(r[k]==detail[k] for k in ("stage","keep","status")),"result")
        if r["status"]!="ok":
            check("width_H" not in r and not r["candidate"] and not r["H_candidate"],"false estimate")
            continue
        check(r["high_H"]>=r["low_H"] and r["width_H"]==r["high_H"]-r["low_H"]
              and r["width_H"]==2*r["width_LV"], "interval width")
        check(not r["candidate"] or (r["both"] and r["H_candidate"]),"selection")
        check(detail["low"]["value"]==r["low_H"] and detail["high"]["value"]==r["high_H"], "endpoints")
        for side in ("low","high"):
            ep = detail[side]
            check(ep["x"][0]==ep["value"] and len(ep["x"])==len(detail["columns"]), "witness")


def products(doc,setup,stages):
    raw = predictions(doc,setup,stages)
    batch = dict(rows=summarize(raw,doc,setup), detail=[v for part in raw for v in bounds.pack(part)])
    validate(batch,doc,setup,stages)
    return batch


def design(docs):
    jobs = []
    for key, doc in docs.items():
        for setup in doc["setups"]:
            jobs.append(dict(id=key+"_"+setup, group=key, setup=setup))
    return dict(study="V_inverse",inputs={k:h(d) for k,d in docs.items()},tasks=jobs,
                implementation=sha(Path(__file__)),rules=STAGES,control=MODES,
                modules={f.name:sha(f) for f in HERE.parent.glob("*.py")},
                dependencies=sha(HERE.parent/"inputs.sha256"))


def protocol_stages(key):
    return STAGES if key.endswith("_archive") else catalog.STAGES


def reports(path,key,doc,rows):
    dest = path/key
    dest.mkdir(exist_ok=True)
    bycase, scores = {}, []
    for row in rows:
        bycase.setdefault(row["setup"],[]).append(row)
    for case,block in bycase.items():
        for r in bounds.summary(block):
            sub = [v for v in block if v["keep"]==r["keep"] and v["stage"]==r["stage"]]
            scores.append(dict(setup=case,**r,H_pass=sum(v["H_candidate"] for v in sub),
                               tests=sum(v["tests"] for v in sub),miss=sum(v["miss"] for v in sub),
                               edge_H=sum(v["edge_H"] for v in sub),
                               hidden_bad=sum(v["hidden_bad"] for v in sub)))
    products = {"analysis.csv":rows,"summary.csv":scores,"ablation.csv":list(bounds.ablations(rows)),
                "pads.csv":list(transfer.contrasts(rows))}
    for file,items in products.items():
        write(dest/file,table(items))
    write(dest/"protocol.json",encode(doc))
    return {f:sha(dest/f) for f in [*products,"protocol.json"]}


def solve(fields,solutions):
    receipt = read(PRIVATE/"iv/verified.json")
    file = PRIVATE/"iv/electrical.json"
    check(sha(file)==receipt["tables"][file.name], "changed observation")
    y = read(file)
    docs = {group_id(t):protocol(*t,fields,solutions,y) for t in TRIALS}
    plan = design(docs)
    version = q.validate_plan(plan)
    path = OUT/version
    def work(t,tmp,tick):
        group = t["group"]
        data = products(docs[group],t["setup"],protocol_stages(group))
        file = tmp/"proof.gz"
        write(file,gzip.compress(encode(data),compresslevel=3,mtime=0))
        return dict(sha=sha(file),attempt=tmp.name,rows=len(data["rows"]))
    def load(t,p):
        check(p["attempt"] in ("try1","try2"), "attempt")
        file = path/t["id"]/p["attempt"]/"proof.gz"
        check(p["sha"]==sha(file),"cache")
        data = json.loads(gzip.decompress(file.read_bytes()))
        check(p["rows"]==len(data["rows"]),"count")
        validate(data,docs[t["group"]],t["setup"],protocol_stages(t["group"]))
        return data["rows"]
    print("V inverse",version,len(plan["tasks"]),"tasks",flush=True)
    _, state = q.execute(OUT,plan,work,load,limit_s=48*3600)
    check(set(state.values())=={"ok"} and design(docs)==plan, "inverse interrupted")
    checks, count, numerical = {}, 0, 0
    for key,doc in docs.items():
        rows = []
        for t in plan["tasks"]:
            if t["group"]==key:
                rows.extend(load(t,record(path,t["id"],version)))
        n = len(transfer.times(doc))*44*len(protocol_stages(key))
        check(len(rows)==n, "missing combinations")
        checks[key]=reports(path,key,doc,rows)
        count+=len(rows)
        numerical+=sum(r["status"]=="numerical" or r["hidden_bad"]>0 for r in rows)
    closed = dict(sha=version,program=fields.version,rows=count,numerical=numerical,groups=checks)
    write(path/"complete.json",encode(closed))
    print("complete",version,count,"numerical",numerical,flush=True)
    return closed
