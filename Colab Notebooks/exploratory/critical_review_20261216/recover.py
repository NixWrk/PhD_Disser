"""KR3: independent recovery from committed raw answers. No FEM or parameter fitting."""
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ES = HERE.parent/"electrode_search_20261215"
II = ES/"refinement"
III = ES/"arm_series/electric"
SK = HERE.parent/"hidden_ct_20261215"
SC = HERE.parent/"scorpion_20261214"
VERSIONS = {
    ES/"series": "33a951b3ebe19fbf22df80770667cddccecdfbc709595c185d6eeca083b997bc",
    II: "19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36",
    III: "b811bed3d7a3c024d6b0cb9e490fb55dd83bcfd5c83e420720426171cdad2fd8"}
SRC = [p/"private/runs"/v for p,v in VERSIONS.items()]
STATES = [(1,"inherit"),(1,"fresh"),(2,"inherit"),(2,"fresh")]
MATERIALS = "near_I near_V distal_rest join other_soft lung bone heart fat arm_bone arm_fat".split()
FILES = {}
OUTPUT = {}
REFERENCE = "reference_soft"

def require(ok, label="mismatch"):
    if not ok: raise ValueError(label)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def rows(f):
    b = f.read_bytes().replace(b"\r\n", b"\n")
    FILES[f.relative_to(HERE.parent).as_posix()] = hashlib.sha256(b).hexdigest()
    return csv.DictReader(io.StringIO(b.decode("utf-8-sig")))

def save(name, table):
    require(len(table)>0)
    buf = io.StringIO()
    w = csv.DictWriter(buf,fieldnames=table[0],lineterminator="\n")
    w.writeheader()
    for row in table:
        require(row.keys()==table[0].keys(),"schema")
        for v in row.values():
            if isinstance(v,(float,np.floating)):require(np.isfinite(v),"nonfinite")
        w.writerow(row)
    data = buf.getvalue().encode()
    file = HERE/name
    if not file.exists():
        with file.open("xb") as f:f.write(data)
    require(file.read_bytes().replace(b"\r\n",b"\n")==data,"changed "+name)
    OUTPUT[name] = hashlib.sha256(data).hexdigest()

def decoded(p, task, ver):
    dest = p/task["id"]
    f = dest/"accepted.json"
    rec = read(f)
    require(rec["id"]==task["id"] and rec["version"]==ver and not (dest/"rejected.json").exists(), "identity")
    payload=rec["payload"]
    canonical=(json.dumps(payload,allow_nan=False,ensure_ascii=False,sort_keys=True,separators=(',',':'))+"\n").encode()
    require(hashlib.sha256(canonical).hexdigest()==rec["sha256"],"payload checksum")
    attempt,=[x.parent for x in dest.glob("try*/checked.json") if sha(x)==sha(f)]
    req=read(attempt/"input.json")
    raw=read(attempt/"response.json")
    require(sha(attempt/"input.json")==payload["input_sha"]==raw["input_sha"] and
            raw["id"]==task["id"] and req["device"]=="Scorpion" and req["frequency"]==100000,"source")
    return payload,raw,req,sha(f)

def fields(case,raw,data,mode,profile):
    n=len(case["leads"])
    require(data["subject"]==case["subject"] and data["leads"]==case["leads"] and data["mode"]==mode)
    require(raw["T"]==data["T"] and raw["qc"]==data["qc"] and data["rho"]==profile[mode])
    t=np.array(raw["T"])
    j=np.asarray(raw["J"]).reshape(n,len(profile[mode]))
    require(t.shape==(2*n,2*n) and np.isfinite(t).all() and np.isfinite(j).all() and
            np.array_equal(j,data["J"]) and np.linalg.eigvalsh((t+t.T)/2).min()>0,"field")
    qc=data["qc"]
    require(qc["factorizations"]==1 and qc["right_hand_sides"]==2*n)
    res,rec=qc["system_relative_residual"],qc["reciprocity_ohm"]
    require(0<=res<1e-7 and 0<=rec<1e-7 and np.max(np.abs(t-t.T))<1e-7)
    return t[1::2,::2].diagonal().copy(),j,res,rec

def recover():
    # Key format (setup, active shape/material, grid, integration, mode).
    tables=[]
    reports=[]
    for num,p in enumerate(SRC,1):
        plan=read(p/"plan.json")
        ctrl=read(p/"status.json")
        require(sha(p/"plan.json")==p.name==ctrl["version"] and plan["frequency"]==100000 and plan["device"]=="Scorpion")
        if num==3:
            require(plan["parts"]==MATERIALS and plan["second"]["version"]==SRC[1].name and plan["origin"]==SRC[0].name)
        require(set(ctrl["jobs"])==set(t["id"] for t in plan["tasks"]))
        table={}
        checks={}
        quality=[]
        def add(key,case,raw,data,mode):
            require(key not in table and not (case["subject"]=="U1" and "T3" in case["leads"]))
            z,j,res,rec=fields(case,raw,data,mode,plan["rho"])
            table[key]=(z,j)
            quality.append([res,rec])
        for t in plan["tasks"]:
            tag=t["id"]
            if t.get("hold"):
                require(num==1 and t["hold"]=="CT_cut" and ctrl["jobs"][tag]=="excluded" and
                        not (p/tag/"accepted.json").exists())
                continue
            require(ctrl["jobs"][tag]=="ok")
            data,raw,req,checks[tag]=decoded(p,t,p.name)
            l=t["level"]
            if num<3:
                base="_".join([t["subject"]]+t["leads"])
                mode=t["mode"]
                require(req["id"]==tag and req["leads"]==t["leads"] and req["rho"]==plan["rho"][mode])
                add((base,REFERENCE,l,t.get("variant","fresh"),mode),t,raw,data,mode)
            else:
                q,=req["batches"]
                require(not req["check_only"] and raw["version"]==p.name==req["version"] and
                        set(raw["answers"])==set(t["cases"])==set(data["answers"]) and
                        all(q[k]==t[k] for k in ("shape","level","material","subject","variant")))
                for item,case in zip(t["cases"],q["cases"],strict=True):
                    c=plan["physical"][item]
                    a=data["answers"][item]
                    require(all(case[k]==c[k] for k in ("id","subject","leads")) and
                            not c["hold"] and c["shape"]!="shift" and c["shape"]==t["shape"] and
                            c["material"]==t["material"] and c["base"]=="_".join([c["subject"]]+c["leads"]))
                    require(set(a["modes"])==set(raw["answers"][item])=={"base","heart_down"})
                    for mode in a["modes"]:
                        reply=raw["answers"][item][mode]
                        require(reply["leads"]==c["leads"] and reply["rho"]==plan["rho"][mode]==req["rho"][mode])
                        add((c["base"],c["shape"]+"_"+c["material"],l,t["variant"],mode),c,reply,a["modes"][mode],mode)
        count=[151,268,3848][num-1]
        require(len(table)==count and len(checks)==[151,268,244][num-1])
        stamp=hashlib.sha256(json.dumps(checks,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        reports.append(dict(series=num,plan=p.name,accepted_digest=stamp,batches=len(checks),
                            held=len(plan["tasks"])-len(checks),fields=count,residual=max(x for x,y in quality),
                            reciprocity_ohm=max(y for x,y in quality)))
        tables.append(table)
    save("runs.csv",reports)
    return tables
