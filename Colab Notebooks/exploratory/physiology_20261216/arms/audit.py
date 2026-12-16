"""Check signed III responses against accepted payloads and the review tables."""
from sources import ARM, ES, EL, EXP, I, III, Path, check, source, digest, read, load, hashlib, json
from collections import defaultdict
import numpy as np

GRIDS = ("L1_inherit", "L1_fresh", "L2_inherit", "L2_fresh")
SHAPES = ("reference", "oval", "radius", "taper", "longer", "junction")
MATERIALS = ("soft", "mixed10", "core", "layer10", "both")
PARTS = ("near_I","near_V","distal_rest","join","other_soft","lung","bone","heart","fat","arm_bone","arm_fat")
METRICS = ("Z_ohm","Z_down_ohm","heart_step_mohm",*("J_"+k+"_ohm" for k in PARTS))
Z, H, JH = 0, 2, 10
BASE = "reference_soft"
PINS = {x["source"]:x["sha256_LF"] for x in read(EXP/"critical_review_20261216/sources.csv")}


def frozen(root, alias, filename):
    tag = alias + "/" + filename
    return read(source(root/filename,tag,PINS[tag]))


def protocol(run,alias):
    p = load(source(run/"plan.json",alias+"/plan",run.name,True))
    check((p["device"],p["frequency"])==("Scorpion",100000),"device")
    return p


def check_profile(p):
    check(tuple(p["parts"])==PARTS and set(p["rho"])=={"base","heart_down"}, "profile")
    rho = np.array(p["rho"]["base"])
    check(len(rho)==11 and all(rho>0) and all(rho[:5]==rho[0])
          and rho[6]==rho[9] and rho[8]==rho[10], "regions")
    change = np.log(p["rho"]["heart_down"]/rho)
    np.testing.assert_allclose(change, np.eye(11)[7]*(-.001),atol=1e-14,rtol=0)
    return rho


def accepted(task,p):
    packet = load(III/task["id"]/"accepted.json")
    payload = packet["payload"]
    encoded = (json.dumps(payload,ensure_ascii=False,allow_nan=False,sort_keys=True,
                          separators=(",",":"))+"\n").encode()
    check(packet["version"]==III.name and packet["id"]==task["id"] and
          hashlib.sha256(encoded).hexdigest()==packet["sha256"],"packet identity")
    check(set(task["cases"])==set(payload["answers"]), "cases")
    for key,answer in payload["answers"].items():
        v, level, s = task["variant"],task["level"],task["subject"]
        check((answer["version"],answer["id"],answer["level"],answer["integration"])==
              (III.name,key,level,v) and set(answer["modes"])==set(p["rho"]), "case")
        for mode, row in answer["modes"].items():
            leads = row["leads"]
            check((row["subject"],row["level"],row["mode"])==(s,level,mode) and
                  row["rho"]==p["rho"][mode] and len(set(leads))==len(leads), "state")
            check(0<=row["qc"]["system_relative_residual"]<1e-7 and
                  0<=row["qc"]["reciprocity_ohm"]<1e-7, "solver QC")
            base = "_".join([s,*leads])
            state = task["shape"]+"_"+task["material"]
            check(key==base+"_"+state and not (s=="U1" and "T3" in leads), "contacts")
            z = np.array(row["T"])[1::2,::2].diagonal()
            for lead,val,j in zip(leads,z,row["J"],strict=True):
                yield (base,lead), state, GRIDS.index(f"L{level}_{v}"), int(mode=="heart_down"), [val,*j]


def matrices(p):
    # For each channel and anatomy retain both signed Jacobians and both exact Z values.
    raw = defaultdict(dict)
    for task in p["tasks"]:
        if task["level"]==0:
            continue
        for key,state,g,m,values in accepted(task,p):
            a = raw[key].setdefault(state,np.full((2,12,4),np.nan))
            check(np.isnan(a[m,0,g]),"duplicate")
            a[m,:,g] = values
    states = {s+"_"+m for s in SHAPES for m in MATERIALS}
    checked = {}
    check(len(raw)==30,"channels")
    for key, group in raw.items():
        check(set(group)==states,"state coverage")
        checked[key] = {}
        for state,a in group.items():
            check(np.isfinite(a).all(),"incomplete")
            checked[key][state] = np.vstack((a[:,0],1000*(a[1,0]-a[0,0]),a[0,1:]))
    seen = set()
    for x in frozen(III,"III","analysis/mesh.csv"):
        key = (x["base"],x["channel"])
        state = x["shape"]+"_"+x["material"]
        i = METRICS.index(x["metric"])
        pos = key,state,i
        check(pos not in seen and x["id"]==x["base"]+"_"+state,"mesh ID")
        seen.add(pos)
        check(np.allclose(checked[key][state][i],[float(x[k]) for k in GRIDS],atol=1e-12,rtol=0),
              "not reproduced")
        if key[1].startswith("T") and i in (0,1,H,JH):
            check(x["eligible_L2"]=="1","reference QC")
    check(len(seen)==12600,"mesh coverage")
    return raw, {k:checked[k] for k in sorted(checked) if k[1].startswith("T")}


def control():
    p = protocol(III,"III")
    rho = check_profile(p)
    raw, channels = matrices(p)
    check(len(channels)==11,"T coverage")
    source(EL/"operators/assemble.py","III/operators")
    source(EL/"operators/diagonal.py","III/material_definition")
    v = read(source(ARM/"tables/volumes.csv","III/volumes",
                    "629d4322f34e972964e56638bfbb73f6cbc22bbda54381c77e8289c2600c959d"))
    check(len(v)==60 and all(float(x["shift_mm"])==0 and float(x["min_ratio"])>0 for x in v),"shifts")
    return rho,raw,channels


def identity(key):
    base,t = key
    s,*leads = base.split("_")
    back = any(k.startswith("R") for k in leads)
    return dict(subject=s,leads="+".join(leads),channel=t,A_present=int("A" in leads),
                caution="posterior_contour" if back else "",disputed_U2=int(back and s=="U2"))
