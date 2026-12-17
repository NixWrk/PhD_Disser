"""VI. Приёмка геометрии и выбор одного задания. Решатель не вызывается."""
from pathlib import Path
from collections import Counter
import csv
import numpy as np
from pack6 import grid_info, HOME, digest, check, sha, loadmat, kernel, proposals, encode
import materials6
import pack6
import passive6
import remap6
from size.protocol6 import ANCHORS, POINTS, read, pinned
from design import PERSONS, rows, matrix, save

PRIVATE=HOME/"private"
EXTRA="U3_P_2026-10-22_unmarked_007"
GRIDS=[(u,"all",l) for u in PERSONS for l in (1,2) if (u,l)!=("U2",2)]
GRIDS += [("U2",k,2) for k in ("central","lateral")]

def group(u,level,leads,alternate=False):
    if (u,level)!=("U2",2):
        return "all"
    if alternate:
        check(leads==["A"],"comparison grid")
        return "lateral"
    if any((k.startswith("B") and k not in ("BV60","B60")) or k in ("A14","A22","A_rev")
           for k in leads):
        return "lateral"
    return "central"

def version():
    d=read(HOME/"protocol.json")
    check(d["prepared_only"] and d["frequency_hz"]==100000 and d["device"]=="Scorpion","scope")
    check(all(sha(HOME/f)==s for f,s in d["digests"].items()),"design")
    for name,expected in zip(("sets","links","batches"),matrix(),strict=True):
        check(rows(HOME/(name+".csv"))==[{k:str(v) for k,v in x.items()} for x in expected],name)
    return digest(d)

def packets(u,g,l):
    loc,geo=grid_info(u,g,l)
    parts=read(loc/"parts.json")
    check(parts["builder"]==sha(materials6.__file__) and parts["remap_program"]==sha(remap6.__file__)
          and parts["mesh_sha"]==geo["sha"] and geo["nodes"]<=1200000,"geometric stiffness")
    report=read(loc/"pads/report.json")
    patches=proposals(u)
    sub={k:v for k,v in patches.items() if k in geo["leads"]}
    check(report["contacts"]==digest(sub) and report["program"]==sha(pack6.__file__)
          and report["sha"]==geo["sha"],"contact implementation")
    if u=="U3":
        ctrl=read(loc/"pads/passive.json")
        check(ctrl["program"]==sha(passive6.__file__) and ctrl["source"]==report["sets"][EXTRA]["sha"]
              and ctrl["parent_set"]==EXTRA and ctrl["passive"]==4,"passive")
        report["sets"][EXTRA+"_passive"]=ctrl
    return loc,geo,parts,report

def audit(u,g,l):
    loc,geo,parts,report=packets(u,g,l)
    surface=None
    records=[]
    good=[v for v in report["checked"].values() if "error" not in v]
    if l==2:
        parent=read(loc.parent/(u+"_all_L1")/"ready.json")
        check(geo["spec"]["previous"]==parent["sha"],"nested")
    for a in ANCHORS:
        if not a.startswith(u+"_"):continue
        d,record,grid=kernel.resolve(a,l,parts)
        region=kernel.file_info(d/"region.mat",record["region_sha"])
        _,surface=kernel.grid_files(grid,region,record,True)
        rel=pinned(loc/a/grid["keys"][a]/"remap.json",grid["supports"][a])
        for q in POINTS:
            ns,issues=kernel.describe(record["steps"],q)
            check(not issues,"geometry")
            err=max(abs(y["realized_ml"]-ns[0]["realized_ml"]-y["step_ml"]) for y in ns)
            for s in record["steps"]:
                item,=[z for z in s["integrations"] if z["points"]==q]
                kernel.file_info(d/item["file"],item["sha"])
            records.append(dict(person=u,group=g,level=l,anchor=a,points=q,
                nodes=geo["nodes"],elements=geo["elements"],attempts=geo["attempts"],
                min_quality=geo["quality"]["mean_ratio_minimum"],parent_rel=geo["root_rel"],
                area_rel=geo["root_surface"]["maximum_relative_area_difference"],
                leads=len(good),max_pad_error_mm2=max(v["area_error"] for v in good),
                max_centre_error_mm=max(v["transfer_error"] for v in good),
                split=rel["split"],children=rel["children"],max_change_ml=rel["max_difference_ml"],
                step_error_ml=err,mesh_sha=geo["sha"],parts_sha=parts["parts_sha"],
                region_sha=record["region_sha"]))
    for key,p in report["sets"].items():
        if "error" in p:continue
        check((p["subject"],p["level"],p["mesh_sha"])==(u,l,geo["sha"]) and p["verified"]
              and not p["shown"] and not p["approved"] and p["device"]=="Scorpion"
              and p["frequency"]==100000,"handoff")
        kernel.check_session(u,p["leads"],p["record_id"])
        ports=kernel.check_ports(p["leads"],p["ports"])
        m=loadmat(kernel.file_info(p["path"],p["sha"])["path"])
        kernel.check_pads(m,surface,len(ports))
        expected=np.kron(np.eye(len(p["leads"])),[[1,0],[0,1],[0,-1],[-1,0]])
        n=len(expected)
        check(np.array_equal(ports[:n],expected) and len(ports)==n+p.get("passive",0)
              and not np.any(ports[n:]),"lead polarity")
    print(u,g,l,len(records),len(good),flush=True)
    return report["sets"],records

def variants(work,batches):
    controls=[]
    for b in batches:
        k=b["set_id"]
        if k==EXTRA or (k=="U2_S_A" and b["level"]==2):
            alt="passive" if k==EXTRA else "overlap"
            controls.append(dict(b,batch_id=b["batch_id"]+"_"+alt,role=alt))
    return batches+controls

def summary(work,sets):
    status={(r["person"],r["lead"]):r["status"] for d in ("contacts12","contacts3")
            for r in rows(HOME/d/"status.csv")}
    check(len(status)==78,"placements")
    ready=[]
    for w in work:
        k=w["set_id"]
        u=w["person"]
        ls=w["leads"].split("+")
        indices=[status[u,name] for name in ls]
        group2=group(u,2,ls)
        msgs=[]
        for level,h in ((1,"all"),(2,group2)):
            p=sets[u,h,level][k]
            if "error" in p:msgs.append(p["error"])
            else:
                check(p["leads"]==ls and (p["record_id"] or "")==w["record_id"],"wrong placement")
        check(bool(msgs)==(any(i in ("review","missing") for i in indices) or w["role"]=="pair_pending"),
              "inconsistent geometry "+k)
        check(len(msgs) in (0,2),"missing grid")
        ready.append(dict(set_id=k,person=u,leads=w["leads"],role=w["role"],group_L2=group2,
                          evidence="+".join(indices),geometry="hold" if msgs else "checked",
                          reason="|".join(sorted(set(msgs))),electrical="not_released"))
    return ready

def ticket(b,w,sets,stamp):
    u=w["person"]
    l=b["level"]
    g=group(u,l,w["leads"].split("+"),b["role"]=="overlap")
    key=b["set_id"]+("_passive" if b["role"]=="passive" else "")
    pad=sets[u,g,l][key]
    if "error" in pad:return None
    loc=materials6.folder(u,g,l)
    return dict(batch=b,group=g,placement=key,program=stamp,parts=sha(loc/"parts.json"),pad=digest(pad))

def prepare_one(batch_id,permission=None):
    """Точное согласование набора. Без него даже подготовка запроса возвращает отказ."""
    if permission is None:
        return dict(status="blocked",reasons=["permission_missing"],request=None)
    plan=read(PRIVATE/"checked.json")
    check(plan["design"]==version() and plan["adapter"]==sha(__file__) and
          plan["kernel"]==sha(kernel.__file__) and plan["driver"]==sha(kernel.DRIVER),"audit version")
    t=plan["tickets"][batch_id]
    b=t["batch"]
    check(batch_id==b["batch_id"] and permission["batch_id"]==batch_id and
          permission["ticket_sha"]==digest(t) and permission["scope"]=="VI" and
          all(permission[k] is True for k in ("shown","approved","release")),"permission scope")
    a,l=b["anchor"],b["level"]
    loc,_,grid,report=packets(a[:2],t["group"],l)
    pad=report["sets"][t["placement"]]
    check(t["parts"]==sha(loc/"parts.json") and digest(pad)==t["pad"],"changed option")
    return kernel.prepare(a,l,b["policy"],dict(pad,approved=True,shown=True),
                          points=b["points"],external_grid=grid)

def main():
    ver=version()
    work,links,planned=matrix()
    sets={}
    logs=[]
    for spec in GRIDS:
        sets[spec],q=audit(*spec)
        logs.extend(q)
    ready=summary(work,sets)
    cases={w["set_id"]:w for w in work}
    tickets={}
    plan=variants(work,planned)
    counts=[]
    check(len(plan)==len({b["batch_id"] for b in plan}),"duplicates")
    for b in plan:
        t=ticket(b,cases[b["set_id"]],sets,ver)
        if t:tickets[b["batch_id"]]=t
    for u in PERSONS:
        for role in ("main","numerical_control","passive","overlap"):
            ids=[b["batch_id"] for b in plan if b["role"]==role and b["anchor"].startswith(u)]
            n=sum(i in tickets for i in ids)
            counts.append(dict(person=u,type=role,planned=len(ids),checked=n,hold=len(ids)-n,released=0))
    check(not any(prepare_one(k)["request"] for k in tickets),"default hold")
    save("readiness.csv",ready)
    save("mesh_checks.csv",logs)
    save("queue.csv",counts)
    save("controls.csv",plan[len(planned):])
    receipt=dict(design=ver,adapter=sha(__file__),kernel=sha(kernel.__file__),
                 driver=sha(kernel.DRIVER),tickets=tickets)
    (PRIVATE/"checked.json").write_bytes(encode(receipt))
    print("placements",Counter((v["role"],v["geometry"]) for v in ready))
    print("links available",sum(a["set_id"] in {r["set_id"] for r in ready if r["geometry"]=="checked"}
                                for a in links),"tickets",len(tickets),"released 0")

if __name__=="__main__":
    main()
