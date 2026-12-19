"""Оценка остатка по незавершённым сеткам. Время в секундах, без сбоев."""
from probe import OUT, FIELD, LEDGER, QUEUE, read
import statistics as stats


def timing(wd):
    rows=(wd/"console.log").read_text(errors="ignore").splitlines()
    start=float(next(s for s in rows if s.startswith("FACTORED ")).split()[1][:-1])
    trial=read(wd/"pass.json")
    return (trial["new"]-start)/(258 if trial["case"]==189 else trial["count"])


def estimate():
    job=read(LEDGER/"queue.json",QUEUE)
    plan=read(FIELD/"plan.json",job["plan"])
    cost={}
    for c in (1,2):
        one=timing(OUT/"gpuonly"/f"g{c}_189_1")
        three=timing(OUT/"gpu1"/f"g{c}_182_2")
        cost[c]=[0,one,(one+three)/2,three]
    setup={}
    sizes={"U1_R1":1078,"U1_R2":258,"U2_R1":994,"U2_R2":854}
    for b in plan["groups"]:
        if b["group"]!="approx":continue
        for p in (FIELD/"_jobs"/b["id"]).glob("*/console.log"):
            for line in p.read_text(errors="ignore").splitlines():
                if line.startswith("FACTORED "):
                    setup.setdefault((b["anchor"][:2],b["level"]),[]).append(float(line.split()[1][:-1]))
    # Последнее полное измерение по каждой сетке под текущей нагрузкой.
    observed={}
    for b in plan["groups"]:
        if b["group"]!="approx":continue
        for p in (FIELD/"_jobs"/b["id"]).glob("*/console.log"):
            if not (p.parent/"local7.m").exists():continue
            log=p.read_text(errors="ignore").splitlines()
            marks=[s.split() for s in log if s.startswith("VII ")]
            if not marks:continue
            first=float(next(s for s in log if s.startswith("FACTORED ")).split()[1][:-1])
            channels=len(read(FIELD/b["batch_ids"][0]/"approx/request.json")["leads"])
            rate=(float(marks[-1][-1][:-1])-first)/int(marks[-1][-2])
            observed.setdefault((b["anchor"][:2],channels),[]).append(rate)
    print("seconds per state under load", {k:round(stats.median(v),3) for k,v in observed.items()})
    todo=[]
    for b in plan["groups"]:
        if b["group"]!="approx":continue
        missing=[s for s in b["batch_ids"] if not (FIELD/s/"approx/accepted.json").exists()]
        if not missing:continue
        req=read(FIELD/missing[0]/"approx/request.json")
        a=b["anchor"]
        todo.append((len(req["leads"]),stats.median(setup[a[:2],b["level"]]),a,sizes[a]*len(missing)/4))
    print("seconds per state",cost,len(todo),"meshes")
    for factor,slots in [(1.,[1]*4+[2]),(1.35,[1]*4+[2]),(1.6,[1]*3+[2])]:
        finish=[0.]*len(slots)
        for leads,prep,anchor,states in todo:
            k=finish.index(min(finish))
            finish[k]+=prep+16+states*cost[slots[k]][leads]*(factor if anchor.startswith("U2") else 1.)
        print("U2 factor",factor,"workers",len(slots),"hours",round(max(finish)/3600,2))

if __name__=="__main__":estimate()
