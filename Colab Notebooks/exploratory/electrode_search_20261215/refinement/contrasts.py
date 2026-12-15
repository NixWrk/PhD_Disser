"""Separate changes due to mesh refinement and re-integration for the same placements."""
from collections import Counter
import math
from check_first import first,base,require,encode,write


def selected():
    out=[]
    for q in base.tasks("factors"):
        if q["hold"] or q["mode"]=="arm_down":continue
        a=q["leads"]
        if (a==["A"] or (len(a)==2 and ((a[0]=="A" and a[1][0]=="T") or
                                        (a[0][0]=="T" and a[1][0]=="R")))):
            out.append(q)
    require(len(out)==67 and sum(q["mode"]=="base" for q in out)==11,"set of contrasts")
    priority=["U1_T4_R100","U2_T3_R100","U1_A","U2_A","U2_T4_R100"]
    return sorted(out,key=lambda q:(q["mode"]!="base",
                                    priority.index(q["id"]) if q["id"] in priority else 99))


def design():
    jobs=[]
    for q in selected():
        for level in (1,2):
            for variant in ("inherit","fresh"):
                suffix=f"_L{level}_{variant}"
                key=q["id"]
                after=[]
                if key!="U1_T4_R100":
                    after.append("U1_T4_R100_L2_fresh")
                if variant=="fresh":after.append(key+f"_L{level}_inherit")
                if level==2:after.append(key+"_L1_fresh")
                if q["mode"]!="base":
                    after.extend(dep+suffix for dep in q["after"])
                jobs.append(dict(q,id=key+suffix,source=key,variant=variant,control=False,level=level,after=after))
    return jobs


def measures(answers):
    """Keys include the full physical set. A measured channel is never borrowed from another set."""
    data={}
    for q in selected():
        key=q["id"]
        v=answers[key]
        for i,lead in enumerate(q["leads"]):
            s=q["subject"],"+".join(q["leads"]),lead
            def z(record):
                return record["T"][2*i+1][2*i]
            data[s+("Z_ohm",q["mode"])]=z(v)
            if q["mode"]=="base":
                for part,j in zip(base.PARTS,v["J"][i],strict=True):
                    data[s+("J_ohm",part)]=j
            else:
                ref="_".join((q["subject"],*q["leads"]))
                val=z(v)-z(answers[ref])
                if q["mode"]=="both":
                    val-=(z(answers[ref+"_arm_up"])-z(answers[ref]))
                    val-=(z(answers[ref+"_heart_down"])-z(answers[ref]))
                data[s+("delta_mohm",q["mode"])]=val*1000
    return data


def comparison(what,a,b,c):
    require(all(math.isfinite(x) for x in (a,b,c)),"nonfinite estimate")
    space,material,total=b-a,c-b,c-a
    require(math.isclose(space+material,total,rel_tol=1.e-12,abs_tol=1.e-12),"closure")
    row=dict(previous=a,inherit=b,fresh=c,mesh=space,remap=material,total=total,
             mesh_pass="",remap_pass="",total_pass="",limit_pass="",one_percent_pass="",sign_stable="",unresolved="")
    if what=="Z_ohm":
        checks=(abs(space)<=.02+.005*abs(b),abs(material)<=.02+.005*abs(c),abs(total)<=.02+.005*abs(c))
        row.update(mesh_pass=int(checks[0]),remap_pass=int(checks[1]),total_pass=int(checks[2]),
                   limit_pass=int(all(checks)),
                   one_percent_pass=int(abs(total)<=.01*abs(c)))
    else:
        stable=min(a,b,c)>0 or max(a,b,c)<0
        row.update(sign_stable=int(stable),
                   unresolved=int(not stable or max(abs(space),abs(material),abs(total))>=abs(c)))
    return row


def compare(initial,levels):
    prior=measures(initial)
    rows=[]
    for l in (1,2):
        inherited=measures(levels[l,"inherit"])
        fresh=measures(levels[l,"fresh"])
        require(prior.keys()==inherited.keys()==fresh.keys(),"incomplete grid")
        for key,a in prior.items():
            s,leads,ch,what,name=key
            flag="posterior_contour" if s=="U2" and "+R" in leads else ""
            rows.append(dict(subject=s,leads=leads,channel=ch,level=l,metric=what,parameter=name,
                             caution=flag,**comparison(what,a,inherited[key],fresh[key])))
        prior=fresh
    return rows


def finish(out,states,plan,initial,answers):
    rows=[dict(id=q["id"],state=states[q["id"]],caution=q["flag"]) for q in plan["tasks"]]
    write(out/"jobs.csv",first.table(rows),True)
    counts=dict(Counter(states.values()))
    done=counts=={"ok":268} and set(answers)==set(states)
    summary=dict(version=out.name,counts=counts,complete=done)
    notes=["# ЭС2.3г. Итог проверки сеток", "", "Версия программы и входов `"+out.name+"`.",
           "",f"Принято {counts.get('ok',0)} из 268 заданий. [Состояние](jobs.csv).",""]
    if done:
        levels={(l,v):{} for l in (1,2) for v in ("inherit","fresh")}
        for q in plan["tasks"]:levels[q["level"],q["variant"]][q["source"]]=answers[q["id"]]
        table=compare(initial,levels)
        require(len(table)==792,"comparison count")
        write(out/"comparison.csv",first.table(table),True)
        notes+=["[Разложение по источникам](comparison.csv)","","| Переход | Z₀ вне допуска из 20 | Все Z вне допуска из 118 | ΔZ с неопределённым знаком или величиной из 98 | J с таким же ограничением из 180 |","|---|---:|---:|---:|---:|"]
        summary["levels"]={}
        for l in (1,2):
            group=[r for r in table if r["level"]==l]
            summary["levels"][str(l)]=dict(
                Z_failed=sum(r["limit_pass"]==0 for r in group),
                Z_cancellation=sum(r["limit_pass"]==0 and r["total_pass"]==1 for r in group),
                Z_base_failed=sum(r["limit_pass"]==0 and r["parameter"]=="base" for r in group),
                Z_one_percent_failed=sum(r["one_percent_pass"]==0 for r in group),
                delta_unresolved=sum(r["unresolved"]==1 and r["metric"]=="delta_mohm" for r in group),
                J_unresolved=sum(r["unresolved"]==1 and r["metric"]=="J_ohm" for r in group),
                rows=dict(Counter(r["metric"] for r in group)))
            h=summary["levels"][str(l)]
            notes.append(f"| L{l-1} → L{l} | {h['Z_base_failed']} | {h['Z_failed']} | {h['delta_unresolved']} | {h['J_unresolved']} |")
        notes+=["","Учитываются обе составляющие изменения Z и их сумма. Один канал может входить в несколько сочетаний. Строки не являются независимыми наблюдениями.",
                "", "У1 ТЕПС‑3 исключена. У2 с задней сборкой имеет спорный контур. Изменение свойств сердца при фиксированной форме не даёт оценки ударного объёма. Переход к серии III программой не предусмотрен."]
    else:
        notes+=["Серия не завершена. Итог о сходимости делать нельзя."]
    write(out/"result.md",("\n".join(notes)+"\n").encode(),True)
    write(out/"summary.json",encode(summary),True)
    print(summary,flush=True)
    return 0 if done else 3 if counts.get("paused") else 2
