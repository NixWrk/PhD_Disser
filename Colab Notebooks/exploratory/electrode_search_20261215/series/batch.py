"""Default is a read-only input check and schedule. Running fields requires a separate verb and digest."""
import argparse
from collections import Counter
import csv
import io
import os
from pathlib import Path
import shutil
import sys
import uuid

import numpy as np
from queue_ctl import (encode,read,require,write,lock,execute,validate_plan,digest,room,supervised)
from experiment import (HERE,PAIRED,ROOT,DATA,WORK,PARTS,S,STEP,KERNEL,ARCHIVE,SHA,PROFILE,
                        OLD_TABLE,MODES,properties,prepare,sha,replay,validate,frozen_controls,tasks)

PRIVATE=HERE/"private"
CACHE=PRIVATE/"input"
RUNS=PRIVATE/"runs"
BOUNDARY=KERNEL.with_name("trkg4_cem_contact_matrix.m")
CODES=[HERE/name for name in ("batch.py","queue_ctl.py","experiment.py","shoulders.py","unattended.py","contact_set.m",
        "solve_one.m","series_inputs.m","check_supports.m")]
CODES+=[PAIRED/name for name in ("arm_faces.m","pads.py","report.py","run.py")]
CODES+=[KERNEL,BOUNDARY,KERNEL.with_name("trkg4_file_sha256.m"),PAIRED.parents[1]/"scorpion_20261214/limits.py"]


def table(rows):
    sink=io.StringIO()
    w=csv.DictWriter(sink,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return sink.getvalue().encode()


def design():
    records=[]
    for q in tasks("factors"):
        records.append(dict(id=q["id"],subject=q["subject"],level=q["level"],
            leads="+".join(q["leads"]),mode=q["mode"],active_edge="heart" if 7 not in MODES[q["mode"]] else "",
            block="pilot" if q["control"] else ("base" if q["mode"]=="base" else "factors"),
            prerequisite=" ".join(q["after"]),exclusion=q["hold"],caution=q["flag"],
            status="design_only"))
    return table(records)


def protocol(real):
    jobs=tasks("factors" if real else "replay")
    plan=dict(device="Scorpion",frequency=100000,level=0 if real else "L0,L1,L2",
              geometry=ARCHIVE,registry=SHA,profile=PROFILE,old_table=OLD_TABLE,
              program={p.name:sha(p) for p in CODES},tasks=jobs,
              kind="model_L0" if real else "saved_checks_only")
    files={}
    if real:
        require((HERE/"design.csv").read_bytes()==design(),"design table")
        plan["rho"]={m:properties(m) for m in MODES}
        exe=shutil.which("matlab")
        require(bool(exe),"MATLAB unavailable")
        plan["matlab_sha256"]=sha(exe)
        for s in S:
            files[s],checks=prepare(s,CACHE)
            print(s,len(checks),"contacts checked",flush=True)
        plan["inputs"]={s:{k:v["sha"] for k,v in entry.items()} for s,entry in files.items()}
    else:
        plan["saved"]={q["id"]:sha(WORK/(q["subject"]+"_L"+str(q["level"]))/
            ("TEPC"+q["leads"][1][1:]+"_active.json")) for q in jobs}
    return plan,files


def description(s,files):
    return dict(subject=s,root=str(ROOT),files=files[s],device="Scorpion",frequency=100000,level=0,
                arm_code=sha(PAIRED/"arm_faces.m"),contact_code=sha(HERE/"contact_set.m"),
                boundary_code=sha(BOUNDARY),kernel=sha(KERNEL))


def launch(tmp,stage,info,beat):
    require(stage in {"check_supports","solve_one"},"MATLAB entry")
    plan=tmp/"input.json"
    write(plan,encode(info))
    stamp=sha(plan)
    log=tmp/"matlab.log"
    env=dict(os.environ)
    for k,name in [("MATLAB_PREFDIR","prefs"),("TEMP","temp"),("TMP","temp")]:
        folder=tmp/name
        folder.mkdir(exist_ok=True)
        env[k]=str(folder)
    def quote(path):return "'"+str(path).replace("'","''")+"'"
    line=f"addpath({quote(HERE)});{stage}({quote(plan)});"
    command=[shutil.which("matlab"),"-wait","-logfile",str(log),"-batch",line]
    code=supervised(command,ROOT,env,1800,beat)
    text=log.read_text(encoding="utf-8",errors="replace") if log.exists() else ""
    if code and (not text or "license checkout failed" in text.lower() or "license manager error" in text.lower()):
        raise OSError("MATLAB startup failed, see private log")
    require(code==0 and sha(plan)==stamp,"MATLAB failure or changed input")
    return stamp,text


def supports(files,version,allow_cache=False):
    with lock(RUNS):
        receipt=CACHE/(version+".json")
        if allow_cache and receipt.is_file():
            saved=read(receipt)
            log=PRIVATE/saved["folder"]/"matlab.log"
            if log.is_file() and saved["version"]==version and saved["log"]==sha(log):
                return
        require(not room(RUNS),"resources occupied")
        folder=PRIVATE/("check_"+uuid.uuid4().hex[:10])
        folder.mkdir()
        entries=[]
        for s in S:
            records=[{k:t[k] for k in ("subject","leads")} for t in tasks("base")
                     if t["subject"]==s and not t["hold"]]
            entries.append(dict(description(s,files),cases=records))
        _,text=launch(folder,"check_supports",entries,lambda:None)
        expected="CONTACT_CHECK "+" ".join(str(len(v["cases"])) for v in entries)
        require(expected in text,"unexpected support count")
        write(receipt,encode(dict(version=version,folder=folder.name,log=sha(folder/"matlab.log"),
                                  check=expected)),True)
        print(expected,"no fields",flush=True)


def worker(plan,files):
    def work(q,tmp,beat):
        require(all(sha(p)==plan["program"][p.name] for p in CODES),"program changed during job")
        require(sha(shutil.which("matlab"))==plan["matlab_sha256"],"MATLAB changed")
        info=dict(description(q["subject"],files),id=q["id"],leads=q["leads"],rho=plan["rho"][q["mode"]])
        stamp,_=launch(tmp,"solve_one",info,beat)
        result=read(tmp/"response.json")
        require(result["id"]==q["id"] and result["input_sha"]==stamp,"misattributed output")
        return dict(subject=q["subject"],leads=q["leads"],mode=q["mode"],level=0,rho=info["rho"],
                    T=result["T"],J=np.asarray(result["J"]).reshape(len(q["leads"]),9).tolist(),
                    qc=result["qc"],input_sha=stamp)
    return work


def contrast(z,j,mode):
    """mΩ. Differentiate the three distal subregions as one simultaneous change."""
    if mode=="both":
        return 1000*(z["both"]-z["heart_down"]-z["arm_up"]+z["base"])
    if mode=="central":
        return 1000*((z["arm_up"]-z["arm_down"])/2-STEP*sum(j[:3]))
    return 1000*(z[mode]-z["base"])


def report(out,states,plan,stage):
    counts=Counter(states.values())
    done=counts["ok"]>0 and counts["ok"]+counts["excluded"]==len(states)
    stamp="complete_with_exclusions" if done and counts["excluded"] else ("complete" if done else "incomplete")
    records=[]
    answers={}
    for q in plan["tasks"]:
        key=q["id"]
        if key not in states:continue
        row=dict(id=key,state=states[key],reason=q.get("hold",""),caution=q.get("flag",""))
        if states[key]=="blocked":
            row["reason"]=" ".join(d for d in q["after"] if states[d]!="ok")
        if states[key]=="rejected":
            row["reason"]=read(out/key/"rejected.json")["reason"].replace("\n"," ")[:250]
        records.append(row)
        if states[key]=="ok":
            checked=read(out/key/"accepted.json")
            payload=checked["payload"]
            require(checked["id"]==key and checked["version"]==out.name and
                    checked["sha256"]==digest(encode(payload)), "changed after acceptance")
            answers.setdefault((q["subject"],tuple(q["leads"]),q["level"]),{})[q["mode"]]=payload
    write(out/(stage+"_status.csv"),table(records),True)
    fields=[]
    changes=[]
    for (s,leads,l),cases in answers.items():
        for i,channel in enumerate(leads):
            z={m:v["T"][2*i+1][2*i] for m,v in cases.items()}
            key=dict(subject=s,leads="+".join(leads),level=l,channel=channel)
            for m,v in cases.items():
                fields.append(dict(**key,mode=m,Z_ohm=z[m],**dict(zip(PARTS,v["J"][i])),
                    edge="heart" if 7 not in MODES[m] else "",
                    contour="review" if s=="U2" and any(lid.startswith("R") for lid in leads) else "",
                    status=plan["kind"]))
            if "base" not in cases:continue
            for m in [*MODES,"central"]:
                required={"central":{"arm_up","arm_down"},"both":{"arm_up","heart_down","both"}}.get(m,{m})
                if m=="base" or not required<=z.keys():continue
                delta=contrast(z,cases["base"]["J"][i],m)
                require(np.isfinite(delta),"nonfinite difference")
                changes.append(dict(**key,effect=m,value_mohm=delta,
                    contour="review" if s=="U2" and any(lid.startswith("R") for lid in leads) else "",
                    status=plan["kind"]))
    for name,rows in [("fields",fields),("changes",changes)]:
        write(out/(stage+"_"+name+".csv"),table(rows) if rows else b"",True)
    summary=dict(stage=stage,result=stamp,counts=dict(counts),rows=len(fields),changes=len(changes),
                 source=plan["kind"],version=out.name)
    write(out/(stage+"_summary.json"),encode(summary),True)
    brief=["# Итог серии "+stage,"",("Все доступные задания проверены." if done else "**Серия не завершена.**"),
           f"Заданий {len(states)}. Принято {counts['ok']}. Исключено до запуска {counts['excluded']}.",
           f"Строк по каналам {len(fields)}. Разностей {len(changes)}.",""]
    if plan["kind"]=="saved_checks_only":
        brief+=["Повторно проверены сохранённые ответы. Новых электрических решений нет."]
    elif plan["kind"]=="test":
        brief+=["Технический тест очереди. Числа для исследования непригодны."]
    else:
        brief+=["Только исходная сетка L0. Сходимость изменений импеданса не установлена.",
                "Опорное ρ сердца находится на верхней границе. Знак изменения ρ сердца в опыте отрицательный.",
                "Чувствительность к ρ сердца не определяет изменение объёма левого желудочка."]
    flagged=sum(r["state"]=="ok" and bool(r["caution"]) for r in records)
    if flagged:
        brief+=[f"У2, правая задняя сборка. {flagged} заданий зависят от спорного участка поверхности. Рассматривать отдельно."]
    if counts["excluded"]:
        brief+=["У1, ТЕПС‑3. Для плечевых контактов не видна верхняя граница кожи. Все зависимые варианты исключены."]
    reasons={"failed":"исчерпаны попытки","blocked":"не пройдены предыдущие задания","rejected":"отказ проверки",
             "invalid":"нарушена целостность","paused":"остановка по ресурсам, сроку или STOP","pending":"ожидает"}
    for r in records:
        if r["state"] not in ("ok","excluded"):
            brief+=[f"- {r['id']} — {reasons.get(r['state'],r['state'])} {r['reason']}".rstrip()]
    brief+=["",f"[Состояние заданий]({stage}_status.csv) · [Значения по каналам]({stage}_fields.csv) · [События](events.jsonl)",
            "",f"Версия входов и программ `{out.name}`."]
    write(out/(stage+"_report.md"),("\n".join(brief)+"\n").encode(),True)
    print(summary,flush=True)
    return 0 if done else (3 if counts["paused"] else 2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",nargs="?",default="ready",choices=["ready","supports","replay","pilot","base","factors"])
    parser.add_argument("--version")
    args=parser.parse_args()
    action=args.action
    old=frozen_controls()
    plan,files=protocol(action!="replay")
    version=validate_plan(plan)
    print("PLAN",version,flush=True)
    if action=="ready":
        for stage in ("pilot","base","factors"):
            block=tasks(stage)
            print(stage,len(block),"excluded",sum(bool(t["hold"]) for t in block))
        return 0
    if action=="supports":
        supports(files,version)
        return 0
    if action=="replay":
        work=lambda q,tmp,beat:replay(q)
        resource=None
    else:
        if args.version!=version:
            print("Wrong or missing version. Electrical series not started.",file=sys.stderr)
            return 2
        if (RUNS/"STOP").exists():return 3
        supports(files,version,allow_cache=True)
        work=worker(plan,files)
        resource=room
    select={q["id"] for q in tasks(action)}
    with lock(PRIVATE/"report_lock"):
        out,states=execute(RUNS,plan,work,lambda q,v:validate(q,v,old),resource=resource,select=select)
        return report(out,states,plan,action)


if __name__=="__main__":
    sys.exit(main())
