"""One serial MATLAB worker. Checks, historical controls and study run use distinct commands."""
import argparse
from collections import Counter
import contextlib
from datetime import datetime,timezone,timedelta
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import uuid
import psutil

from catalog3 import (HERE,PRIVATE,RUNS,II,II_OUT,series,queue,first,dry_plan,schedule,protocol,
                      registered,programs,validate_plan,read,write,encode,require,sha,pinned)
from accept3 import header,normalize,validate,committed,collect,gate

HOUR=3600
MOSCOW=timezone(timedelta(hours=3))


def room(root):
    return queue.room(root) or ("memory" if psutil.virtual_memory().available<=25*2**30 else "")


def invoke(tmp,info,beat):
    request=tmp/"input.json"
    write(request,encode(info))
    stamp=sha(request)
    env=dict(os.environ)
    scratch=PRIVATE/"temp"/uuid.uuid4().hex[:12]
    for k,name in [("MATLAB_PREFDIR","prefs"),("TEMP","tmp"),("TMP","tmp")]:
        folder=scratch/name
        folder.mkdir(parents=True,exist_ok=True)
        env[k]=str(folder)
    def quote(path):return "'"+str(path).replace("'","''")+"'"
    line=f"addpath({quote(HERE)});arm_field({quote(request)});"
    log=tmp/"matlab.log"
    command=[shutil.which("matlab"),"-wait","-logfile",str(log),"-batch",line]
    code=queue.supervised(command,series.ROOT,env,HOUR,beat)
    text=log.read_text(encoding="utf-8",errors="replace") if log.exists() else ""
    if code and (not text or "license checkout failed" in text.lower() or "license manager error" in text.lower()):
        raise OSError("MATLAB startup failed")
    require(code==0 and sha(request)==stamp,"MATLAB failure or changed request")
    return stamp,text


def supports(plan,inputs,version):
    with queue.lock(RUNS):
        require(not room(RUNS) and not (RUNS/"STOP").exists(),"busy or stopped")
        d=PRIVATE/("supports_"+uuid.uuid4().hex[:12])
        d.mkdir()
        entries=[q for q in plan["tasks"] if q["material"]=="soft" and q["variant"]=="fresh"]
        count=sum(len(q["cases"]) for q in entries)
        require(len(entries)==26 and count==194,"support coverage")
        info=header(plan,entries,version,inputs,check_only=True)
        stamp,text=invoke(d,info,lambda:None)
        require("ARM_SUPPORTS 26 194" in text.splitlines() and not (d/"response.json").exists(),"contact check")
        receipt=dict(version=version,folder=d.name,request=stamp,log=sha(d/"matlab.log"))
        write(PRIVATE/(version+"_supports.json"),encode(receipt),True)
        print("ARM_SUPPORTS 26 194",flush=True)


def check_supports(version,plan,inputs):
    rec=read(PRIVATE/(version+"_supports.json"))
    d=PRIVATE/rec["folder"]
    entries=[q for q in plan["tasks"] if q["material"]=="soft" and q["variant"]=="fresh"]
    require(rec["version"]==version and d.resolve().parent==PRIVATE.resolve() and
            (d/"input.json").read_bytes()==encode(header(plan,entries,version,inputs,check_only=True)) and
            sha(d/"input.json")==rec["request"] and sha(d/"matlab.log")==rec["log"] and
            "ARM_SUPPORTS 26 194" in (d/"matlab.log").read_text(encoding="utf8",errors="replace").splitlines(),
            "run supports first")


def output_status(out,plan,states,stage,*,message="",complete=False,summary=None):
    rows=[dict(batch=q["id"],n_sets=len(q["cases"]),state=states.get(q["id"],"pending"))
          for q in plan["tasks"]]
    info=dict(version=out.name,stage=stage,message=message,complete=complete,
              batches=dict(Counter(r["state"] for r in rows)),
              accepted_fields=sum(2*r["n_sets"] for r in rows if r["state"]=="ok"))
    if summary is not None:info["analysis"]=summary
    write(out/"batches.csv",first.table(rows),True)
    write(out/"summary.json",encode(info),True)
    print(info,flush=True)


def historical_rows(legacy):
    rows=[]
    for s in ("U1","U2"):
        a,b=[legacy[s+"_A_reference_"+m] for m in ("soft","mixed10")]
        z1,z2=a["Z_ohm"][0],b["Z_ohm"][0]
        rows.append(dict(subject=s,Z0_ohm=z1,Z_mix_ohm=z2,delta_ohm=z2-z1,
                         heart0_mohm=a["heart_step_mohm"][0],heart_mix_mohm=b["heart_step_mohm"][0]))
    return rows


def run(plan,inputs):
    version=validate_plan(plan)
    check_supports(version,plan,inputs)
    def work(q,tmp,beat):
        require(programs()==plan["programs"] and sha(shutil.which("matlab"))==plan["software"]["matlab"],
                "program or MATLAB changed")
        job=header(plan,[q],version,inputs)
        stamp,_=invoke(tmp,job,beat)
        return normalize(q,read(tmp/"response.json"),plan,version,stamp)
    def accept(q,value):
        validate(q,value,plan,version)
    with queue.lock(PRIVATE/"report"):
        jobs=plan["tasks"]
        for n,stage in [(4,"historical"),(12,"reference"),(len(jobs),"study")]:
            chosen=jobs[:n]
            ids={q["id"] for q in chosen}
            out,states=queue.execute(RUNS,plan,work,accept,resource=room,wait_s=HOUR,attempts=2,
                                     limit_s=42*HOUR,select=ids)
            if set(states.values())!={"ok"}:
                output_status(out,plan,states,stage,message="incomplete section")
                if "paused" in states.values():return 3
                if stage!="study":return 2
            records,legacy=collect(out,plan,inputs,chosen,states)
            require(len(legacy)==4,"historical controls incomplete")
            write(out/"legacy.csv",first.table(historical_rows(legacy)))
            if stage=="reference" and not gate(out,records,plan["physical"]):
                output_status(out,plan,states,stage,message="reference tolerance exceeded")
                return 2
            if stage!="study":output_status(out,plan,states,stage)
        from analysis3.results3 import summarize
        complete=len(records)==1920 and set(states.values())=={"ok"}
        if records:
            dest=out/"analysis" if complete else out/("partial_"+uuid.uuid4().hex[:10])
            dest.mkdir(exist_ok=True)
            result=summarize(dest,records)
            complete=complete and result.get("complete") is True and result.get("accepted")==1920
        else:result=None
        output_status(out,plan,states,"study",complete=complete,summary=result)
        return 0 if complete else 2


def worker_status(out,plan,start,*,final=False):
    """Update a human-readable snapshot. Never use timing as an acceptance rule."""
    status=out/"status.json"
    if not status.exists():return
    state=read(status)
    if state["version"]!=out.name:return
    current=state["latest"]
    jobs=plan["tasks"]
    done=[q for q in jobs if state["jobs"].get(q["id"])=="ok"]
    counts=Counter(state["jobs"].values())
    n=sum(2*len(q["cases"]) for q in done)
    now=datetime.now(MOSCOW)
    message=["# Серия III. Выполнение заданий", "", "Состояние на "+now.strftime("%d.%m.%Y %H:%M:%S")+" мск.",
             "",f"Принято {n} из 3848 электрических решений. Полных групп {len(done)} из 244.",
             "",f"Последнее событие `{current['id']}` • `{current['state']}`.",
             "",f"Приостановлено {counts['paused']}. Не прошли проверку {counts['rejected']+counts['invalid']}. "
             f"Технических отказов {counts['failed']}. Заблокировано {counts['blocked']}."]
    if status.exists() and n>=136 and not final and current["state"]=="running":
        rate=(time.time()-start)/n
        end=now+timedelta(seconds=max(0,(3848-n)*rate))
        message+=["","При сохранении средней скорости ориентир окончания — "+end.strftime("%d.%m.%Y %H:%M")+" мск. "
                  "Очередь выполняет разные по длительности группы."]
    if final:
        f=out/"summary.json"
        success=f.exists() and read(f).get("complete") and n==3848
        message+=["", "Итог проверен. [Результаты](analysis/result.md)." if success else
                  "Выполнение остановлено. Проверить состояние заданий и журнал."]
    message+=["","[События](events.jsonl) · [Подробности](status.json)",
              "", "Первые восемь решений проверяют прежние результаты. Группа учитывается после приёмки всех её каналов и обоих режимов."]
    write(out/"progress.md",("\n".join(message)+"\n").encode(),True)


def autonomous(version):
    require(version and len(version)==64 and all(c in "0123456789abcdef" for c in version),"digest required")
    command=[sys.executable,"-B","-u","-X","utf8",str(HERE/"run_arms.py"),"run","--version",version]
    out=RUNS/version
    with queue.lock(PRIVATE/"supervisor"):
        plan=None
        def snapshot(final=False):
            nonlocal plan
            try:
                if plan is None and (out/"plan.json").exists():plan=pinned(out/"plan.json",version)
                if plan and (out/"events.jsonl").exists():
                    with (out/"events.jsonl").open(encoding="utf-8") as f:
                        import json
                        first_event=json.loads(f.readline())["time"]
                    worker_status(out,plan,first_event,final=final)
            except Exception:
                traceback.print_exc()
        for restart in range(3):
            if restart:time.sleep(60*restart)
            if (RUNS/"STOP").exists():
                snapshot(True)
                return 3
            try:code=queue.supervised(command,HERE,dict(os.environ),46*HOUR,snapshot)
            except TimeoutError:code=124
            with (PRIVATE/"supervisor/history.log").open("a",encoding="utf-8") as f:
                f.write(f"{time.time():.0f} {version} {restart+1} {code}\n")
            if code in (0,2):break
        snapshot(True)
        return code


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",nargs="?",default="design",
                        choices=["design","geometry","ready","supports","run","autonomous"])
    parser.add_argument("--version")
    a=parser.parse_args()
    if a.stage=="design":
        jobs,physical=schedule(dry_plan())
        print("Design",len(jobs),len(physical),sum(len(q["cases"])*2 for q in jobs))
        return 0
    if a.stage=="geometry":
        jobs,_,_,inputs=registered()
        print("Geometry verified",len(jobs),queue.digest(encode(inputs)))
        return 0
    if a.stage=="autonomous":return autonomous(a.version)
    plan,inputs=protocol()
    version=validate_plan(plan)
    print("SERIES III",version,flush=True)
    if a.stage=="ready":return 0
    require(version==a.version,"missing or changed plan")
    if a.stage=="supports":
        supports(plan,inputs,version)
        return 0
    return run(plan,inputs)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="run":
        PRIVATE.mkdir(exist_ok=True,parents=True)
        with (PRIVATE/"worker.log").open("a",encoding="utf-8") as log:
            with contextlib.redirect_stderr(log),contextlib.redirect_stdout(log):
                try:code=main()
                except Exception:
                    traceback.print_exc()
                    code=1
                sys.exit(code)
    sys.exit(main())
