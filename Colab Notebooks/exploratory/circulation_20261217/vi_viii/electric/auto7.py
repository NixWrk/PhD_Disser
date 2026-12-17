"""VII. Одна очередь для контролей движения, поворотов и деформации."""
import auto6,group6,group7,prepare6,export6,pilot6 as p
from pilot6 import (PR,N,HERE,PILOTS,ROOT,EXE,check,sha,read,digest,now,memory,other,atomic,
                    once,validate,encode,os,sys,psutil,time,shutil)
from group7 import BLOCKS
from motion7.api7 import PRIVATE
from runner7.plan7 import plan7
from pathlib import Path
from collections import defaultdict
import hashlib


def coverage(home,grant):
    expected={b["batch_id"]:b for b in plan7() if b["geometry6"]=="checked"}
    check(set(grant["permits"])==set(expected),"inventory VII")
    by_grid={(b["anchor"],b["level"],b["group"],b["points"]) for b in expected.values()}
    check(len(by_grid)==24,"grids")
    pin={}
    for spec in sorted(by_grid):
        for block in BLOCKS:
            item=group7.geometry(*spec,block)
            check(len(item["steps"])==len(group7.states(block)),"coverage VII")
            pin["_".join(map(str,(*spec,block)))]=digest(item)
            if block=="xy":
                check(item.get("scale_mm",.5)==(.25 if spec[0][:2]=="U1" else .5),"XY scale")
    return pin


def identity(home,grant,base,driver):
    files=["group7.py","pilot7.py","auto7.py","direct7.py","group6.py","auto6.py","export6.py"]
    return dict(engine="VII",vi=base,scope=home.name,code=sha(driver),test=sha(driver.parent/"checked.json"),
          signatures=group7.direct7.pins(),extensions=sha(N/"motion7/xy7.py"),geometry=coverage(home,grant),
          programs={name:sha(HERE/name) for name in files},groups=auto6.groups(grant),
          blocks=list(BLOCKS),matlab=sha(EXE))


def signatures(plan):
    check(all(sha(HERE/f)==s for f,s in plan["programs"].items()) and group7.direct7.pins()==plan["signatures"]
          and sha(N/"motion7/xy7.py")==plan["extensions"] and p.sha(p.CORE)==p.CORE_SHA,"changed code")


def dependencies(order):
    related=defaultdict(list)
    for i,group in enumerate(order):
        name=group.rsplit("_L",1)[0].removesuffix("_passive")
        related[name].append(i)
    return {i:indices for indices in related.values() for i in indices}


def parents(folder,order,indices):
    files=[folder/f"g{i:03}.json" for i in indices]
    if not all(f.exists() for f in files):return None
    blocked=set()
    for i,f in zip(indices,files,strict=True):
        info=read(f)
        check(info["group"]==order[i],"VI identity")
        blocked.update(info["held"])
    return blocked


def tasks(home,grant,base,plan,driver,keys,i,mark,folder):
    current=folder/f"g{i:03}.json"
    if current.exists():
        receipt=read(current)
        check(set(keys)==set(receipt["receipts"]),"resume group")
        for k,r in receipt["receipts"].items():
            for block,h in r.items():
                target=folder/k/block
                group7.receive(home,k,target,driver)
                check(sha(target/"accepted.json")==h,"VII receipt")
        return receipt
    refs=read(base/f"g{i:03}.json")["receipts"]
    job=[];done=[]
    runpath=PR/"work7"/folder.name[:12]/f"g{i:03}_{time.time_ns()}"
    runpath.mkdir(parents=True)
    for k in keys:
        src=home/k
        check(sha(src/"accepted.json")==refs[k],"VI ledger")
        r=read(src/"request.json")
        for block in BLOCKS:
            g=grant["permits"][k]["group"]
            spec=(r["anchor"],r["level"],g,r["points"],block)
            check(plan["geometry"]["_".join(map(str,spec))]==digest(group7.geometry(*spec)),"geometry VII")
            dest=folder/k/block
            file=group7.prepare(src,grant,block,dest)
            if not (dest/"response.json").exists():
                scratch=runpath/f"v{len(job):02}";scratch.mkdir()
                once(scratch/"request.json",read(file))
                job.append(scratch/"request.json")
                done.append(dest)
    elapsed=0.
    if job:
        lease=auto6.reserve("VII",folder,mark)
        try:
            def tick(pid,secs,low):
                if int(secs)%12<2:mark("solving",child=pid,elapsed=round(secs,1),min_gib=low)
            group7.launch(runpath,driver,job,tick)
            elapsed=read(runpath/"elapsed.json")["seconds"]
            for temp,dest in zip(job,done,strict=True):
                check(sha(temp)==sha(dest/"request.json"),"copy")
                group7.decode7(read(temp),read(temp.parent/"response.json"))
            for temp,dest in zip(job,done,strict=True):
                auto6.store_raw(temp.parent/"response.json",dest/"response.json")
        finally:auto6.release(lease)
    receipts={};worst=0.;common=0.;changed=0
    for k in keys:
        receipts[k]={}
        for block in BLOCKS:
            target=folder/k/block
            v=group7.receive(home,k,target,driver)
            receipts[k][block]=sha(target/"accepted.json")
            worst=max(worst,v["residual"])
            common=max(common,v["max_common"])
            changed+=sum(x["changed_overlap"] for x in v["gaps"])
    result=dict(receipts=receipts,seconds=elapsed,residual=worst,max_common=common,
                changed_overlap=changed,finish=now())
    once(current,result)
    return result


def summarize(folder,plan,order,status):
    entries=[("plan.json",folder/"plan.json")]
    summary=[];contrasts=[];curves=[];gaps=[];blocked=set()
    for i,g in enumerate(order):
        f=folder/f"g{i:03}.json"
        info=read(f)
        entries.append(("groups/"+f.name,f))
        blocked.update(set(plan["groups"][g])-set(info["receipts"]))
        for k,blocks in info["receipts"].items():
            check(set(blocks)==set(BLOCKS),"blocks")
            for block,stamp in blocks.items():
                base=folder/k/block
                check(stamp==sha(base/"accepted.json"),"answers")
                v=read(base/"accepted.json")
                check(sha(base/"response.json")==v["response"] and sha(base/"request.json")==v["input"],
                      "verified answers")
                entries.append((f"answers/{k}/{block}.json",base/"response.json"))
                summary.append({f:v[f] for f in ("batch","block","input","response","parent","max_common",
                                                 "residual","reciprocity")})
                if block=="z6":
                    contrasts.extend(v["channels"]);gaps.extend(v["gaps"])
                else:curves.extend(v["channels"])
    check(len(summary)==(1728-len(blocked))*4 and len(gaps)==(1728-len(blocked))*15,"count")
    tables={"index.csv":summary,"contrasts.csv":contrasts,"curvature.csv":curves,"gaps.csv":gaps}
    result=dict(version=folder.name,blocked=sorted(blocked),blocks=len(summary),
                total_states=(1728-len(blocked))*42,changed=sum(x["changed_overlap"] for x in gaps),
                hashes={name:export6.table(folder,name,rows) for name,rows in tables.items()})
    once(folder/"summary.json",result)
    entries.extend((name,folder/name) for name in (*tables,"summary.json"))
    export6.archive(folder,"VII_20261217_"+folder.name[:12],entries)
    return result


def controller(mode,base6,expected=None):
    home,grant=p.locate()
    base=home/"full"/base6
    check(digest(auto6.identity(home,grant))==base6 and digest(read(base/"plan.json"))==base6,"VI version")
    driver,original=group7.code7(home,grant)
    group7.demo(home,grant,driver,original) if (driver.parent/"checked.json").is_file() else check(False,"pilot VII")
    plan=identity(home,grant,base6,driver)
    version=digest(plan)
    print(version,flush=True)
    if mode=="plan":return
    check(mode=="follow" and expected==version,"VII version")
    folder=PR/"series7"/version[:16]
    folder.mkdir(exist_ok=True,parents=True)
    once(folder/"plan.json",plan)
    order=list(plan["groups"]);deps=dependencies(order)
    state=dict(pid=os.getpid(),version=version,started=now(),total=1728,done=0,held=0,
               passed_groups=0,total_groups=len(order))
    def mark(stage,**kw):
        atomic(folder/"status.json",dict(state,stage=stage,updated=now(),free=memory(),**kw))
    with auto6.lock(folder/"lock"):
        try:
            start=time.monotonic()
            for i,g in enumerate(order):
                state.update(current=g,index=i)
                while True:
                    if (PR/"STOP").exists() or (folder/"STOP").exists():raise InterruptedError("STOP")
                    st=read(base/"status.json")
                    check(st["version"]==base6 and st["stage"] not in ("failed","paused"),"VI failed")
                    if (base/"admit.json").is_file():
                        check(read(base/"admit.json")["version"]==base6,"VI admit")
                        blocked=parents(base,order,deps[i])
                        if blocked is not None:break
                    mark("waiting_VI",vi_done=st["done"])
                    check(time.monotonic()-start<14*86400,"VI timeout")
                    time.sleep(20)
                signatures(plan)
                mark("prepare")
                available=[k for k in plan["groups"][g] if k not in blocked]
                receipt=tasks(home,grant,base,plan,driver,available,i,mark,folder)
                state.update(passed_groups=i+1,done=state["done"]+len(available),
                             held=state["held"]+len(plan["groups"][g])-len(available))
                auto6.event(folder,dict(group=g,accepted=len(available),seconds=receipt["seconds"]))
                mark("accepted")
                print(now(),g,state["done"],state["held"],flush=True)
            mark("collect")
            check(state["done"]+state["held"]==1728,"total")
            summary=summarize(folder,plan,order,state)
            mark("finished_with_holds" if state["held"] else "finished",summary=summary)
        except InterruptedError:
            mark("paused")
        except Exception as exc:
            mark("failed",reason=str(exc))
            raise
if __name__=="__main__":controller(*sys.argv[1:])
