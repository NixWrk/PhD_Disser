"""VII. Независимая очередь только после допуска той же группы VI, с проверкой сетки."""
import pilot6 as p,group7,auto7,auto6,final6 as rev,types,time,os,sys
from pilot6 import check,read,sha,digest,now,PR,N,EXE,atomic,once,memory,HERE
from remesh7 import interface7 as remesh


def prepare(src,grant,block,work):
    r,a,_=group7.direct7.parent(src)
    if not rev.family(r):return group7.prepare(src,grant,block,work)
    source=PR/"runs"/src.parent.name
    original=read(source/src.name/"request.json")
    perm=grant["permits"][src.name]
    g=group7.geometry(r["anchor"],r["level"],perm["group"],r["points"],block)
    out=remesh.make7(original,r,g)
    check(out["batch_id"]==src.name and out["block"]==block and
          out["group"]==perm["group"] and len(out["steps"])==len(group7.states(block)),"request7")
    work.mkdir(parents=True,exist_ok=True)
    once(work/"request.json",out)
    return work/"request.json"


def decode7(req,result):
    if "remesh7" in req:return remesh.decode7(req,result)
    return group7.decode7(req,result)


def compare6(r,a,req,result):
    if rev.family(r):return remesh.compare6(r,a,req,result)
    return group7.compare6(r,a,req,result)


def bind(fn,**kw):
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**kw),fn.__name__,fn.__defaults__)


receive=bind(group7.receive,decode7=decode7,compare6=compare6)
engine=types.SimpleNamespace(**dict(vars(group7),prepare=prepare,decode7=decode7,receive=receive))
tasks=bind(auto7.tasks,group7=engine)


def run(mode,base6,expected=None):
    old,grant=p.locate()
    home=rev.revised(old)
    base=home/"full"/base6
    check(digest(rev.plan(home,grant))==base6 and digest(read(base/"plan.json"))==base6,"VI version")
    driver,original=group7.code7(old,grant)
    group7.demo(old,grant,driver,original)
    plan=auto7.identity(old,grant,base6,driver)
    plan["programs"].update({x:sha(HERE/x) for x in ["revision7.py","revision6.py","../remesh7/adapter7.py","../remesh7/interface7.py","final6.py","../focus6/interface6.py","../focus6/final_bind6.py"]})
    plan["revision"]="ЭС3.8"
    version=digest(plan)
    print(version,flush=True)
    if mode=="plan":return
    check(mode=="follow" and expected==version,"VII version")
    folder=PR/"series7"/version[:16]
    folder.mkdir(exist_ok=True,parents=True)
    once(folder/"plan.json",plan)
    order=list(plan["groups"])
    deps=auto7.dependencies(order)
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
                        blocked=auto7.parents(base,order,deps[i])
                        if blocked is not None:break
                    mark("waiting_VI",vi_done=st["done"])
                    check(time.monotonic()-start<14*86400,"VI timeout")
                    time.sleep(20)
                auto7.signatures(plan)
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
            summary=auto7.summarize(folder,plan,order,state)
            mark("finished_with_holds" if state["held"] else "finished",summary=summary)
        except InterruptedError:
            mark("paused")
        except Exception as x:
            mark("failed",reason=str(x))
            raise

if __name__=="__main__":run(*sys.argv[1:])
