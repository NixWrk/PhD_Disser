"""Опубликованные сводки контрольных опытов. Протоколы и адреса остаются локальными."""
import pilot6 as p,group7,revision7
from pilot6 import PR,PILOTS,read,sha,validate,check,once,HERE
import group6,accept6,export6


def extract():
    old,grant=p.locate()
    initial=accept6.evaluate(old,grant)
    check(read(old/"direct.json")==initial and not initial["passed"],"first control")
    group6.compare_all(old,group6.build(old))
    values=[]
    def add(case,folder,i):
        r=read(folder/"request.json")
        a=validate(folder,r)
        orig=read(old/PILOTS[i]/"request.json")
        check(all(r[f]==orig[f] for f in orig if f not in ("id","nodes","files")),"conditions")
        for v in a["rows"]:
            values.append(dict(case=case,pilot=i,subject=r["subject"],anchor=r["anchor"],level=r["level"],
                        points=r["points"],policy=r["policy"],nodes=r["nodes"],**v))
    for i,k in enumerate(PILOTS):add("VI",old/k,i)
    for case,root,idx in (
          ("inherit",PR/"supp/inherited",[0]),("inherit",PR/"side/inherited",[4]),
          ("prior",PR/"supp/legacy",[0,6]),("focus",PR/"confirm/back100",[6,0,7]),
          ("focus",PR/"confirm/side60",[10,4])):
        for i in idx:add(case,root/str(i),i)
    export6.table(HERE,"controls.csv",values)
    driver,_=group7.code7(old,grant)
    folders=sorted((PR/"diff7"/driver.parent.name).glob("*/z6"))
    check(len(folders)==11,"diagnostic")
    results=[]
    for f in [driver.parent/"z6"]+folders:
        k=read(f/"request.json")["batch_id"]
        results.extend(dict(series="initial",**x) for x in group7.receive(old,k,f,driver)["channels"])
    fresh=revision7.rev.base.revised(old)
    home=PR/"verify7"/sha(revision7.remesh.a.__file__)[:12]
    for i in [0,6,7]:
        ans=revision7.receive(fresh,PILOTS[i],home/str(i)/"z6",driver)
        results.extend(dict(series="focus",**x) for x in ans["channels"])
    # Оставляем аналитические поля. Файлы с идентификаторами сессий остаются в рабочей копии.
    fields="series anchor level points lead policy dh_ml z_mm actual_ml direct_mohm linear_mohm additive_mohm interaction_mohm".split()
    ids={v["batch_id"]:idx for idx,v in enumerate({x["batch_id"]:x for x in results}.values())}
    export6.table(HERE,"controls7.csv",[dict(group=ids[x["batch_id"]],**{k:x[k] for k in fields}) for x in results])


if __name__=="__main__":extract()
