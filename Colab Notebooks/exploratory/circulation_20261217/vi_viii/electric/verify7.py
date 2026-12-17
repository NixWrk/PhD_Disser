"""VII. Повтор совместных проб У1 на новой сетке, раздельный учёт исходных результатов."""
import pilot6 as p,group7,revision7 as rev
from pilot6 import check,read,sha,digest,now,PR,PILOTS,once,validate
import auto6


def run():
    old,grant=p.locate()
    driver,original=group7.code7(old,grant)
    home=rev.rev.base.revised(old)
    folder=PR/"verify7"/sha(rev.remesh.a.__file__)[:12]
    folder.mkdir(exist_ok=True,parents=True)
    stats=[]
    for i in [0,6,7]:
        k=PILOTS[i]
        source=PR/"confirm/back100"/(str(i)+"d")
        req=read(home/k/"request.json")
        check(sha(home/k/"steps.json")==sha(source/"steps.json") and
              read(source/"agreement.json")["max_t"]<1.e-7,"VI agreement")
        validate(source,req)
        auto6.store_raw(source/"response.json",home/k/"response.json")
        validate(home/k,req)
        work=folder/str(i)
        blocks=group7.BLOCKS if i==0 else ["z6"]
        files=[rev.prepare(home/k,grant,b,work/b) for b in blocks]
        missing=[x for x in files if not (x.parent/"response.json").exists()]
        if missing:
            check(not (PR/"STOP").exists() and p.memory()>12,"pause")
            group7.launch(work,driver,missing)
        for f in files:
            r=rev.receive(home,k,f.parent,driver)
            stats.append(dict(i=i,block=f.parent.name,common=r["max_common"],residual=r["residual"]))
            print(now(),stats[-1],flush=True)
    once(folder/"tested.json",stats)


if __name__=="__main__":run()
