"""Воспроизводимость входов VII на последней редакции VI."""
import pilot6 as p,group7,revision7 as v
from pilot6 import check,read,sha,digest,now,PR,PILOTS,once,validate
import auto6


def verify():
    old,grant=p.locate()
    driver,original=group7.code7(old,grant)
    group7.demo(old,grant,driver,original)
    home=v.rev.revised(old)
    items=[]
    for k in [PILOTS[4],PILOTS[10],PILOTS[5],PILOTS[0],
              next(x for x,perm in grant["permits"].items() if perm["leads"]==["B60","A22"] and "_L2_" in x)]:
        src=read(old/k/"request.json")
        dst=read(home/k/"request.json")
        for block in group7.BLOCKS:
            g=group7.geometry(src["anchor"],src["level"],grant["permits"][k]["group"],src["points"],block)
            out=v.remesh.make7(src,dst,g)
            check(out["batch_id"]==k and len(out["steps"])==len(group7.states(block)) and
                  out["parent_id"]==dst["id"],"link")
            items.append(dict(key=k,block=block,input=digest(out)))
        print(k,"OK",flush=True)
    tag=PR/"pre7"/sha(v.remesh.__file__)[:16]
    tag.mkdir(parents=True,exist_ok=True)
    once(tag/"verified.json",items)


if __name__=="__main__":verify()
