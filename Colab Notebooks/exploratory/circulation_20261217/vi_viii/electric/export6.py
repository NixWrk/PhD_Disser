"""Таблицы и контрольное чтение завершённой серии. КТ, адреса и поля в архив не входят."""
from pilot6 import (sha,read,check,atomic,os,digest,now,once,encode,PLAN,N,HERE,PILOTS)
import csv,io,zipfile,hashlib,time
from pathlib import Path


def table(folder,name,rows):
    check(rows,"empty "+name)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    writer.writeheader();writer.writerows(rows)
    data=buf.getvalue().encode("utf-8")
    target=folder/name
    if not target.exists():
        tmp=folder/(name+".tmp")
        tmp.write_bytes(data)
        tmp.replace(target)
    check(target.read_bytes()==data,"output changed "+name)
    return sha(target)


def archive(root,version,entries):
    """Только готовые результаты. Сбой хранилища не отменяет проверенные решения."""
    check(Path(version).name==version,"archive name")
    path=root/(version+".zip")
    tmp=root/(version+".part")
    hashes={}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name,f in entries:
            check(not Path(name).is_absolute() and ".." not in Path(name).parts and name not in hashes,"name")
            bits=f.read_bytes()
            hashes[name]=hashlib.sha256(bits).hexdigest()
            z.writestr(name,bits)
        z.writestr("SHA256.json",encode(hashes))
    def verify(file):
        with zipfile.ZipFile(file) as z:
            check(sorted(z.namelist())==sorted([*hashes,"SHA256.json"]) and
                  z.read("SHA256.json")==encode(hashes),"archive manifest")
            for name,stamp in hashes.items():
                check(hashlib.sha256(z.read(name)).hexdigest()==stamp,"archive member")
    verify(tmp)
    tmp.replace(path)
    result=dict(files=len(hashes)+1,sha256=sha(path),local=path.name,stored=False)
    if os.environ.get("PROJECT_ARCHIVE"):
        try:
            base=Path(os.environ["PROJECT_ARCHIVE"])
            check(base.is_dir() and (base/"README.md").is_file(),"archive root")
            out=base/version
            out.mkdir(exist_ok=True)
            check(out.resolve().parent==base.resolve() and not out.is_symlink(),"archive path")
            target=out/path.name
            if not target.exists():
                with target.open("xb") as fp:fp.write(path.read_bytes())
            verify(target)
            result.update(stored=True,storage_sha=sha(target))
        except (ValueError,OSError,zipfile.BadZipFile) as exc:result["error"]=type(exc).__name__
    atomic(root/"export.json",result)
    return result


def compile6(home,grant,proof,driver,folder):
    import auto6
    plan=read(folder/"plan.json")
    check(digest(plan)==folder.name,"plan")
    sources=read(PLAN)["tickets"]
    entries=[]
    data=[];slopes=[];comparisons=[];records=[];held=set()
    for i,(group,keys) in enumerate(auto6.groups(grant).items()):
        path=folder/f"g{i:03}.json"
        certificate=read(path)
        check(certificate["group"]==group,"ledger")
        entries.append(("groups/"+path.name,path))
        for k in keys:
            v=auto6.finish_one(home,grant,proof,k,driver)
            check(sha(home/k/"accepted.json")==certificate["receipts"][k],"changed accepted")
            info=sources[k]
            batch=dict(info["batch"],grid_group=info["group"])
            step={x["step_ml"]:x["realized_ml"] for x in read(home/k/"steps.json")}
            records.append(dict(batch,request=v["input"],response=v["response"],
                       residual=v["residual"],reciprocity=v["reciprocity"],direct_control=int(k in PILOTS)))
            entries.append(("answers/"+k+".json",home/k/"response.json"))
            for line in v["rows"]:
                t=line["step_ml"]
                data.append(dict(batch,**line,actual_ml=step[t]-step[0]))
            for lead in grant["permits"][k]["leads"]:
                z={x["step_ml"]:x["dz_mohm"] for x in v["rows"] if x["lead"]==lead}
                for h in (3,6,12,24):
                    x=-z[-h]/(step[0]-step[-h]);y=z[h]/(step[h]-step[0])
                    slopes.append(dict(batch,lead=lead,h=h,minus=x,plus=y,
                       central=(z[h]-z[-h])/(step[h]-step[-h]),turn=int(x*y<0)))
        comparisons.extend(auto6.pairs(home,keys))
    check(len(records)==1728 and len(comparisons)==1740,"coverage")
    for x in comparisons:
        if not x["within"]:held.update((x["first"],x["second"]))
    for rows in (records,data,slopes):
        for x in rows:x["held"]=int(x["batch_id"] in held)
    tables={"index.csv":records,"responses.csv":data,"slopes.csv":slopes,"checks.csv":comparisons}
    result=dict(version=folder.name,scope=home.name,packets=len(records),states=len(records)*9,
         held=sorted(held),tables={name:table(folder,name,rows) for name,rows in tables.items()},
         max_residual=max(x["residual"] for x in records),max_reciprocity=max(x["reciprocity"] for x in records))
    once(folder/"summary.json",result)
    entries += [(name,folder/name) for name in (*tables,"summary.json","plan.json","admit.json")]
    entries.extend([("direct.json",home/"direct.json"),("agreement.json",driver.parent/"agreement.json")])
    archive(folder,"VI_20261217_"+folder.name[:12],entries)
    return result
