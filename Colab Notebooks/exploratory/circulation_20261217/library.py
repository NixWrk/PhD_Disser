"""Read the project snapshot first. Compare with a consistent copy including WAL."""
import csv, hashlib, importlib.util, json, re, sqlite3, sys, tempfile, shutil
from collections import Counter
from pathlib import Path
from contextlib import closing

HERE=Path(__file__).resolve().parent
OUT=HERE/"private"
LIB=HERE.parent/"physiology_20261216/lung/zotero_scan.py"
spec=importlib.util.spec_from_file_location("reader",LIB)
reader=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
reader.RULES={
 "closed":r"closed.loop|lumped.parameter|windkessel|cardiosim|cvsim|elastance|time.varying compliance|\b0d\b|замкнут.{0,30}кровообращ|эластичност.{0,20}желудоч|модел.{0,22}кровообращ",
 "volume":r"blood (?:flow and )?volume|microvascular volume|blood content|volume variation|кровенаполнен|объем.{0,15}крови",
 "tissue":r"muscle|adipose|skin |myocard|pulmonary|дермаль|мышц|жиров|миокард|легочн",
 "timing":r"pulse (wave|transit|arrival)|pre.ejection|r.wave|time delay|пульсов.{0,12}волн|задержк|кардиоцикл|cardiac cycle",
 "transfer":r"resistivity|specific resistance|conductivity|hematocrit|гематокрит|удельн.{0,15}сопротивлен|электропроводност",
 "inverse":r"identifiab|parameter estimation|inverse model|идентифицируем|обратн.{0,13}задач|оценк.{0,15}параметр",
 "origin":r"impedance cardiogr|thoracic electrical|реокардиог|электроплетизмог|биоимпеданс",
}
# Avoid transferring electronic identifiers or attachment text to the public tables.
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def data(db):
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA temp_store=MEMORY")
    assert db.execute("pragma quick_check").fetchone()[0]=="ok"
    books={i:dict(key=k,kind=t,collections=[],files=[]) for i,k,t in db.execute("""select itemID,key,typeName
        from items join itemTypes using(itemTypeID) where typeName not in ('attachment','annotation','note')
        and itemID not in (select itemID from deletedItems)""")}
    for i,k,v in db.execute("""select itemID,fieldName,value from itemData join fields using(fieldID)
       join itemDataValues using(valueID) where fieldName in ('title','DOI','abstractNote','date','extra')"""):
        if i in books: books[i][k]=v
    for i,k in db.execute("""select itemID,collectionID from collectionItems where
            collectionID not in (select collectionID from deletedCollections)"""):
        if i in books: books[i]['collections'].append(k)
    for i,k,t,p in db.execute("""select a.parentItemID,i.key,a.contentType,a.path from itemAttachments a
            join items i using(itemID) where i.itemID not in (select itemID from deletedItems)"""):
        if i in books: books[i]["files"].append([k,t,p])
    return {b['key']:b for b in books.values()}
def ranking(b):
    c=set(b['collections'])
    return 0 if c & set(range(39,54)) else 1 if c & {3,15,16,17,18,24,31,32,34,35,36,38} else 2
def main(path):
    OUT.mkdir(exist_ok=True)
    assert sha(path)==reader.DIGEST
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        initial=data(db)
    books=initial
    live=path.with_suffix("")
    journal=Path(str(live)+"-wal")
    if journal.exists() and live.is_file():
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            for src in [live,journal]:
                copy=Path(folder)/src.name
                h=sha(src)
                shutil.copyfile(src,copy)
                assert h==sha(copy)==sha(src)
                print(src.suffix,h,flush=True)
            with closing(sqlite3.connect((Path(folder)/live.name).resolve().as_uri()+"?mode=ro",uri=True)) as db:
                books=data(db)
            assert sha(live)==sha(Path(folder)/live.name) and sha(journal)==sha(Path(folder)/journal.name)
    print("books",len(initial),len(books),"new",len(set(books)-set(initial)),"missing",len(set(initial)-set(books)),
          "edited",sum(initial[k]!=books[k] for k in set(initial)&set(books)),flush=True)
    (OUT/"books.json").write_text(json.dumps(books,ensure_ascii=False),encoding='utf8')
    reader.fitz.TOOLS.mupdf_display_warnings(False)
    reader.fitz.TOOLS.mupdf_display_errors(False)
    audit=[]
    for b in sorted(books.values(),key=ranking):
        metadata=reader.find(' '.join(b.get(k,'') for k in ['title','abstractNote','DOI']))
        modes=Counter()
        hits=set()
        for k,t,p in b['files']:
            typ,match=reader.extract(path.parent,k,t,p)
            modes[typ]+=1
            hits.update(match)
        audit.append([b['key'],ranking(b),"|".join(sorted(metadata)),"|".join(sorted(hits)),
                      *[modes[q] for q in ["text","cache_only","absent","unreadable"]]])
    with (OUT/"search.csv").open("w",encoding='utf8',newline="") as o:
        w=csv.writer(o)
        w.writerow(["key","tier","metadata","body","text","cache","absent","unreadable"])
        w.writerows(audit)
    for tier in [0,1,2]:
        group=[r for r in audit if r[1]==tier]
        print(tier,len(group),[sum(r[i] for r in group) for i in range(4,8)],
              sum(r[4]+r[5]>0 for r in group),sum("closed" in r[2] for r in group))
if __name__=="__main__":
    main(Path(sys.argv[1]))
