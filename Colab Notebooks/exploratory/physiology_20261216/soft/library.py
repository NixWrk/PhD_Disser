"""Read the frozen Zotero snapshot only. No desktop API or library changes."""
import hashlib
from pathlib import Path
import re
import sqlite3
import json
from collections import Counter
import zipfile
import fitz
from bs4 import BeautifulSoup

OUT=Path(__file__).resolve().parent/"private"
DIGEST="7dc4839f34fa4f6636c12ec7ca5eebc0fe62729922614ba55018f32e1c5b532a"
TISSUE=r"skeletal muscle|forearm|upper arm|muscle tissue|skin|adipose|subcutane|cutaneous|biceps|calf muscle|мышц|предплеч|кож[еаиуны]|жиров"
VOLUME=r"blood volume|vascular volume|blood content|haemoglobin|hemoglobin|blood fraction|blood filling|кровенаполн|объ[её]м\w* крови|дол[яию] крови"
WAVE=r"heart ?beat|cardiac cycle|pulsatil|volume pulse|pulse volume|photoplethys|systol|пульс\w*|сердечн\w* цикл"
MIX=r"mixing|mixture|effective conductivity|conductivity of|maxwell|удельн\w* сопротивлен|электропроводност|закон\w* сме[шс]"


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sources():
    base=Path((OUT/"library.txt").read_text(encoding="utf-8-sig").strip())
    dbfile=base/"zotero.sqlite.bak"
    if digest(dbfile)!=DIGEST:
        raise ValueError("Unexpected snapshot")
    db=sqlite3.connect(dbfile.as_uri()+"?mode=ro&immutable=1",uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA temp_store=MEMORY")
    papers={}
    for i,k in db.execute("""SELECT itemID,key FROM items WHERE itemID NOT IN
        (SELECT itemID FROM deletedItems UNION SELECT itemID FROM itemAttachments
         UNION SELECT itemID FROM itemNotes UNION SELECT itemID FROM itemAnnotations)"""):
        papers[i]=dict(key=k,fields=[],collections=[])
    for i,t in db.execute("""SELECT d.itemID,v.value FROM itemData d JOIN itemDataValues v USING(valueID)
                             WHERE fieldID IN (1,2,8) ORDER BY fieldID"""):
        if i in papers:
            papers[i]["fields"].append(t)
    for i,c in db.execute("SELECT itemID,collectionID FROM collectionItems"):
        if i in papers:
            papers[i]["collections"].append(c)
    children={}
    for k,i,t,file in db.execute("""SELECT i.key,a.parentItemID,a.contentType,a.path
        FROM itemAttachments a JOIN items i USING(itemID)
        WHERE a.itemID NOT IN (SELECT itemID FROM deletedItems)"""):
        if i is not None and i not in papers:
            continue
        folder=base/"storage"/k
        name=file[8:] if file and file.startswith("storage:") else None
        src=None
        if name and Path(name).name==name and (folder/name).is_file():
            src=folder/name
        children[k]=(i,t,src,folder/".zotero-ft-cache")
    db.close()
    return papers,children


def normalize(text):
    return re.sub(r"\s+"," ",re.sub(r"(?<=\w)-\s*\n\s*(?=\w)","",text)).lower()


def extract(src,t,cache):
    if src and t=="application/pdf":
        with fitz.open(src) as doc:
            return [normalize(page.get_text()) for page in doc],"pdf"
    if src and t=="text/html":
        return [normalize(BeautifulSoup(src.read_bytes(),"lxml").get_text(" ",strip=True))],"html"
    if src and src.suffix.lower() in (".docx",".pptx"):
        with zipfile.ZipFile(src) as doc:
            return [normalize(BeautifulSoup(doc.read(f),"xml").get_text(" ",strip=True))
                    for f in doc.namelist() if re.search(r"word/document.xml|ppt/slides/slide\d+.xml",f)],"office"
    if cache.is_file():
        return [normalize(cache.read_text(encoding="utf-8",errors="replace"))],"cache"
    return [],"none"


def classify(text):
    return "".join(key for key,exp in zip("TVWM",(TISSUE,VOLUME,WAVE,MIX)) if re.search(exp,text))


def scan():
    papers,files=sources()
    fitz.TOOLS.mupdf_display_warnings(False)
    fitz.TOOLS.mupdf_display_errors(False)
    stats=Counter()
    for r in papers.values():
        r["match"]=classify(normalize(" ".join(r["fields"])))
    hits=[]
    for key,(i,t,src,cache) in files.items():
        try:
            pages,mode=extract(src,t,cache)
        except Exception:
            pages,mode=extract(None,t,cache)
        if sum(map(len,pages))<100 and cache.is_file():
            pages,mode=extract(None,t,cache)
        stats[mode]+=1
        if sum(map(len,pages))<100:
            stats["short"]+=1
        flags=[classify(s) for s in pages]
        matched={str(k+1):f for k,f in enumerate(flags) if "T" in f and len(f)>1}
        hits.append(dict(attachment=key,parent=i,mode=mode,flags="".join(sorted(set("".join(flags)))),
                         pages=matched))
    report=dict(papers=papers,attachments=hits,counts=stats)
    (OUT/"search.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf-8")
    print(len(papers),len(hits),dict(stats))


if __name__=="__main__":
    scan()
