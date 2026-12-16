"""Поиск в неизменяемом снимке. Локально сохраняются только ключи и метки совпадений."""
import argparse
import csv
import hashlib
import re
import sqlite3
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import fitz
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
DIGEST = "7dc4839f34fa4f6636c12ec7ca5eebc0fe62729922614ba55018f32e1c5b532a"
SECTIONS = ("5USE6JBL", "H8W7FQ2T", "8J7H7CMQ", "HV6A6BTH", "J6GXENYM", "MRFS2UJK")
RULES = {
    "volume": r"(?:pulmonary|lung) (?:intravascular |vascular |capillary |regional )?(?:blood (?:flow and )?volume|blood content|vascular volume)|blood volume (?:of|in|within) (?:the )?lungs?|\bpbvv?\b",
    "pulse": r"(?:pulmonary|lung).{0,55}(?:pulsatil|volume variation|cardiac cycle|pulsatory|pulse wave)|(?:cardiac cycle|pulsatil).{0,45}(?:pulmonary|lung)",
    "russian": r"кровенаполнен.{0,30}легк|легочн.{0,25}кровенаполн|объем.{0,10}крови.{0,22}(?:легк|малом круг)|пульс.{0,30}легочн",
    "flow": r"pulmonary (?:venous |arterial |blood )?flow|lung perfusion|pulmonary perfusion|легочн.{0,10}кровоток",
    "doi": r"1532-429x-(?:11-42|15-86)|s12968-019-0577-9|japplphysiol.00507.2019",
}


def find(text):
    s = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    s = re.sub(r"(?<=\w)[-\u00ad]\s+(?=\w)", "", s)
    s = " ".join(s.split())
    return {slot for slot, pattern in RULES.items() if re.search(pattern, s)}


def extract(base, key, kind, filename):
    location = base / "storage" / key
    cache = location / ".zotero-ft-cache"
    text = cache.read_text(encoding="utf-8", errors="replace") if cache.is_file() else ""
    if not filename or not filename.startswith("storage:"):
        return "cache_only" if text else "absent", find(text)
    path = (location / filename[8:]).resolve()
    if not path.is_relative_to(location.resolve()) or not path.is_file():
        return "cache_only" if text else "absent", find(text)
    try:
        if kind == "application/pdf":
            with fitz.open(path) as pdf:
                raw = "\n".join(p.get_text() for p in pdf)
        elif kind == "text/html":
            raw = BeautifulSoup(path.read_bytes(), "html.parser").get_text(" ", strip=True)
        elif path.suffix.lower() in (".docx", ".pptx"):
            with zipfile.ZipFile(path) as stream:
                raw = " ".join(" ".join(ElementTree.fromstring(stream.read(k)).itertext())
                               for k in stream.namelist() if k == "word/document.xml"
                               or re.fullmatch("ppt/slides/slide[0-9]+.xml", k))
        else:
            raw = ""
    except (RuntimeError, ValueError, OSError, zipfile.BadZipFile):
        raw = ""
    mode = "text" if raw.strip() else ("cache_only" if text.strip() else "unreadable")
    return mode, find(raw + " " + text)


def scan(path):
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != DIGEST:
            raise ValueError("Другая версия снимка")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA temp_store=MEMORY")
    collection = dict(db.execute("""select collectionID,key from collections
                         where collectionID not in (select collectionID from deletedCollections)"""))
    labels = dict(db.execute("select collectionID,collectionName from collections"))
    names = [k for k in collection if re.sub("[ _-]", "", labels[k].casefold()) == "heartlung"]
    print("Heart_Lung", len(names), "collections", len(collection))
    bib = dict(db.execute("""select itemID,key from items join itemTypes using(itemTypeID)
                 where typeName not in ('attachment','annotation','note')
                 and itemID not in (select itemID from deletedItems)"""))
    data = {i: [] for i in bib}
    rank = {i: 3 for i in bib}
    for i, t in db.execute("""select itemID,value from itemData join fields using(fieldID)
                join itemDataValues using(valueID) where fieldName in ('title','abstractNote','DOI')"""):
        if i in bib:
            data[i].append(t)
    for k, i in db.execute("select collectionID,itemID from collectionItems"):
        if i in bib and k in collection:
            r = 0 if k in names else 1 if collection[k] == SECTIONS[0] else 2 if collection[k] in SECTIONS else 3
            rank[i] = min(rank[i], r)
    attachments = list(db.execute("""select a.parentItemID,i.key,a.contentType,a.path
        from itemAttachments a join items i using(itemID)
        where i.itemID not in (select itemID from deletedItems)"""))
    db.close()
    records = []
    for i in sorted(bib, key=rank.get):
        records.append([rank[i], bib[i], "", "metadata", "|".join(sorted(find(" ".join(data[i]))))])
    fitz.TOOLS.mupdf_display_warnings(False)
    fitz.TOOLS.mupdf_display_errors(False)
    for i, key, kind, fn in sorted(attachments, key=lambda a: rank.get(a[0], 3)):
        mode, hits = extract(path.parent, key, kind, fn)
        records.append([rank.get(i, 3), bib.get(i, ""), key, mode, "|".join(sorted(hits))])
    (HERE / "private").mkdir(exist_ok=True)
    with (HERE / "private" / "scan.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("priority", "item", "attachment", "method", "match"))
        writer.writerows(records)
    print(Counter(r[3] for r in records), Counter(r[3] for r in records if r[4]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("snapshot", type=Path)
    scan(cli.parse_args().snapshot)
