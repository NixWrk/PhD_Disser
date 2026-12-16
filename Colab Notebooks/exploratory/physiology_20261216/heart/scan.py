"""Полнотекстовый поиск по снимку. За пределами private/ ничего не сохраняет."""

import argparse
from collections import Counter
import csv
import html
import re
import unicodedata
import zipfile

import fitz

from check import HERE, Path, connect

themes = "SXEYTF4A V4ZINMRI WYLX9VHJ MDL9A4T9 L5SKRRXU 2QIKI9U6 XM8AQYF4 UN8FYAHV 3FWZN6T9 AIESZSNF HZQLGWJP".split()
patterns = [
    r"four.chamber volumes?|four.chamber volume.time|volumes? of (all )?(the )?four|объем.{0,14}четырех камер|объем.{0,12}предсерди",
    r"volume.time curves?|time.volume curves?|peak filling rate|atrial filling|atrial emptying|ventricular filling|ventricular volume curve",
    r"aortic distensibility|aortic volume|volume of the (thoracic |ascending |descending )?aorta|area of the (ascending |descending )?aorta|aortic (cross.sectional )?area|объем.{0,16}аорт",
    r"electro.?mechanical delay|pre.ejection (period|time)|onset of (the )?(aortic flow|ejection)|электромеханическ.{1,5} задержк",
    r"atrial volume|ventricular volumes|total heart volume|volume of (the )?heart|intramyocardial blood|myocardial blood volume|blood volume fraction",
    r"R.wave.{0,85}(valve|aortic|ejection|systole|volume)|P.wave.{0,60}(atrial|onset)|aortic valve opening",
]
patterns = [re.compile(r, re.I) for r in patterns]


def strip(s):
    return html.unescape(re.sub("<[^>]+>", " ", re.sub(r"(?is)<(script|style).*?</\1>", " ", s)))


def pages(file, kind):
    if kind == "application/pdf":
        with fitz.open(file) as doc:
            for page in doc:
                yield page.get_text()
    elif kind == "text/html":
        yield strip(file.read_text(encoding="utf-8", errors="ignore"))
    elif file.suffix.lower() in (".pptx", ".docx"):
        with zipfile.ZipFile(file) as archive:
            for name in archive.namelist():
                if re.search(r"document.xml|slides/slide[0-9]+.xml", name):
                    yield strip(archive.read(name).decode("utf-8"))
    else:
        raise NotImplementedError


def find(t):
    t = " ".join(
        unicodedata.normalize("NFKC", re.sub(r"[-\xad]\s*\n", "", t)).replace("ё", "е").split()
    )
    return len(t), [str(n) for n, pat in enumerate(patterns, 1) if pat.search(t)]


def scan(root, db, writer):
    targets = set(
        i
        for (i,) in db.execute(
            "select itemID from collectionItems join collections using (collectionID) where key in ("
            + ",".join("?" * len(themes))
            + ") and itemID not in (select itemID from deletedItems)",
            themes,
        )
    )
    data = list(
        db.execute(
            """SELECT i.key, a.contentType, a.path, coalesce(a.parentItemID, i.itemID), par.key, i.itemID
            FROM itemAttachments a JOIN items i USING (itemID)
            LEFT JOIN items par ON par.itemID=a.parentItemID
            WHERE i.itemID NOT IN (SELECT itemID FROM deletedItems)
            AND (a.parentItemID IS NULL OR a.parentItemID NOT IN (SELECT itemID FROM deletedItems))"""
        )
    )
    counts = [Counter(), Counter()]

    def record(code, key, kind, pkey, parent, hits):
        writer.writerow((key, pkey, kind, code, " ".join(hits)))
        for c in counts[: 2 if parent in targets else 1]:
            c[code] += 1
            if hits:
                c["hits"] += 1

    titles = db.execute("""SELECT i.key, i.itemID, f.fieldName, v.value
        FROM items i JOIN itemData d USING(itemID) JOIN fields f USING(fieldID)
        JOIN itemDataValues v USING(valueID) WHERE f.fieldName IN ('title','abstractNote')
        AND i.itemID NOT IN (SELECT itemID FROM deletedItems UNION SELECT itemID FROM itemAttachments)""")
    meta = Counter()
    for k, i, field, t in titles:
        _, hits = find(t)
        meta[field] += 1
        if hits:
            writer.writerow((k, k, field, "metadata", " ".join(hits)))
            meta[field + "_hits"] += 1

    storage = (root / "storage").resolve()
    for key, kind, path, parent, pkey, _ in sorted(data, key=lambda d: d[3] not in targets):
        hits = []
        if not path or not path.startswith("storage:"):
            code = "unlinked"
        else:
            file = (storage / key / path[8:]).resolve()
            if file.parent != storage / key or not file.is_file():
                code = "missing"
            else:
                size = 0
                try:
                    for page, t in enumerate(pages(file, kind), 1):
                        n, groups = find(t)
                        size += n
                        hits.extend(f"{page}.{g}" for g in groups)
                    code = "ok" if size >= 80 else "little"
                except NotImplementedError:
                    code = "unsupported"
        record(code, key, kind, pkey, parent, hits)
    print("Записи", dict(meta))
    print("Вся библиотека", len(data), dict(counts[0]))
    print(
        "В 11 коллекциях",
        len(targets),
        "записей,",
        sum(counts[1].values()) - counts[1]["hits"],
        "вложений",
        dict(counts[1]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    fitz.TOOLS.mupdf_display_warnings(False)
    fitz.TOOLS.mupdf_display_errors(False)
    db = connect(root)
    try:
        private = HERE / "private"
        private.mkdir(exist_ok=True)
        with (private / "index.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("key", "parent", "type", "status", "hits"))
            scan(root, db, writer)
    finally:
        db.close()
