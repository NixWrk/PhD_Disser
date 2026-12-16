"""Повторная сверка локальных версий публикаций. Сетевых запросов нет."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

from bs4 import BeautifulSoup
import fitz
from zotero_scan import DIGEST

HERE = Path(__file__).resolve().parent
LOCAL = HERE / "private"
PMC = {"U09": ("u09.html", "PMC2773236", "8aee2841eba8356c", 8),
       "K13": ("a13.html", "PMC3850930", "318a2aa61f2ddab0", 8),
       "W19": ("w19.html", "PMC6844066", "fa0b700d049ccc52", 15),
       "N21": ("PMC8554972.html", "PMC8554972", "7af5cfe4a5feae10", 11),
       "H22": ("PMC9387743.html", "PMC9387743", "", 0),
       "K24": ("PMC11318387.html", "PMC11318387", "0ef9225127d6d78e", 0)}
INDEX = {"U09": "19878570", "K13": "24066703", "W19": "31707989", "N21": "34706735",
         "H22": "35938411", "K24": "39135706", "C11": "21698712", "N04": "15308936",
         "F05": "15654250", "M20": "31873068"}


def require(ok, code):
    if not ok:
        raise ValueError(code)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(name):
    with (HERE/name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def publications():
    index = {}
    for key in ("records", "transit", "lungcycle", "retraction"):
        data = json.loads((LOCAL/(key + ".json")).read_bytes())
        for record in data["resultList"]["result"]:
            index[record["id"]] = record
    retracted = index["6416748"]
    require("Retracted Publication" in retracted["pubTypeList"]["pubType"]
            and any(c["type"] == "Retraction in" and c["id"] == "3545676"
                    for c in retracted["commentCorrectionList"]["commentCorrection"])
            and index["3545676"]["doi"] == "10.1097/00003246-198703000-00039", "Статус отзыва")
    table = {r["source"].split()[0]: r["source"].split("https://doi.org/")[-1].lower()
             for r in read("evidence.csv")}
    require(set(table) == set(INDEX), "Перечень источников")
    for key, pmid in INDEX.items():
        record = index[pmid]
        require(record["doi"].lower() == table[key] and
                "Retracted Publication" not in record["pubTypeList"]["pubType"], key)
        if key in PMC:
            html, pmc, prefix, pages = PMC[key]
            require(record["pmcid"] == pmc, key)
            doc = BeautifulSoup((LOCAL/html).read_bytes(), "html.parser")
            require(doc.select_one('meta[name=citation_doi]')["content"].lower() == table[key], key)
            if prefix:
                path = LOCAL/(pmc + "-oa.pdf")
                require(digest(path).startswith(prefix), key)
                with fitz.open(path) as src:
                    require(not pages or len(src) == pages, key)
    print("Сверены 10 DOI и связь отозванной работы с уведомлением об отзыве.")


def bibliography(snapshot):
    require(digest(snapshot) == DIGEST, "Изменился снимок")
    db = sqlite3.connect(snapshot.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA temp_store=MEMORY")
    for rec in read("zotero.csv"):
        query = """SELECT a.path FROM itemAttachments a
            JOIN items parent ON parent.itemID=a.parentItemID
            JOIN items child ON child.itemID=a.itemID
            JOIN collectionItems ci ON ci.itemID=parent.itemID
            JOIN collections c ON c.collectionID=ci.collectionID
            WHERE parent.key=? AND child.key=? AND c.key='5USE6JBL' AND a.contentType='application/pdf'"""
        matches = list(db.execute(query, (rec["item"], rec["attachment"])))
        require(len(matches) == 1 and matches[0][0].startswith("storage:"), rec["item"])
        root = (snapshot.parent / "storage" / rec["attachment"]).resolve()
        source = (root / matches[0][0][8:]).resolve()
        require(source.is_relative_to(root) and digest(source).startswith(rec["pdf_sha256_prefix"]),
                rec["attachment"])
    db.close()
    print("Сверены четыре пары ключей и версии вложенных PDF.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--snapshot", type=Path)
    args = cli.parse_args()
    publications()
    if args.snapshot:
        bibliography(args.snapshot)
