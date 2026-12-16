"""Проверка состава таблиц. В дополнительном режиме сверяет подлинники без сети."""

import argparse
import csv
import hashlib
from pathlib import Path
import sqlite3
import unicodedata

from heart import HERE, require

SNAPSHOT = "7dc4839f34fa4f6636c12ec7ca5eebc0fe62729922614ba55018f32e1c5b532a"
HEADER = "tissue,observable,baseline,pulse,waveform,reference,delay,conditions,method,n,source,locator,limits".split(
    ","
)


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        r = csv.DictReader(stream)
        if name == "evidence.csv":
            require(r.fieldnames == HEADER, "Нарушена схема evidence.csv")
        records = list(r)
    for row in records:
        require(None not in row and all(v and v.strip() for v in row.values()), "Пропуск в таблице")
    return records


def manifest():
    sources = rows("sources.csv")
    evidence = rows("evidence.csv")
    require(len(sources) == len({r["sha256"] for r in sources}) == 16, "Проверьте версии")
    require(len(evidence) == 19, "Изменилось число наблюдений")
    refs = {
        s["study"] + ", https://doi.org/" + s["doi"] for s in sources if s["role"] == "основной"
    }
    require(len(refs) == 13 and refs == {r["source"] for r in evidence}, "Несогласованные ссылки")
    for s in sources:
        require(len(bytes.fromhex(s["sha256"])) == 32, "Проверьте SHA")
        require(
            all(1 <= int(n) <= int(s["pdf_pages"]) for n in s["checked_pages"].split()),
            "Нет страницы",
        )
    return sources


def connect(root):
    backup = root.resolve() / "zotero.sqlite.bak"
    require(hashlib.sha256(backup.read_bytes()).hexdigest() == SNAPSHOT, "Другая версия снимка")
    db = sqlite3.connect(backup.as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    return db


def attachment(root, db, version):
    parent, key = version.split("/")
    data = db.execute(
        """SELECT att.path FROM itemAttachments att
        JOIN items child ON child.itemID=att.itemID
        JOIN items base ON base.itemID=att.parentItemID
        WHERE base.key=? AND child.key=? AND att.contentType='application/pdf'""",
        (parent, key),
    )
    ((name,),) = data.fetchall()
    require(name.startswith("storage:"), "Не локальное вложение")
    base = (root / "storage" / key).resolve()
    pdf = (base / name[8:]).resolve()
    require(pdf.parent == base and base.parent == (root / "storage").resolve(), "Неверное вложение")
    return pdf


def originals(root, sources):
    import fitz

    db = connect(root)
    try:
        children = db.execute("""SELECT COUNT(*) FROM itemAttachments a
            JOIN items i ON i.itemID=a.parentItemID WHERE i.key='W5A7FDIB'""").fetchone()[0]
        require(children == 0, "Проверить новое вложение")
        for s in sources:
            code = s["version"]
            if code.startswith("PMC"):
                pdf = HERE / "private" / (code.split(".")[0] + ".cloud")
            else:
                pdf = attachment(root, db, code)
            require(hashlib.sha256(pdf.read_bytes()).hexdigest() == s["sha256"], code)
            with fitz.open(pdf, filetype="pdf") as doc:
                require(len(doc) == int(s["pdf_pages"]), code)
                for page in s["checked_pages"].split():
                    require(doc[int(page) - 1].get_text().strip(), code)
                # В старой статье Суги DOI нет в печатном экземпляре.
                if s["study"] not in ("Gaw 2010", "Suga 1971"):
                    text = unicodedata.normalize("NFKC", "".join(p.get_text() for p in doc))
                    require(s["doi"].lower() in "".join(text.lower().split()), code)
        print("Проверены снимок, 4 вложения Zotero и 12 PDF из PMC.")
    finally:
        db.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--originals", type=Path, metavar="ROOT", help="Каталог снимка и storage")
    args = cli.parse_args()
    sources = manifest()
    print("Таблица содержит 19 наблюдений по 13 первичным исследованиям.")
    if args.originals:
        originals(args.originals, sources)
