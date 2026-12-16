"""Read-only comparison with the locally consulted originals, no network access."""
import csv
import sys
from pathlib import Path

from library import OUT, digest, fitz, normalize, sources, BeautifulSoup

ROOT = Path(__file__).resolve().parent
HEAD = "record version pages locator source pmid sha256 status".split()
# All page numbers below are 1-based PDF page indices. The DOI is also
# checked against the PubMed record for each paper in evidence.csv.
LOCAL = [
    ("WH2L4R2Z", "ZMDMD6XC", "2–3", "8572189", "объём на массу", 3, "1.04"),
    ("C4NFFN5B", "5TAICDI6", "1–3, 5", "21622816", "интенсивность плато", 5, "0.111"),
    ("GWPVL5DW", "SHCZJXHA", "2–6", "31063975", "интенсивность плато", 6, "figure 4"),
    ("7BKU8B9U", "78J7TICA", "2–3, 7–8", "39825696", "доля выделенных сосудов", 8, "blood 1.3 0.2"),
    ("XRBTGKP8", "ANBWKBDK", "1", "-", "кровоток в мышце", 1, "blood flow"),
    ("DTF2FDQQ", "C9TX2BKE", "1", "-", "кровоток в жировой ткани", 1, "blood ﬂow"),
    ("6EIJQCB2", "XCQEURR9", "1", "-", "кровоток после еды", 1, "blood flow"),
    ("RT2AHW2Z", "CIVQW9GD", "1", "-", "кровоток при нагрузке", 1, "blood flow"),
    ("9EKAS3DM", "P8ZJQKJH", "1, 9", "-", "сигнал плеча и запястья", 9, "wrist"),
    ("UHVBNS3Z", "NUZKBZGS", "53–54, 65–70", "-", "расчёт по доле минутного кровотока", 53, "минутному объему"),
    ("EK7SFJCK", "U563K9DJ", "3, 5–6", "4068776", "модель накопления при постоянном оттоке", 3, "inflow pulse volume"),
]
PMC = [
    ("35834626", "PMC9448340", "andh", "рис. 1–4, 7–8, 11", "время прихода волны", 0, "0.1022"),
    ("33583154", "PMC7881095", "rb", "3, 7–8, 10", "доля эритроцитов", 8, "0.46"),
    ("25994481", "PMC4440202", "cam", "3–5", "амплитуда света", 3, "5.7%"),
    ("38667198", "PMC11048376", "ppg", "7–9, 12, 15", "интервал R–пик", 12, "372.60"),
    ("36671673", "PMC9854800", "pulsef", "2–7", "дыхание и форма волны", 6, "figure 6"),
]


def check(value, context):
    if not value:
        raise ValueError(context)


def pdf_check(path, page, anchor):
    with fitz.open(path, filetype="pdf") as doc:
        import unicodedata
        text = unicodedata.normalize("NFKC", normalize(doc[page-1].get_text()))
        check(unicodedata.normalize("NFKC", anchor) in text, (page, anchor))
        return len(doc)


def originals():
    papers, files = sources()
    records = BeautifulSoup((OUT/"metadata.src").read_bytes(), "xml")
    meta = {r.PMID.text: r.PubmedData.ArticleIdList.find("ArticleId", IdType="doi").text
            for r in records.find_all("PubmedArticle")}
    model = BeautifulSoup((OUT/"modelauthor.src").read_bytes(), "xml").PubmedArticle
    meta[model.PMID.text] = model.PubmedData.ArticleIdList.find("ArticleId", IdType="doi").text
    for parent, key, loc, pmid, role, page, token in LOCAL:
        i, kind, path, _ = files[key]
        check(kind == "application/pdf" and papers[i]["key"] == parent, key)
        pages = pdf_check(path, page, token)
        doi = next((v for v in papers[i]["fields"] if v.startswith("10.")), "нет DOI")
        if pmid != "-":
            check(doi == meta[pmid], key)
        yield [parent, key, str(pages), loc, doi, pmid, digest(path), role]
    for pmid, pmc, tag, loc, role, page, token in PMC:
        doi = meta[pmid]
        xml = (OUT/(tag+".src")).read_bytes()
        if page:
            soup = BeautifulSoup(xml, "xml")
            check(soup.find("article-id", {"pub-id-type": "doi"}).text == doi, tag)
            check(soup.find("article-id", {"pub-id-type": "pmid"}).text == pmid, tag)
            path = OUT/(tag+"pdf.src")
            pages = str(pdf_check(path, page, token))
            version = pmc + ".1.pdf"
            check((OUT/(tag+"pdf.url")).read_text().endswith(version), tag)
        else:
            soup = BeautifulSoup(xml, "lxml")
            check(soup.select_one('meta[name=citation_doi]')["content"] == doi, tag)
            check(soup.select_one('meta[name=citation_pmid]')["content"] == pmid, tag)
            check(token in soup.get_text() and "0.1876" in soup.get_text(), tag)
            path, pages, version = OUT/(tag+".src"), "нет разбивки", pmc + " HTML"
        yield [pmc, version, pages, loc, doi, pmid, digest(path), role]


if __name__ == "__main__":
    rows = [HEAD, *originals()]
    inventory = ROOT/"versions.csv"
    if sys.argv[1:] == ["--init"]:
        with inventory.open("x", encoding="utf-8", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows(rows)
    elif sys.argv[1:]:
        raise SystemExit("usage: python audit.py [--init]")
    with inventory.open(encoding="utf-8", newline="") as f:
        check(rows == list(csv.reader(f)), "source versions differ")
    print(f"Проверено полных текстов и версий: {len(rows)-1}")
