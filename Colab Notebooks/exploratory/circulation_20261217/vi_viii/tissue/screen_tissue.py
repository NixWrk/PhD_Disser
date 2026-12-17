"""Отбор литературы VIII. Публикации из сетевых запросов сохраняются только в private/."""
import argparse
import csv
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parents[1]
OUT = ROOT / "private"
SNAPSHOT = PARENT / "private" / "books.json"
STATUS = "exploratory_hypothesis_not_validated"
VERSIONS = {
    SNAPSHOT: "3b53fa8ff4f7fb2a598e910485f5d02f2f391a8f23b5e98fcee3bea08a5a5101",
    PARENT / "catalogue.csv": "ed18118eb3a3bdd4b8bd00c4a432e1b00db066f98eb037f5d95f457c251d903a",
    PARENT / "tissue.psv": "8b771d74f27d9851eb9dff368adea6068df52e67dd98561e0822ccb0f2b12f27",
}
SUPPLEMENT = {"33467344"}  # Ранее разобрана по резюме в tissue.psv.
SELECTION_SHA256 = "35a1dfbee33fc12121912ac705dff2984f3c4a05442519b41423f560a46851ab"
CUTOFF = ' AND ("1800/01/01"[dp] : "2026/12/17"[dp])'
TERMS = {
    "wall": ("intercostal*|chest wall|pectoralis|parasternal|respiratory muscle*",
             "blood volume|total hemoglobin|total haemoglobin|pulse arrival|pulse transit|blood pulsation*|pulsatile blood|photoplethysmograph*|microvascular blood flow"),
    "fat": ("adipose tissue|subcutaneous fat|adipose layer",
            "microvascular blood volume|fractional blood volume|vascular volume fraction|blood volume fraction|pulsatile blood|blood pulsation*|pulse arrival time|pulse transit time|blood content|capillary blood volume"),
    "arm": ("forearm|upper arm|biceps brachii|brachioradialis",
            "arterial pulse volume|volume pulse|pulse volume|blood volume pulsation*|pulsatile blood volume|pulse arrival time|pulse transit time|blood volume pulse|volume pulsations|pulsatile changes"),
    "muscle": ("muscle|skeletal muscles",
               "near infrared|NIRS|optical spectroscopy|photoplethysmograph*|pulse wave imaging",
               "pulse arrival time|pulse transit time|cardiac pulsation*|blood volume pulse|arterial pulsation*|cardiac oscillation*|pulsatile blood volume"),
    "lung": ("pulmonary blood volume|lung blood volume|pulmonary capillary blood volume|pulmonary microvascular blood volume",
             "blood volume variation*|cardiac cycle|pulsatility|heart cycle|cardiac pulsation*|pulse wave|pulsatile|cardiac oscillation*"),
    "fraction": ("adipose tissue|forearm muscle|skeletal muscle",
                 "microvascular blood volume|blood volume fraction|microvascular volume|fractional blood volume",
                 "perfusion|blood flow|flow velocity|transit time",
                 "humans|human|volunteers|healthy|subjects|men|women"),
    "conductivity": ("blood conductivity|blood resistivity|conductivity of blood|electrical resistivity of blood|electrical impedance of blood",
                     "erythrocyte*|red blood cell*|flow velocity|shear rate|pulsatile flow"),
    "xenon": ("xenon|129Xe|Xe-129", "red blood cell|RBC", "cardiogenic|cardiac oscillation*|cardiogenic oscillation*|cardiac pulsatility"),
    "fat_pulse": ("adipose|adiposity|subcutaneous fat|adipose tissue thickness|fat layer",
                  "pulsatile component|photoplethysmographic pulse|blood volume pulse|cardiac pulsation*|pulse arrival|pulse amplitude|cardiac cycle|pulsatile blood flow",
                  "infrared|spectroscopy|optical|photoplethysmography|ultrasound"),
    "arm_volume": ("forearm|upper arm|brachial artery",
                   "pulsatile expansion|amplitude of the volume pulse|arterial volume change*|volume pulsation*|arterial volume pulse|volume pulse amplitude|pulsatile volume|forearm compliance"),
    "shear": ("electrical conductivity|electrical resistivity|blood conductivity|electrical impedance",
              "flowing blood|blood flow velocity|shear rate|pulsatile blood",
              "erythrocyte*|red blood cell*|hematocrit|haematocrit|blood resistivity"),
    "wall_flow": ("intercostal*|chest wall|pectoralis",
                  "NIRS|diffuse correlation spectroscopy|near-infrared spectroscopy",
                  "hemoglobin|haemoglobin|perfusion|blood flow|blood volume|pulse wave"),
    "stock": ("subcutaneous adipose tissue|subcutaneous fat|white adipose tissue|adipose layer|intercostal muscle*|pectoral muscle*",
              "blood volume|vascular fraction|fractional blood|vascular space|blood content|capillary volume",
              "blood flow|perfusion|positron emission tomography|contrast enhanced ultrasound|spectroscopy|plethysmography|dynamic contrast"),
    "cycle": ("forearm|upper arm|muscle tissue|skeletal muscle",
              "cardiac cycle|pulsatile|cardiac frequency|cardiac oscillation*|pulse delay",
              "diffuse correlation spectroscopy|diffuse optical spectroscopy|diffuse optical imaging|near infrared spectroscopy|volumetric plethysmography|pulse wave imaging|microvascular flow"),
    "frequency": ("blood|erythrocyte*", "100 kHz|0.1 MHz",
                  "shear rate|erythrocyte aggregation|flowing blood|blood resistivity|conductivity of blood|electrical conductivity of blood|hematocrit|haematocrit"),
}
LOCAL_REGION = re.compile(r"intercostal|chest wall|pectoralis|forearm|upper arm|adipose|subcutaneous|skeletal muscle|pulmonary|lung|мышц|жиров|предплеч|л[её]г(?:к|оч)|межр[её]бер", re.I)
LOCAL_MEASURE = re.compile(r"blood volume|blood content|pulsati|pulse (arrival|wave|transit)|perfusion|microvascular|blood flow|ha?emoglobin|кровенаполн|объ[её]м кров|перфуз|кровоток|пульсов", re.I)


def query(groups):
    return " AND ".join("(" + " OR ".join(f'"{t}"[tiab]' for t in group.split("|")) + ")"
                        for group in groups) + CUTOFF


def clean(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def doi(text):
    return re.sub(r"^(?:https?://(?:dx\.)?doi.org/|doi:\s*)", "", text.strip().casefold())


def local(books):
    """Только профильные и смежные коллекции из снимка по группировке library.py."""
    for rank, group in enumerate([set(range(39, 54)), {3, 15, 16, 17, 18, 24, 31, 32, 34, 35, 36, 38}]):
        for item in books.values():
            ids = set(item["collections"])
            if not (ids & group) or (rank and ids & set(range(39, 54))):
                continue
            text = " ".join(item.get(k, "") for k in ("title", "abstractNote"))
            match = bool(LOCAL_REGION.search(text) and LOCAL_MEASURE.search(text))
            yield rank, match, item.get("title", ""), doi(item.get("DOI", ""))


def xml_text(node):
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def articles(body):
    for art in ET.fromstring(body).findall("PubmedArticle"):
        ids = {e.attrib["IdType"]: e.text for e in art.findall("PubmedData/ArticleIdList/ArticleId")}
        pmid = art.findtext("MedlineCitation/PMID")
        if ids.get("pubmed", pmid) != pmid:
            raise ValueError("Разные PMID у одной статьи")
        part = art.find("MedlineCitation/Article")
        yield pmid, dict(title=xml_text(part.find("ArticleTitle")), doi=doi(ids.get("doi", "")),
                         author=part.findtext("AuthorList/Author/LastName", ""),
                         year=part.findtext("Journal/JournalIssue/PubDate/Year", ""),
                         pmc=ids.get("pmc", ""), abstract=xml_text(part.find("Abstract")),
                         types=[xml_text(a) for a in part.findall("PublicationTypeList/PublicationType")])


def request(action, online, **args):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/" + action + ".fcgi?" + urllib.parse.urlencode(dict(db="pubmed", **args))
    path = OUT / (hashlib.sha256(url.encode()).hexdigest() + "." + args["retmode"])
    if path.exists():
        body = path.read_bytes()
    elif online:
        for i in range(4):
            time.sleep(0.55 * (2**i))
            try:
                with urllib.request.urlopen(url, timeout=40) as response:
                    body = response.read()
                if action == "esearch":
                    json.loads(body)["esearchresult"]["idlist"]
                else:
                    if ET.fromstring(body).tag != "PubmedArticleSet":
                        raise ValueError("Не получен набор публикаций")
                path.write_bytes(body)
                break
            except (OSError, KeyError, ValueError, ET.ParseError):
                if i == 3:
                    raise
    else:
        raise FileNotFoundError("Нет сохранённого ответа. Получение с сервера требует --online")
    return body


def digest(values):
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def parse_hits(data):
    ids = set(data["idlist"])
    if len(ids) != int(data["count"]) or len(ids) != len(data["idlist"]) or not all(i.isdigit() for i in ids):
        raise ValueError("Неполная или неоднозначная выдача")
    return ids


def collect(online):
    for path, expected in VERSIONS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Изменилась версия входного файла " + path.name)
    OUT.mkdir(exist_ok=True)
    records = list(local(json.loads(SNAPSHOT.read_bytes())))
    print("Коллекции по группам и совпадению", Counter(r[:2] for r in records), flush=True)
    hits = {}
    manifest = {}
    for key, groups in TERMS.items():
        term = query(groups)
        body = request("esearch", online, term=term, retmode="json", retmax=9999)
        data = json.loads(body)["esearchresult"]
        ids = parse_hits(data)
        hits[key] = ids
        manifest[key] = dict(query=term, count=len(ids), sha256=hashlib.sha256(body).hexdigest(),
                             warnings=data.get("warninglist", {}))
        print(key, len(ids), manifest[key]["warnings"], flush=True)
    keys = sorted(set.union(*hits.values()), key=int)
    papers = {}
    batches = [keys[pos:pos+100] for pos in range(0, len(keys), 100)]
    if SUPPLEMENT - set(keys):
        batches.append(sorted(SUPPLEMENT - set(keys)))
    for batch in batches:
        body = request("efetch", online, retmode="xml", id=",".join(batch))
        rows = list(articles(body))
        pages = dict(rows)
        if set(pages) != set(batch) or len(pages) != len(rows):
            raise ValueError("Пропуск, повтор или посторонний PMID")
        papers.update(pages)
    for k, paper in papers.items():
        paper["groups"] = [name for name, ids in hits.items() if k in ids]
        paper["local"] = any((d and d == paper["doi"]) or (t and clean(t) == clean(paper["title"])) for _, _, t, d in records)
    for name, data in [("papers", papers), ("manifest", manifest)]:
        (OUT / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    with (PARENT / "catalogue.csv").open(encoding="utf-8-sig", newline="") as stream:
        old = {r["identifier"] for r in csv.DictReader(stream) if r["source"] == "MED"}
    print("Поиск, с резюме, пересечение каталога, дополнительно по ссылке",
          len(keys), sum(bool(papers[k]["abstract"]) for k in keys), len(set(keys) & old), len(papers)-len(keys))
    for field in ("doi", "title"):
        counts = Counter(clean(papers[k][field]) if field == "title" else papers[k][field]
                         for k in keys if papers[k][field])
        if any(n > 1 for n in counts.values()):
            raise ValueError("Нужна повторная проверка совпадений по " + field)
    return papers, hits, old


def decisions():
    with (ROOT / "evidence.tsv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if any(None in r or not all(r.values()) for r in rows):
        raise ValueError("Неполная строка отбора")
    return rows


def verify(rows, papers, old, full=False):
    seen = set()
    for row in rows:
        k = row["PMID"]
        if k in seen or k not in papers:
            raise ValueError("Повтор или пропуск " + k)
        seen.add(k)
        record = papers[k]
        if not record["title"] or not record["doi"]:
            raise ValueError("Нет названия или DOI " + k)
        if doi(row["DOI"]) != record["doi"] or row["Автор"].casefold() != record["author"].casefold():
            raise ValueError("Расхождение DOI или фамилии " + k)
        if row["Год"] != record["year"] or row["Каталог"] != ("да" if k in old else "нет"):
            raise ValueError("Расхождение года или каталога " + k)
        if row["Коллекции"] != ("да" if record["local"] else "нет"):
            raise ValueError("Расхождение с коллекциями " + k)
        depth = row["Проверено"]
        if depth == "резюме" and not record["abstract"]:
            raise ValueError("Нет резюме " + k)
        if depth in {"HTML", "BioC"}:
            if not record["pmc"] or f"https://pmc.ncbi.nlm.nih.gov/articles/{record['pmc']}/" != row["Ссылка"]:
                raise ValueError("Расхождение PMCID " + k)
            if full:
                verify_text(k, record, depth)
        elif depth not in {"резюме", "заголовок"} or f"https://pubmed.ncbi.nlm.nih.gov/{k}/" != row["Ссылка"]:
            raise ValueError("Некорректная глубина проверки или ссылка " + k)
    return seen


def verify_text(k, record, depth):
    path = OUT / "xml" / k
    if depth == "HTML":
        from bs4 import BeautifulSoup
        s = BeautifulSoup(path.with_suffix(".html").read_bytes(), "html.parser")
        title = s.find("h1").get_text(" ", strip=True)
        ident = s.select_one("meta[name=citation_pmid]")["content"]
        code = s.select_one("meta[name=citation_doi]")["content"]
    else:
        doc = ET.parse(path.with_suffix(".xml")).find("document/passage")
        title = doc.findtext("text")
        ident = doc.findtext("infon[@key='article-id_pmid']")
        code = doc.findtext("infon[@key='article-id_doi']")
    if ident != k or doi(code) != record["doi"] or clean(title) != clean(record["title"]):
        raise ValueError("Не совпадают статья и метаданные " + k)


def summary(papers, hits, old, chosen):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["запрос", "PMID", "с резюме", "в каталоге", "в коллекциях", "в таблице",
                     "SHA256 списка PMID"])
    all_ids = set.union(*hits.values())
    for name, ids in [*hits.items(), ("объединение", all_ids), ("дополнение", SUPPLEMENT - all_ids)]:
        writer.writerow([name, len(ids), sum(bool(papers[k]["abstract"]) for k in ids), len(ids & old),
                         sum(papers[k]["local"] for k in ids), len(ids & chosen), digest(ids)])
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", help="Получить недостающие записи из PubMed")
    parser.add_argument("--full", action="store_true", help="Сверить сохранённые полные тексты с PubMed")
    parser.add_argument("--collect", action="store_true", help="Только собрать выдачу для чтения")
    args = parser.parse_args()
    data, searches, previous = collect(args.online)
    if not args.collect:
        selected = verify(decisions(), data, previous, args.full)
        if digest(selected) != SELECTION_SHA256:
            raise SystemExit("Изменился состав публикаций в таблице отбора")
        result = summary(data, searches, previous, selected)
        (OUT / "screening.csv").write_text(result, encoding="utf-8", newline="")
        print(result)
        if result != (ROOT / "screening.csv").read_text(encoding="utf-8"):
            raise SystemExit("Выдача или отбор изменились. Сверьте результат в private/")
        print("Отбор воспроизведён.", STATUS)
