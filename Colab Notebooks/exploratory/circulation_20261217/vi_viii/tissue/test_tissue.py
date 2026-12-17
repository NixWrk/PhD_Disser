"""Проверки отбора, источников, единиц и границ интерпретации. Сетевых вызовов нет."""
import csv
import json
from math import sqrt
import re
from statistics import mean, stdev
import unittest
from xml.etree import ElementTree as ET

import screen_tissue as s


class Screening(unittest.TestCase):
    def test_scoped_library(self):
        items = {
            "a": dict(collections=[39, 3], title="Intercostal muscle blood flow"),
            "b": dict(collections=[3], title="Лёгкие", abstractNote="Кровоток"),
            "c": dict(collections=[111], title="Forearm blood volume"),
            "d": dict(collections=[], title="Other"),
        }
        self.assertEqual([(t, m) for t, m, *_ in s.local(items)], [(0, True), (1, True)])

    def test_normalization(self):
        self.assertEqual(s.clean("Pressure‐dependent, ¹"), s.clean("pressure dependent ¹"))
        self.assertEqual(s.doi("https://doi.org/10.1113/EP093687 "), "10.1113/ep093687")

    def test_complete_retrieval(self):
        for ids in (["1"], ["1", "1"], ["1", "abc"]):
            with self.assertRaises(ValueError):
                s.parse_hits(dict(idlist=ids, count="2"))
        self.assertEqual(s.parse_hits(dict(idlist=["10", "9"], count="2")), {"9", "10"})

    def test_xml_fields_and_no_cited_doi(self):
        doc = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>5</PMID>
        <Article><ArticleTitle>Pulse <i>time</i>.</ArticleTitle></Article></MedlineCitation>
        <PubmedData><ArticleIdList><ArticleId IdType="doi">10.0/AB</ArticleId>
        </ArticleIdList><ReferenceList><ArticleId IdType="doi">10.1/ignored</ArticleId>
        </ReferenceList></PubmedData></PubmedArticle></PubmedArticleSet>"""
        record = dict(s.articles(doc))["5"]
        self.assertEqual(record["title"], "Pulse time.")
        self.assertEqual(record["doi"], "10.0/ab")
        self.assertFalse(record["abstract"])

    def test_public_register(self):
        rows = s.decisions()
        self.assertEqual(len(rows), len({r["PMID"] for r in rows}))
        self.assertEqual(s.digest(r["PMID"] for r in rows), s.SELECTION_SHA256)
        self.assertEqual(len(rows), len({s.doi(r["DOI"]) for r in rows}))
        self.assertEqual(s.Counter(r["Проверено"] for r in rows),
                         {"HTML": 13, "BioC": 6, "резюме": 13, "заголовок": 2})
        for row in rows:
            self.assertRegex(row["Ссылка"], r"^https://(pubmed|pmc)\.ncbi\.nlm\.nih\.gov/")
            self.assertRegex(row["DOI"], r"^10\.\d{4,9}/\S+$")
        with (s.ROOT / "screening.csv").open(encoding="utf-8", newline="") as fp:
            summary = list(csv.DictReader(fp))
        self.assertEqual([x["запрос"] for x in summary[:-2]], list(s.TERMS))
        self.assertEqual(sum(int(x["PMID"]) for x in summary[:-2]), 436)
        self.assertEqual(sum(int(x["в таблице"]) for x in summary[-2:]), len(rows))

    def test_reject_false_abstract_and_duplicate(self):
        row = next(r for r in s.decisions() if r["PMID"] == "13578699")
        data = {"13578699": dict(title="test", doi=row["DOI"], year=row["Год"],
                                author=row["Автор"], local=False, abstract="")}
        with self.assertRaisesRegex(ValueError, "Нет резюме"):
            s.verify([dict(row, Проверено="резюме")], data, set())
        with self.assertRaisesRegex(ValueError, "Повтор"):
            s.verify([row, row], data, set())
        with self.assertRaisesRegex(ValueError, "DOI"):
            s.verify([dict(row, DOI="10.0/wrong")], data, set())

    def test_stock_and_fraction(self):
        # Условные объёмы в мл. Изменение запаса при расширении не равно изменению доли.
        b, w, db, dw = 2., 100., 1., 10.
        self.assertAlmostEqual((b + db) / (w + dw) - b / w, (db - (b / w) * dw) / (w + dw))
        self.assertNotAlmostEqual((b + db) / (w + dw) - b / w, db / w)
        # При одном среднем расходе различимы две разные траектории запаса.
        def balance(qin, qout):
            trace = [0.]
            for a, v in zip(qin, qout, strict=True):
                trace.append(trace[-1] + (a - v) * 0.5)
            return trace
        self.assertEqual(mean([3, 1]), mean([2, 2]))
        self.assertEqual(balance([2, 2], [2, 2]), [0., 0., 0.])
        self.assertEqual(balance([3, 1], [2, 2]), [0., 0.5, 0.])

    def test_amplitude_bound(self):
        # Нулевая средняя и единичный размах не требуют симметрии.
        profile = [-0.25, -0.25, -0.25, 0.75]
        self.assertEqual(mean(profile), 0)
        self.assertEqual(max(profile) - min(profile), 1)
        for stock in (0, 1, 5, 7, 8):
            limit = min(stock / -min(profile), (8 - stock) / max(profile))
            self.assertTrue(all(0 <= stock + limit * g <= 8 for g in profile))
            self.assertFalse(all(0 <= stock + (limit + 0.01) * g <= 8 for g in profile))

    def test_sum_of_regional_ranges(self):
        def span(x):
            return max(x) - min(x)
        x, y = [2, 3, 2], [6, 5, 6]
        total = [a + b for a, b in zip(x, y, strict=True)]
        self.assertEqual(span(total), 0)
        self.assertLess(span(total), span(x) + span(y))


@unittest.skipUnless((s.OUT / "papers.json").exists(), "Нет локальной выдачи")
class LocalPapers(unittest.TestCase):
    def test_metadata(self):
        papers = json.loads((s.OUT / "papers.json").read_bytes())
        hits = {k: {i for i, d in papers.items() if k in d["groups"]} for k in s.TERMS}
        with (s.PARENT / "catalogue.csv").open(encoding="utf-8-sig", newline="") as stream:
            old = {r["identifier"] for r in csv.DictReader(stream) if r["source"] == "MED"}
        chosen = s.verify(s.decisions(), papers, old)
        self.assertEqual(s.summary(papers, hits, old, chosen), (s.ROOT / "screening.csv").read_text(encoding="utf-8"))

    def table(self, pmid, header):
        path = s.OUT / "xml" / (pmid + ".xml")
        if not path.exists():
            self.skipTest("Нет локального полного текста " + pmid)
        tables = [t.text for t in ET.parse(path).findall(".//passage/text") if header in (t.text or "")]
        self.assertEqual(len(tables), 1)
        return tables[0]

    def test_ugander_table_one_ml(self):
        table = self.table("19878570", "PBVV (ml)\tSV (ml)")
        values = [int(x) for x in re.findall(r"\t[MF]\t\d+\t(\d+)\t", table)]
        self.assertEqual((len(values), min(values), max(values)), (10, 22, 62))
        self.assertEqual(mean(values), 48.2)
        self.assertEqual(round(stdev(values) / sqrt(len(values))), 5)
        self.assertIn("48 ± 5", table)

    def test_bier_table_one_percent(self):
        table = self.table("30457202", "Amplitude (%)\tChemical shift")
        healthy = table.split("Mean")[0]
        values = [float(x) for x in re.findall(r"\t[MF]\t\d+\t[^\t]+\t[^\t]+\t[^\t]+\t([0-9.]+)\t", healthy)]
        self.assertEqual((len(values), min(values), max(values)), (8, 6.3, 14.3))
        self.assertAlmostEqual(mean(values), 9.75)
        self.assertEqual(round(stdev(values), 1), 2.9)
        self.assertIn("\t9.7\t", table)  # в публикации 9,7, из округлённых строк 9,75


if __name__ == "__main__":
    unittest.main()
