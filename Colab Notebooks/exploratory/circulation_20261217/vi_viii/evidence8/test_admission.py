"""Проверка допуска VIII без сети, индивидуальных данных и электрической модели."""

from collections import Counter
from math import cos, isfinite, pi, sqrt
from statistics import mean
import unittest
from unittest.mock import Mock

from admission import TABLE, records, select


def query(row):
    return {k: row[k] for k in ("region", "quantity", "unit", "reference", "conditions")}


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = records()
        cls.by_id = {r["id"]: r for r in cls.rows}

    def test_inventory(self):
        self.assertEqual(len(self.rows), len(self.by_id))
        self.assertEqual(len({r["doi"] for r in self.rows} - {"–"}), 10)
        self.assertEqual(len({r["zotero"] for r in self.rows} - {"–"}), 6)
        self.assertEqual(Counter(r["role"] for r in self.rows),
                         dict(compare=3, context=20, conflict=3, abstract=2))
        for r in self.rows:
            with self.subTest(row=r["id"]):
                self.assertNotIn(None, r)
                self.assertTrue(all(r.values()))
                if r["doi"] == "–":
                    self.assertEqual(r["zotero"], "UHVBNS3Z")
                else:
                    self.assertRegex(r["doi"], r"^10\.\d{4,9}/\S+$")
                    self.assertGreater(int(r["n"]), 0)
                if r["stat"] != "qualitative":
                    self.assertTrue(isfinite(float(r["value"])))
                if r["stat"] in ("mean_SEM", "mean_SD"):
                    self.assertGreater(float(r["spread"]), 0)
                if r["stat"] == "median_IQR":
                    lo, hi = map(float, r["spread"].split(","))
                    self.assertLessEqual(lo, float(r["value"]))
                    self.assertLessEqual(float(r["value"]), hi)

    def test_all_rows(self):
        eligible = {"UG1": (48, 5, "mL"), "UG2": (310, 12, "ms"), "UG3": (32, 2, "%RR")}
        for r in self.rows:
            with self.subTest(row=r["id"]):
                q = query(r)
                for purpose in ("individual", "bound", "unknown"):
                    self.assertIsNone(select(purpose=purpose, **q))
                self.assertIsNone(select(purpose="compare", **dict(q, conditions="deep_insp_hold")))
                ref = select(purpose="compare", **q)
                if r["id"] in eligible:
                    self.assertEqual((ref.mean, ref.sem, ref.unit), eligible[r["id"]])
                    self.assertEqual((ref.row, ref.n), (r["id"], 10))
                else:
                    self.assertIsNone(ref)

    def test_unreviewed_revision(self):
        text = TABLE.read_text(encoding="utf-8")
        for change in (text.replace("context", "compare", 1), text.replace("310", "301", 1),
                       text.replace("supine_free", "deep_insp_hold", 1)):
            path = Mock()
            path.read_text.return_value = change
            with self.assertRaises(ValueError):
                records(path)

    def test_peak_is_not_shift(self):
        q = query(self.by_id["UG2"])
        for field, value in (("unit", "s"), ("quantity", "shift"), ("quantity", "shape_B"),
                             ("reference", "R_to_foot"), ("region", "fat"), ("region", "left_lung")):
            self.assertIsNone(select(purpose="compare", **dict(q, **{field: value})))

    def test_ugander_table_1(self):
        # Суммы по столбцу PBVV без строк отдельных участников.
        n, total, squares = 10, 482, 25100
        sem = sqrt((squares - total**2 / n) / (n * (n - 1)))
        ref = select(purpose="compare", **query(self.by_id["UG1"]))
        self.assertEqual((ref.n, ref.mean, ref.sem), (n, round(total / n), round(sem)))

    def test_incompatible_measures(self):
        def v(key):
            return float(self.by_id[key]["value"])

        self.assertAlmostEqual(v("A2") - v("A1"), 85.4)
        self.assertAlmostEqual(v("A4") - v("A3"), 49.9)
        self.assertAlmostEqual(v("M2") - v("M1"), -2.82)
        self.assertEqual((v("S4"), v("S5")), (0.150, 0.111))
        self.assertEqual((self.by_id["L1"]["n"], self.by_id["L2"]["n"]), ("18", "16"))

    def test_shape_counterexample(self):
        # Безразмерные функции одного периода, без переноса на человека.
        x = [(1 - cos(2 * pi * j / 12)) / 2 for j in range(12)]
        y = [z**2 for z in x]
        a, b = ([z - mean(w) for z in w] for w in (x, y))
        for w in (a, b):
            self.assertAlmostEqual(mean(w), 0)
            self.assertAlmostEqual(max(w) - min(w), 1)
            self.assertEqual(w.index(max(w)), 6)
        self.assertAlmostEqual(a[3] - min(a), 0.5)
        self.assertAlmostEqual(b[3] - min(b), 0.25)
        # Сдвиг шаблона на две точки меняет оценку дополнительной задержки.
        c = a[-2:] + a[:-2]
        self.assertEqual((a.index(max(a)) - c.index(max(c))) % len(c), 10)
        self.assertEqual(c[-10:] + c[:-10], a)


if __name__ == "__main__":
    unittest.main()
