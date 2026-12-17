"""Проверка представления синтетического цикла без запуска решателей и записи файлов."""
import json
import math
import re
import unittest

import build


def source(name):
    return build.read_csv((build.HERE.parent / name).read_bytes())


class ViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = build.render()
        cls.series = json.loads(cls.page.split('id="cycle">')[1].split("</script>")[0])
        cls.b = cls.series["blood"]

    def test_self_contained(self):
        self.assertNotIn(build.MARKER, self.page)
        self.assertNotRegex(self.page, r"(?i)https?:|file:|<[^>]*\b(?:src|href)\s*=|\bfetch\s*\(")
        self.assertEqual(self.page.count('class="plot"'), 6)
        self.assertEqual(set(self.series["sha256"]), {*build.SOURCES, "build.py", "template.html"})
        self.assertLess(self.series["maxError"], 1e-7)
        self.assertEqual(self.series["step"], 0.5)
        self.assertEqual(len(self.b["LV"]), 1601)

    def test_chambers(self):
        for i, expected in ((333, (-43.143704797557405, -44.877892167361594)),
                            (479, (-61.66345681114784, -61.66345679983772,
                                   18.894992273111626, 20.84086436059784))):
            values = [self.b[k][i] - self.b[k][0] for k in build.CHAMBERS]
            for a, b in zip(values, expected):
                self.assertAlmostEqual(a, b, delta=1e-8)
            if i == 479:
                self.assertAlmostEqual(math.fsum(values), -83.59105697727608, delta=1e-8)
                self.assertAlmostEqual(math.fsum(values[1:]), -21.92760016612824, delta=1e-8)

    def test_valve_integrals(self):
        # Независимый контроль по готовой сводке, не вход для построения HTML.
        target = {r["edge"]: float(r["integral_ml"]) for r in source("flow/flows.csv")}
        for ventricle, edges in (("LV", ("MV", "AV")), ("RV", ("TV", "PV"))):
            v = self.b[ventricle]
            for sign, edge in zip((1, -1), edges):
                q = (max(0, sign * (y - x)) / 0.0005 for x, y in zip(v, v[1:]))
                self.assertAlmostEqual(math.fsum(q)*0.0005, target[edge], delta=1e-8)

    def test_curves(self):
        wave = source("pulse.csv")
        for region, peak_ms in (("soft", 544), ("arm", 551.5), ("fat", 537.5), ("lung", 231.5)):
            entry = self.series["tissue"][region]
            self.assertEqual(entry["peak"] * 0.5, peak_ms)
            for law in build.LAWS:
                v = entry["curves"][law]
                self.assertEqual(len(v), 1601)
                self.assertEqual(v[0], 0)
                for x, row in zip(v, wave):
                    ratio = math.exp(float(row[f"{region}_{law}_dln_R"]))
                    self.assertAlmostEqual(1 + x/100, ratio, delta=6e-13)
        lung = self.series["tissue"]["lung"]
        self.assertEqual(lung["ref"], 142)
        self.assertAlmostEqual(lung["curves"]["parallel"][479], -5.90320968245, delta=1e-8)

    def test_reject_bad_inputs(self):
        original = [source(name) for name in build.SOURCES]
        for table, field, value in ((0, "time_s", "0"), (0, "B_LV_ml", "125"),
                                    (2, "time_s", "0"), (2, "arm_series_dln_R", "nan"),
                                    (2, "lung_fricke_dln_R", "0.8"), (1, "base_rho", "10")):
            with self.subTest(field=field):
                rows = [[r.copy() for r in group] for group in original]
                if table == 1:
                    row = next(r for r in rows[1] if r["case"] == "interior_test")
                else:
                    row = rows[table][2]
                row[field] = value
                with self.assertRaises(ValueError):
                    build.prepare(*rows)

    def test_documentation_links(self):
        body = (build.HERE / "README.md").read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", body):
            if not link.startswith("private/"):
                self.assertTrue((build.HERE / link).is_file(), link)


if __name__ == "__main__":
    unittest.main()
