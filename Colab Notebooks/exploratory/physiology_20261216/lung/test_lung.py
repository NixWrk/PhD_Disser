"""Проверки физического баланса, оцифровки и состава свидетельств."""
import csv
from pathlib import Path
import unittest
from xml.etree import ElementTree

from read_curves import PAPERS, metrics
from plot import draw
from volume import balance, scale_check
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class Balance(unittest.TestCase):
    def test_constant_and_units(self):
        x = balance([0, .1, .6], [60, 60], [40, 40], convention="bins")
        np.testing.assert_allclose(x, [0, 2, 12])

    def test_trapezoid_exact_ramp(self):
        t = np.array([0, .2, .3, .7])
        y = balance(t, 10*t, 0*t, convention="nodes")
        np.testing.assert_allclose(y, 5*t*t)

    def test_no_forced_closure(self):
        y = balance([0, .25, 1], [200, 80], [80, 110], convention="bins")
        np.testing.assert_allclose(y, [0, 30, 7.5])
        self.assertNotEqual(np.ptp(y), y[-1])

    def test_unknown_baseline(self):
        x = [0, .25, .75, 1.]
        q = [130, 100, 70]
        v = [100, 100, 100]
        rel = balance(x, q, v, convention="bins")
        for start in [400, 500]:
            absolute = balance(x, q, v, initial_ml=start, convention="bins")
            np.testing.assert_allclose(absolute-start, rel)
        self.assertEqual(rel[-1], 0.)

    def test_same_total_flow_different_volume(self):
        t = [0, .25, .5]
        a = [140, 60]
        v = [60, 140]
        self.assertEqual(sum(a), sum(v))
        self.assertEqual(np.ptp(balance(t, a, v, convention="bins")), 20.)
        self.assertEqual(np.ptp(balance(t, a, a, convention="bins")), 0.)

    def test_aggregate_before_extrema(self):
        t = [0, .2, .5]
        u = np.array([100, 120])
        v = np.array([130, 100])
        l = balance(t, u, v, convention="bins")
        r = balance(t, v, u, convention="bins")
        both = balance(t, u+v, v+u, convention="bins")
        np.testing.assert_allclose(l+r, both)
        self.assertLess(np.ptp(both), np.ptp(l)+np.ptp(r))

    def test_unmeasured_boundary(self):
        x = balance([0, .5, 1.], [8, 8], [9, 9], convention="bins", other=[1, 1])
        np.testing.assert_allclose(x, 0.)

    def test_bad_time_and_data(self):
        for t,a,v in [([0, 0, 1], [1, 2], [1, 2]), ([0, .1, 1], [1, np.nan], [1, 1]),
                      ([0, 1], [1, 2], [1, 2]), ([0, .3, 1], [1, 2], [1, 2, 3])]:
            self.assertRaises(ValueError, balance, t, a, v, convention="bins")
        self.assertRaises(ValueError, balance, [0, 1, 2], [1, 2], [2, 3],
                          convention="bins", initial_ml=0)

    def test_scale_and_holdout(self):
        a = np.array([1., 2., 4., 7., 8.])
        v = np.array([1., 3., 1., 2., 1.])
        d = np.cumsum((a-v)*.05)
        for row in scale_check(a, v, d, split=3):
            self.assertAlmostEqual(row["scale_A"], .05)
            self.assertAlmostEqual(row["max_abs_error_held_ml"], 0.)
        d[-1] += 4
        for row in scale_check(a, v, d, split=3):
            self.assertAlmostEqual(row["scale_A"], .05)
            self.assertAlmostEqual(row["max_abs_error_held_ml"], 4.)
        self.assertRaises(ValueError, scale_check, a, a*2, -a, split=3)


class Evidence(unittest.TestCase):
    def test_sources(self):
        records = read("evidence.csv")
        self.assertEqual(list(records[0]), ("tissue observable baseline pulse waveform reference delay "
                                           "conditions method n source locator limits").split())
        self.assertEqual(len(records), 10)
        self.assertTrue(all(None not in r and all(r.values()) for r in records))
        self.assertTrue(all("https://doi.org/" in r["source"] and "198312000" not in r["source"]
                            for r in records))
        self.assertEqual(sum("Только авторское резюме" in r["locator"] for r in records), 2)
        for r in read("zotero.csv")[:2]:
            self.assertTrue(any(r["item"] in x["locator"] and r["attachment"] in x["locator"]
                                for x in records))

    def test_traces(self):
        for key in PAPERS:
            subset = [r for r in read("curves.csv") if r["source"] == key]
            self.assertEqual([int(r["frame"]) for r in subset], list(range(1,36)))
            data = np.array([[float(r[k]) for r in subset] for k in ("A_ml_s","B_ml_s","C_ml_s","D_ml")])
            info = metrics(key, data)
            self.assertGreater(info["max_volume_frame"], info["max_difference_frame"])
            self.assertGreater(info["range_ml"], info["max_ml"])
            self.assertNotEqual(info["end_ml"], 0.)
            data[1] = -data[1]
            self.assertRaises(ValueError, metrics, key, data)

    def test_raster_integration(self):
        r = read("curve_ms.csv")
        self.assertEqual(len(r), 35)
        t, q, change = [np.array([float(x[k]) for x in r]) for k in ("G_time_ms","E_ml_s","G_ml")]
        z = balance(t/1000, q, np.zeros_like(q), convention="nodes")
        self.assertAlmostEqual(t[change.argmax()], 325.308, places=2)
        self.assertAlmostEqual(max(abs(z-change+change[0])), .645, places=3)
        self.assertGreater(z[-1], 4)

    def test_figure(self):
        fig = draw()
        self.assertEqual((HERE/"curves.svg").read_text(encoding="utf-8"), fig)
        self.assertEqual(len(ElementTree.fromstring(fig).findall(".//{*}circle")), 315)


if __name__ == "__main__":
    unittest.main()
