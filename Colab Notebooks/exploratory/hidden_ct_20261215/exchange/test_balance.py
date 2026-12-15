"""Run from this directory. The independent extrema checks use SciPy HiGHS."""
import math
from itertools import pairwise
import unittest

from scipy.optimize import linprog

import balance as b


class MathematicalTests(unittest.TestCase):
    def test_systole(self):
        # 100 ml total ventricular loss, 40 ml atrial gain
        self.assertAlmostEqual(b.complete_systole(-60, 900, 150, 300), -50)
        for args in [(1, 900, 150, 300), (-1, 900, -20, 200), (-1, 900, 150, 750),
                     (-1, 900, 150, 0), (math.nan, 900, 150, 300)]:
            with self.assertRaises(ValueError):
                b.complete_systole(*args)

    def test_partition(self):
        x = {"H": 100, "B_in": 60, "M_in": 35}
        self.assertEqual(b.limits(x), (0.6, 0.65))
        lo, hi = b.constant_nonblood({1: x, 2: dict(x, B_in=70, M_in=25)})
        self.assertGreater(lo, hi)

    def test_rates(self):
        self.assertEqual(b.timing_bound([1, 2, 4], [3, 5, 9]), (0, 2))
        self.assertEqual(b.timing_bound([1, 2, 3], [0, 2, 2]), (0.5, 1))
        self.assertEqual(b.timing_bound([1, 2], [4, 2]), (1, 0))
        for times in ([1], [1, 1], [2, 1]):
            with self.assertRaises(ValueError):
                b.timing_bound(times, [1, 2])

    def test_paths(self):
        self.assertEqual(list(b.lv_paths([5, 3], 6, 10, 10)),
                         [(10, 10, 10, 10), (5, 7, 10, 8), (4, 4, 8, 8)])
        for losses, left in [([-1], 0), ([5, 1], 7), ([20], 1), ([20], 15)]:
            with self.assertRaises(ValueError):
                list(b.lv_paths(losses, left, 10, 10))

    def test_noncontiguous(self):
        with self.assertRaises(ValueError):
            b.evaluate([dict(start=1, stop=2, candidate=True),
                        dict(start=3, stop=4, candidate=True)])

    def test_correction_identity(self):
        # Only a dimensionless ratio, no electrical solution.
        radial, thoracic = 2, 1
        self.assertEqual(1/radial, (thoracic/radial)/thoracic)
        self.assertNotEqual(1/radial, (radial/thoracic)/thoracic)


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = b.load()
        cls.results = b.outputs(cls.groups)

    def test_domains(self):
        self.assertEqual(len(self.results["changes"]), 40)
        for row in self.results["changes"]:
            self.assertTrue(row["below_resolution"])
            self.assertIn((row["start"], row["stop"]), pairwise(b.GRID[row["rr"]]))
            self.assertEqual(row["candidate"], row["start"] in (14, 23, 33, 1, 11))
            self.assertEqual(row["uniform_A"] is None, not row["candidate"])
        for row in self.results["summary"]:
            self.assertEqual(row["n"], 2 if row["rr"] == 2 else
                             8 if row["domain"] == "all" else 3)

    def test_independent_slope_lp(self):
        for row in self.results["rates"]:
            table = self.groups[row["version"], row["rr"]]
            suffix = "_in" if row["scope"] == "inside" else ""
            labels = ("LA", "RA") if row["chamber"] == "A" else (row["chamber"],)
            a, rhs = [], []
            for p, x in table.items():
                if row["first"] <= p <= row["last"]:
                    y = sum(x[c + suffix] for c in labels)
                    for sign in (1, -1):
                        a.append([sign, sign * x["t"], -1])
                        rhs.append(sign * y)
            res = linprog([0, 0, 1], A_ub=a, b_ub=rhs,
                          bounds=[(None, None), (0, None), (0, None)], method="highs")
            self.assertTrue(res.success)
            self.assertAlmostEqual(res.fun, row["min_error_ml"], places=7)

    def test_independent_path_lp(self):
        for row in self.results["paths"] + self.results["sensitivity"]:
            selected = [x for x in self.results["changes"] if x["candidate"] and
                        all(x[key] == row[key] for key in ("version", "rr", "scope"))]
            scope = "LV" if row["scope"] == "raw" else "LV_in"
            lv0 = self.groups[row["version"], row["rr"]][selected[0]["start"]][scope]
            for sign, label in ((1, "late_LV"), (-1, "early_LV")):
                c = [sign if x["stop"] <= row["pct"] else 0 for x in selected]
                bounds = [(-x["dV"]*row.get("share_min", 0), -x["dV"]*row.get("share_max", 1))
                          for x in selected]
                result = linprog(c, bounds=bounds,
                                 A_eq=[[1]*len(c)], b_eq=[-sum(x["dLV"] for x in selected)],
                                 method="highs")
                self.assertTrue(result.success)
                self.assertAlmostEqual(lv0 - sign * result.fun, row[label], places=7)

    def test_strict_decrease_and_timing(self):
        for step in self.results["changes"]:
            if not step["candidate"]:
                continue
            paths = [row for row in self.results["sensitivity"] if
                     all(step[k] == row[k] for k in ("version", "rr", "scope"))]
            a, z = [next(x for x in paths if x["pct"] == step[side])
                    for side in ("start", "stop")]
            for label in ("early", "late"):
                l = z[label+"_LV"] - a[label+"_LV"]
                r = z[label+"_RV"] - a[label+"_RV"]
                self.assertLess(max(l, r), 0)
                self.assertAlmostEqual(l+r, step["dV"], places=7)
            if step["rr"] == 2:
                # Three equally spaced time points. A line through the endpoints
                # misses the central time by twice the minimax error.
                ts = [self.groups[step["version"], 2][p["pct"]]["t"] for p in paths]
                da = [r["dA"] for r in self.results["changes"]
                      if all(step[k] == r[k] for k in ("version", "rr", "scope"))]
                gap = abs(ts[0] + (ts[-1] - ts[0])*da[0]/sum(da) - ts[1])
                self.assertAlmostEqual(a["time_error_ms"], gap/2, places=7)

    def test_reject_bad_shares(self):
        with self.assertRaises(ValueError):
            list(b.share_bounds([1, 2], [1, 1]))
        for lo, hi, early, late in b.share_bounds([1, 2], [0.25, 0.5]):
            self.assertEqual(lo, hi)
            self.assertEqual(early, late)

    def test_kr1_and_uniform(self):
        for row in self.results["summary"]:
            if row["domain"] == "all" and row["method"] == "half_H" and row["rr"] == 2:
                if row["scope"] == "raw":
                    self.assertAlmostEqual(row["rmse_ml"], 1.06 if row["version"] == "v1"
                                           else 5.21, places=2)
        for x in self.results["changes"]:
            if x["rr"] == 2:
                other = next(r for r in self.results["changes"] if r["start"] != x["start"]
                             and all(x[k] == r[k] for k in ("version", "rr", "scope")))
                self.assertAlmostEqual(x["uniform_A"], other["dA"], places=6)
                self.assertAlmostEqual(x["uniform_B"], (x["dB"] - other["dA"])/2, places=6)

    def test_signed_contrasts(self):
        for x in self.results["changes"]:
            if x["scope"] == "inside":
                self.assertLess(x["df_min"], 0)
                self.assertGreater(x["df_max"], 0)
        self.assertEqual(sum(r["half_start_feasible"] for r in self.results["composition"]), 0)


if __name__ == "__main__":
    unittest.main()
