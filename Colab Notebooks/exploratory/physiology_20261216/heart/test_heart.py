"""Автономные проверки размерностей, совместимости и отказов."""

import unittest
from math import nan
from itertools import product

import check
import heart as h


class Checks(unittest.TestCase):
    def test_examples(self):
        rows = h.local()
        self.assertEqual(len(rows), 4)
        self.assertEqual(h.table(), (h.HERE / "reservoir.csv").read_bytes())
        for row in rows:
            a, b, c, d = (row[k] for k in ("A1", "A2", "C1", "C2"))
            H = row["upper_h"]
            self.assertGreater(H, 0)
            for s, t in ((1, "rise"), (-1, "fall")):
                u, v = (row[f"out{i}_if_{t}"] for i in (1, 2))
                self.assertAlmostEqual(a - u, s * H)
                self.assertAlmostEqual(b - v, -s * H)
                self.assertAlmostEqual(u + v - c - d, a + b - c - d)
                for x in (0, u - c, u + v - c - d):
                    self.assertGreaterEqual(x + row["rest_initial_min"], -1e-8)
                    self.assertLessEqual(x, row["rest_free_min"] + 1e-8)

    def test_bound_by_enumeration(self):
        for a, b in product(range(7), repeat=2):
            candidates = {a - q for q in range(a + b + 1)}
            limit = max(candidates & {-x for x in candidates})
            self.assertEqual(limit, min(a, b))
            for s in (-1, 1):
                u, v = h.pulse((a, b), (1, 2), s, limit)
                self.assertIn(a - u, candidates)
                self.assertEqual(u + v, a + b)
            with self.assertRaises(ValueError):
                h.pulse((a, b), (0, 0), 1 if a <= b else -1, limit + 0.001)

    def test_invalid_span(self):
        a, b = h.read("flows")[:2]
        h.reservoir(a, b)
        for k, v in (
            ("rr", "2"),
            ("version", "v2"),
            ("start", "0"),
            ("closed_possible", "0"),
            ("stop", "22"),
        ):
            with self.assertRaises(ValueError):
                h.reservoir(a, {**b, k: v})

    def test_global_balance(self):
        a, b = h.read("flows")[:2]
        for k in ("V", "P", "small", "large", "dB"):
            with self.assertRaises(ValueError):
                h.reservoir(a, {**b, k: float(b[k]) + 0.01})

    def test_lumen(self):
        x, y = h.change_in_lumen([80, 100], [120, 90], [20, 30], [25, 32])
        self.assertAlmostEqual(x + y, (120 * 25 + 90 * 32 - 80 * 20 - 100 * 30) / 1000)
        # Постоянная площадь в обеих фазах допускает изменение объёма.
        self.assertEqual(h.change_in_lumen([100], [100], [20], [30]), (0, 1))
        for args in (([0], [1], [2], [3]), ([1], [1], [1, 1], [1]), ([], [], [], [])):
            with self.assertRaises(ValueError):
                h.change_in_lumen(*args)

    def test_integral(self):
        # Приращение в мл за 0,1 с равно одному мл.
        self.assertAlmostEqual(
            h.interval_integral([0, 40, 100], [20, 28, 40], [10] * 3, [10] * 3), 1
        )
        for t, branch in (([0, 0], [0, 0]), ([0, 1], [None, 1]), ([0, 1], [1]), ([0, 1], [nan, 0])):
            with self.assertRaises(ValueError):
                h.interval_integral(t, [1, 1], [1, 1], branch)

    def test_delay(self):
        r = ("x", 1, -1, 1)
        self.assertEqual(h.event_delay(r, ("x", 1, -30, -20)), (-31, -19))
        self.assertEqual(h.event_delay(r, ("x", 1, 0, 2)), (-1, 3))
        for other in (("y", 1, 0, 1), ("x", 2, 0, 1), ("x", 1, None, 1), ("x", 1, 1, 0)):
            with self.assertRaises(ValueError):
                h.event_delay(r, other)

    def test_content(self):
        a = dict(
            cavities=(60, 1, "explicit"), residual=(20, 0.5, "explicit"), wall=(20, 0.1, "explicit")
        )
        self.assertEqual(h.amount(a), (100, 72))
        b = {**a, "wall": (20, 0.2, "explicit")}
        g, f = h.split(a, b)
        self.assertEqual(g, 0)
        self.assertAlmostEqual(f, 2)
        b = {**a, "cavities": (40, 1, "explicit")}
        self.assertAlmostEqual(sum(h.split(a, b)), -20)
        eff = {**a, "wall": (20, None, "effective")}
        self.assertEqual(h.amount(eff), (100, 70))
        with self.assertRaises(ValueError):
            h.split(a, eff)
        for wrong in (
            {"wall": (20, 0.1, "effective")},
            {"residual": (20, 1.1, "explicit")},
            {"cavities": (20, 0.1, "explicit")},
            {"wall": (-1, 0.1, "explicit")},
        ):
            with self.assertRaises(ValueError):
                h.amount({**a, **wrong})

    def test_sources(self):
        check.manifest()


if __name__ == "__main__":
    unittest.main()
