"""Arithmetic proofs, counterexamples and preservation of the archived evidence."""

from io import BytesIO
from itertools import combinations, product
import math
import unittest
from unittest.mock import patch

import check
import ct
import curves
import exchange as ex
import inputs
import numpy as np


class Balance(unittest.TestCase):
    def test_exact_av_bounds(self):
        for delta in product(range(-2, 3), repeat=4):
            q = ex.circulation(delta)
            self.assertEqual(q.chambers, delta)
            # Direct enumeration of all admissible pairs on a small integer grid.
            ra, rv, la, lv = delta
            pairs = [
                (t, m)
                for t, m in product(range(4), repeat=2)
                if min(ra + t, t - rv, la + m, m - lv) >= 0
            ]
            self.assertEqual((q.tricuspid, q.mitral), min(pairs))
            self.assertTrue(all(t >= q.tricuspid and m >= q.mitral for t, m in pairs))

    def test_identical_volumes_different_flows(self):
        delta = (2, -3, 1, -2)
        a = ex.circulation(delta)
        b = ex.circulation(delta, 1, 1)
        self.assertEqual((a.chambers, a.large, a.small), (b.chambers, b.large, b.small))
        self.assertNotEqual(a.aorta, b.aorta)
        self.assertLess(ex.circulation(delta, 0, 3).small, 0)
        self.assertGreater(a.small, 0)

    def test_timing_and_closure(self):
        kw = dict(complete=True, uniform=True, closed=True, replenished=True)
        self.assertEqual(ex.full_systole(8, 3, 8, 2, **kw), (4, -4))
        for key in kw:
            with self.assertRaises(ValueError):
                ex.full_systole(8, 3, 8, 2, **{**kw, key: False})
        for ts in (0, 6, 9):
            with self.assertRaises(ValueError):
                ex.full_systole(8, ts, 8, 2, **kw)

    def test_counterexample_equal_complete_filling(self):
        # Same total in- and outflow. Opposite storage after the first step.
        scenarios = [((3, 1), (1, 3)), ((1, 3), (3, 1))]
        for seq in scenarios:
            self.assertEqual(tuple(map(sum, zip(*seq))), (4, 4))
        self.assertEqual([x[0][0] - x[0][1] for x in scenarios], [2, -2])

    def test_constraints(self):
        lows, highs = [-2, 0, -1, 1], [1, 3, 1, 4]
        points = list(product(*(range(a, b + 1) for a, b in zip(lows, highs))))
        for total in range(sum(lows), sum(highs) + 1):
            valid = [p for p in points if sum(p) == total]
            self.assertEqual(
                ex.allocation(total, lows, highs), [(min(x), max(x)) for x in zip(*valid)]
            )
        with self.assertRaises(ValueError):
            ex.allocation(10, lows, highs)

    def test_storage_and_dilution(self):
        db, df = ex.storage(10, 20, 5, 1, 3)
        self.assertEqual(db, (1, 3))
        self.assertLess(max(df), 0)
        self.assertEqual(ex.storage(10, 5, 2, -5, 8)[0], (-2, 3))
        self.assertEqual(ex.storage(10, 10, 2, 1, 1, lost=2, gained=2)[0], (-1, 3))
        with self.assertRaises(ValueError):
            ex.storage(10, 10, 8, 3, 4)

    def test_direct_by_enumeration(self):
        for a, b, c, d in product(range(3), repeat=4):
            q0, q1 = ex.circulation((b, -1, 1, -a)), ex.circulation((d, -1, 1, -c))
            for x0, x2 in product(range(4), repeat=2):
                (u, v), (lo, hi) = ex.direct_bounds(q0, q1, x0, x2, 3)
                midpoints, paths = set(), set()
                for i, o in product(range(a + 1), range(b + 1)):
                    x = x0 + i - o
                    if 0 <= x <= 3:
                        midpoints.add(x)
                        if any(x + j - p == x2 for j, p in product(range(c + 1), range(d + 1))):
                            paths.add(x)
                self.assertEqual(midpoints, {t for t in range(4) if u <= t <= v})
                self.assertEqual(paths, {t for t in range(4) if lo <= t <= hi})

    def test_relabelling_corners(self):
        for q, r, o in product(range(-4, 5), (0, 1, 3), (0, 1, 3)):
            low, high, gap = ex.relabel(q, r, o)
            values = [q + s - f * (r - o) for s, f in product((-o, r), (0, 1))]
            self.assertEqual((low, high), (min(values), max(values)))
            self.assertEqual(gap, min(abs(q + s - r + o) for s in range(-o, r + 1)))

    def test_sign_and_limits(self):
        self.assertEqual(ex.rho_direction(1, 2), "unknown")
        self.assertEqual(ex.rho_direction(1, 2, blood_more_conductive=True), "-")
        self.assertEqual(ex.rho_direction(-1, 1, blood_more_conductive=False), "both")
        self.assertEqual(ex.relative_limit(0.2, 0.2, more_conductive=True), 0)
        self.assertTrue(math.isinf(ex.relative_limit(0.3, 0, more_conductive=True)))
        for f0, f1 in [(0.2, 0.8), (0.8, 0.2)]:
            # Dimensionless test contrasts only. No tissue parameters.
            for c in (0.25, 0.5, 2, 4):
                limit = ex.relative_limit(f0, f1, more_conductive=c > 1)
                step = (1 - f0 + c * f0) / (1 - f1 + c * f1) - 1
                self.assertTrue(0 < step / limit < 1)

    def test_rejections(self):
        for f, args in [
            (ex.storage, (0, 3, 2, -1, 2)),
            (ex.relabel, (0, 1, -1)),
            (ex.circulation, ((1, -1, math.nan, 0),)),
            (ex.circulation, ((1, 0, 1, -1), -1)),
            (ex.allocation, (0, [0], [1, 2])),
            (ex.common_pulse, ([ex.circulation((0, -1, 1, -1))] * 2,)),
        ]:
            with self.assertRaises(ValueError):
                f(*args)


class SavedCT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ct.analyse()

    def test_phase_count_and_av(self):
        flows = self.data["flows"]
        self.assertEqual(len(flows), 20)
        self.assertEqual(sum(r["closed_possible"] for r in flows), 10)
        for r in flows:
            self.assertLess(r["df_free_low_pp"], 0)
            self.assertGreater(r["df_free_high_pp"], 0)
            if r["closed_possible"]:
                self.assertAlmostEqual(r["small"] + r["large_outside_N"], -r["dH"])
            else:
                self.assertEqual(r["small"], "")

    def test_fixed_start(self):
        for r in self.data["paths"]:
            self.assertGreater(r["X1_high"], r["X1_flat"])
            self.assertLess(r["X1_N"], r["X1_flat"])
            self.assertLess(r["df_N_pp"], 0)
            self.assertGreater(r["df_high_pp"], 0)
            self.assertAlmostEqual(r["threshold_ml"], r["X1_flat"] - r["X1_N"])

    def test_actual_lung(self):
        rows = self.data["lung"]
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(r["gap"] > 0 for r in rows), 16)
        (sample,) = [
            r for r in rows if r["start"] == 1 and r["version"] == "v2" and r["policy"] == "nearest"
        ]
        self.assertAlmostEqual(sample["small"], 22.648226777, places=6)
        self.assertAlmostEqual(sample["gap"], 18.475712586, places=6)

    def test_direct_real_endpoints(self):
        rows = self.data["direct"]
        self.assertEqual(sum(r["feasible"] for r in rows), 3)
        self.assertEqual(sum(r["N_allowed"] for r in rows), 2)
        for r in rows:
            if not r["feasible"]:
                self.assertEqual(r["df_high_pp"], "")
                self.assertAlmostEqual(r["gap_ml"], 1.6475, places=4)
                continue
            self.assertLess(r["df_high_pp"], 0)
            a, b = [
                v
                for v in self.data["flows"]
                if all(v[k] == r[k] for k in ("version", "rr"))
                and v["start"] in (r["start"], r["middle"])
            ]
            for x in (r["low"], r["high"]):
                for change, bound in [(x - r["X0"], a), (r["X2"] - x, b)]:
                    self.assertLessEqual(max(0.0, change), bound["A"] + 1e-8)
                    self.assertLessEqual(max(0.0, -change), bound["C"] + 1e-8)

    def test_common_endpoint_envelope_by_vertices(self):
        phases = inputs.table("phases")
        for r in self.data["direct"]:
            key = (r["version"], r["rr"])
            a, b, c = sorted(
                [ct.phase(v) for v in phases if (v["version"], v["rr"]) == key],
                key=lambda v: v["pct"],
            )[:3]
            v0, v2 = a["H"] - a["B"], c["H"] - c["B"]
            s, t = [v for v in self.data["flows"] if (v["version"], v["rr"]) == key][:2]
            (path,) = [v for v in self.data["paths"] if (v["version"], v["rr"]) == key]
            # Independently intersect all boundary pairs in the (N, X1) plane.
            m = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, 1], [-1, -1]])
            rhs = np.array(
                [
                    path["N_max"],
                    -path["N_min"],
                    b["U"],
                    0,
                    v0 + s["A"],
                    s["C"] - v0,
                    v2 + t["C"],
                    t["A"] - v2,
                ]
            )
            values = []
            for idx in combinations(range(len(m)), 2):
                sub = m[list(idx)]
                if abs(np.linalg.det(sub)) < 0.5:
                    continue
                point = np.linalg.solve(sub, rhs[list(idx)])
                if np.all(m @ point <= rhs + 1e-8):
                    n, x = point
                    values.append(100 * ((b["B"] + x) / b["H"] - (1 - n / a["H"])))
            if values:
                self.assertAlmostEqual(r["all_N_low_pp"], min(values))
                self.assertAlmostEqual(r["all_N_high_pp"], max(values))
                self.assertLess(max(values), 0)
            else:
                self.assertGreater(r["supply_gap_ml"], 0)
                self.assertEqual(r["all_N_high_pp"], "")

    def test_constructed_trajectories(self):
        for r in self.data["witnesses"]:
            h = r["h_ml"]
            a, b = [
                v
                for v in self.data["lung"]
                if all(v[k] == r[k] for k in ("version", "rr", "policy"))
                and v["start"] in (r["start"], r["middle"])
            ]
            for j in ct.REGIONS:
                # Any strictly positive slack. Verify endpoint capacity and opposite signs.
                w = r[j + "_W0_gt"] + 1
                w1 = w + a.get("dW_" + j, 0)
                w2 = w1 + b.get("dW_" + j, 0)
                self.assertGreaterEqual(w2, h)
                for s in (-1, 1):
                    _, delta = ex.storage(w, w1, h, s * h, s * h)
                    self.assertGreater(s * delta[0], 0)
                    ex.storage(w1, w2, h + s * h, -s * h, -s * h)

    def test_maximum_common_budget(self):
        for r in self.data["witnesses"]:
            a, b = [
                v
                for v in self.data["flows"]
                if all(v[k] == r[k] for k in ("version", "rr"))
                and v["start"] in (r["start"], r["middle"])
            ]
            bounds = [x for t in (a, b) for x in (t["A"] / 3, t["C"] / 3, t["P"], t["V"])]
            self.assertAlmostEqual(min(bounds), r["h_ml"])
            self.assertTrue(any(x < r["h_ml"] + 1e-6 for x in bounds))

    def test_outside_reservoirs(self):
        for r in self.data["witnesses"]:
            steps = [
                v
                for v in self.data["flows"]
                if all(v[k] == r[k] for k in ("version", "rr"))
                and v["start"] in (r["start"], r["middle"])
            ]
            for name, count, field in [
                ("other_large", 3, "large_outside_N"),
                ("other_small", 1, "small"),
            ]:
                b = r[name + "_b0_min"]
                w = r[name + "_W0_min"]
                extrema = [b, b + sum(step[field] for step in steps)]
                extrema += [b + steps[0][field] + s * count * r["h_ml"] for s in (-1, 1)]
                self.assertAlmostEqual(min(extrema), 0)
                self.assertAlmostEqual(max(extrema), w)

    def test_altered_archive_and_duplicate(self):
        with patch.dict(inputs.PINS, phases=(inputs.PINS["phases"][0], "0" * 64)):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ct.analyse()
        with self.assertRaises(ValueError):
            inputs.unique([{"key": 1}] * 2, "key")


class Pulses(unittest.TestCase):
    def test_common_source(self):
        x = np.arange(10.0)
        self.assertLess(curves.rank_floor(x, -x)["pair_mohm"], 1e-12)
        self.assertAlmostEqual(curves.rank_floor([1, 0], [0, 1])["pair_mohm"], 1 / math.sqrt(2))
        for y in (x * 0, x[:-1], np.full_like(x, np.nan)):
            with self.assertRaises(ValueError):
                curves.rank_floor(x, y)

    def test_foreign_frequency(self):
        original = inputs.meta

        def wrong(name):
            r = original(name)
            return dict(r, frequency_hz=1) if name == "provenance" else r

        with patch.object(curves, "meta", wrong), self.assertRaisesRegex(ValueError, "instrument"):
            curves.provenance()

    def test_svd_on_all_saved_curves(self):
        data = check.generate()
        self.assertTrue(all(abs(r["det_soft_fat_ohm2"]) > 1 for r in data["factors"]))
        self.assertEqual(sum(r["accepted"] for r in data["curves"] if r["band"] == "main"), 79)
        with (
            np.load(BytesIO(inputs.read("arms")), allow_pickle=False) as arms,
            np.load(BytesIO(inputs.read("chest")), allow_pickle=False) as chest,
        ):
            for r in data["curves"]:
                key = r["trial"] + "_" + r["band"]
                matrix = np.stack((arms[key][:, :, 0], chest[key]))
                for curveset, col in [
                    (matrix.reshape(2, -1), "pooled_mohm"),
                    (np.median(matrix, axis=1), "pair_mohm"),
                ]:
                    sv = np.linalg.svd(curveset, compute_uv=False)
                    self.assertAlmostEqual(sv[1] / math.sqrt(curveset.shape[1]), r[col], places=9)
                beat = np.linalg.svd(matrix.transpose(1, 0, 2), compute_uv=False)[:, 1]
                self.assertAlmostEqual(
                    np.linalg.norm(beat) / math.sqrt(matrix[0].size), r["separate_mohm"], places=9
                )

    def test_reproducibility(self):
        for filename, data in check.package(check.generate()).items():
            self.assertEqual((inputs.HERE / filename).read_bytes(), data, filename)


if __name__ == "__main__":
    unittest.main()
