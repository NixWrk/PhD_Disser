"""Independent exact arithmetic controls and adversarial input checks."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations
import unittest

import numpy as np

from projection import NumericalError, Polytope, interval, solve
from protocol import SETS, select, trajectory
from replay import example, guarded, holdout, old_inputs, replay, scenario, summary


def intersection(rows):
    a = [list(row) for row in rows]
    n = len(a)
    for i in range(n):
        pivot = next((j for j in range(i, n) if a[j][i]), None)
        if pivot is None:
            return None
        a[i], a[pivot] = a[pivot], a[i]
        a[i] = [v / a[i][i] for v in a[i]]
        for j in range(n):
            if j != i:
                a[j] = [b - a[j][i] * v for b, v in zip(a[j], a[i])]
    return tuple(r[-1] for r in a)


def vertices(A, box, y, tau):
    """Small test cases only. Exact rational elimination, independent of HiGHS."""
    n = len(box)
    constraints = set()
    for i, (low, high) in enumerate(box):
        axis = tuple(F(j == i) for j in range(n))
        constraints.add((*axis, F(high)))
        constraints.add((*(-x for x in axis), -F(low)))
    for row, target, tolerance in zip(A, y, tau, strict=True):
        norm = max(map(abs, row)) or 1
        for sign in (-1, 1):
            values = tuple(sign * F(v) / F(norm) for v in row)
            constraints.add((*values, (sign*F(target) + F(tolerance)) / F(norm)))
    points = set()
    for rows in combinations(sorted(constraints), n):
        p = intersection(rows)
        if p is not None and all(sum(v*x for v, x in zip(row, p)) <= row[-1]
                                 for row in constraints):
            points.add(p)
    return points


class ProjectionTests(unittest.TestCase):
    def test_exact_oracle_3_to_6_rows(self):
        rng = np.random.default_rng(20261215)
        for i in range(24):
            m = i % 4 + 3
            a = rng.integers(-3, 4, (m, 3))
            if i % 3 == 0:
                a[:, 0] = a[:, 1]
            if i % 3 == 1:
                a[-1] = a[0]
            y = a @ np.array([1, 0, -1])
            tau = rng.integers(0, 3, m)
            if i % 4 == 2:
                y[0] += 50
            q = dict(A=a.tolist(), box=[[-2, 2], [-1, 1], [-1, 2]],
                     y=y.tolist(), tau=tau.tolist())
            p = vertices(**q)
            with self.subTest(case=i):
                self.assertEqual(bool(p), i % 4 != 2)
                if p:
                    np.testing.assert_allclose(interval(**q), [float(min(p)[0]), float(max(p)[0])],
                                               rtol=0., atol=1e-8)
                else:
                    self.assertIsNone(interval(**q))

    def test_frozen_1_2_rows(self):
        old, _, _ = old_inputs()
        rng = np.random.default_rng(2415)
        for i in range(40):
            m = i % 2 + 1
            a = rng.normal(size=(m, 5))
            box = np.array([[-60., 60.], [-1., 1.], [0., 0.], [0., 3.], [-1., 1.]])
            y = rng.normal(size=m)
            tau = rng.random(m) if i % 3 else np.zeros(m)
            expected = old.interval(a, box, y, tau)
            if expected is None:
                self.assertIsNone(interval(a, box, y, tau))
            else:
                np.testing.assert_allclose(interval(a, box, y, tau), expected, atol=1e-8, rtol=0.)

    def test_rank_and_repeated_rows(self):
        p = Polytope([[0, 1], [0, 1], [0, 0]], [[-8, 8], [-1, 1]], [1, 1, 0], 0)
        self.assertEqual(p.rank, 1)
        self.assertEqual(p.first().bounds, [-8., 8.])
        self.assertEqual(p.first().low.active_box, ("0-", "1+"))
        self.assertIsNone(interval([[1], [1], [0]], [[0, 2]], [1, 1, 1], 0))
        self.assertIsNone(interval([[1], [1], [1]], [[0, 2]], [1, 2, 1], .1))
        self.assertEqual(interval([[1], [1], [1]], [[0, 2]], [1, 2, 1], .5), [1.5, 1.5])
        self.assertEqual(interval([[1]], [[3, 3]], [3], 0), [3., 3.])
        self.assertIsNone(interval([[1]], [[3, 3]], [4], .5))

    def test_near_parallel_cannot_report_spurious_full_box(self):
        # The exact constraints determine x=y=0. Explicit numerical refusal is valid.
        q = dict(A=[[1, 1], [1, 1+1e-10], [2, 2]], box=[[-1, 1], [-1, 1]],
                 y=[0, 0, 0], tau=[0, 0, 0])
        self.assertEqual(vertices(**q), {(0, 0)})
        try:
            result = interval(**q)
        except NumericalError:
            return
        np.testing.assert_allclose(result, [0., 0.], rtol=0., atol=1e-8)

    def test_search_boundary_and_scaling(self):
        a = [[1], [2], [-3]]
        y = [10, 20, -30]
        tight = Polytope(a, [[-10, 10]], y, [1, 2, 3]).first()
        self.assertEqual(tight.high.active_box, ("0+",))
        np.testing.assert_allclose(tight.bounds, [9., 10.], atol=1e-10)
        expanded = interval(a, [[-20, 20]], y, [1, 2, 3])
        np.testing.assert_allclose(expanded, [9., 11.], atol=1e-10)
        np.testing.assert_allclose(interval([[1e-12], [2e9], [-3]], [[-20, 20]],
                                            [1e-11, 2e10, -30], [1e-12, 2e9, 3]), expanded)

    def test_invalid_is_not_empty(self):
        q = dict(A=[[1]], box=[[-1, 1]], y=[1], tau=0.)
        for changes in (dict(tau=-1), dict(y=[float("nan")]), dict(A=[[float("inf")]]),
                        dict(box=[[1, 0]]), dict(A=[[]]), dict(y=[]), dict(box=[]),
                        dict(tau=[0, 1]), dict(y=["1"]), dict(y=[[1]]), dict(A=[1]),
                        dict(truth=1), dict(phase=2), dict(ecg=[]), dict(gain=1)):
            with self.subTest(case=changes), self.assertRaises(ValueError):
                solve([{**q, **changes}])


class ProtocolTests(unittest.TestCase):
    def test_trajectory_vertices_and_witnesses(self):
        for bad in (False, True):
            prior, channels, family = example(bad)
            for keep in SETS:
                q = select(prior, channels, keep)
                pts = vertices(**q)
                result = trajectory(prior, channels, keep, family)
                # Independent closed expressions for the assumed toy trajectories.
                values = {"delta_ml": [-5-b for v, a, b in pts],
                          "stroke_ml": [50+v for v, a, b in pts],
                          "fraction_pct": [100*(50+v)/(145+a) for v, a, b in pts]}
                for metric, sample in values.items():
                    span = result[metric]
                    np.testing.assert_allclose(span.bounds, [float(min(sample)), float(max(sample))],
                                               atol=1e-8, rtol=0.)
                    for point in (span.low, span.high):
                        v, a, b = point.x
                        self.assertTrue(all(lo-1e-9 <= x <= hi+1e-9 for x, (lo, hi)
                                            in zip(point.x, q["box"])))
                        for row, target, tau in zip(q["A"], q["y"], q["tau"]):
                            self.assertLessEqual(abs(np.dot(row, point.x)-target), tau+1e-9)
                        actual = dict(delta_ml=-5-b, stroke_ml=50+v, fraction_pct=100*(50+v)/(145+a))
                        self.assertAlmostEqual(point.value, actual[metric], places=8)

    def test_joint_trajectory_vs_margins(self):
        p, ch, family = example()
        out = trajectory(p, ch, (), family)
        # Separate marginal boxes would permit [141-109,149-81] = [32,68].
        self.assertEqual(out["stroke_ml"].bounds, [40., 60.])
        self.assertEqual(set(trajectory(p, ch, (), replace(family, es=None))), {"delta_ml"})
        self.assertEqual(set(trajectory(p, ch, (), replace(family, ed=None))), {"delta_ml"})
        self.assertEqual(set(trajectory(p, ch, (), replace(family, absolute=False))),
                         {"delta_ml", "stroke_ml"})
        for invalid in (replace(family, ed=2), replace(family, es=5),
                        replace(family, rows=family.rows[:3]),
                        replace(family, rows=((0, 0, 0, 0), *family.rows[1:]))):
            with self.assertRaises(ValueError):
                trajectory(p, ch, (), invalid)
        impossible = {**ch, "G": replace(ch["G"], y=(2, -9, 4))}
        self.assertIsNone(trajectory(p, impossible, ("G",), family))

    def test_all_hidden_blocks(self):
        p, ch, f = example()
        requests = []
        for keep in SETS:
            poisoned = {k: block if k in keep else replace(block, y=(float("nan"),), A=(), tau=())
                        for k, block in ch.items()}
            self.assertEqual(select(p, ch, keep), select(p, poisoned, keep))
            self.assertEqual(trajectory(p, ch, keep, f), trajectory(p, poisoned, keep, f))
            requests.append(select(p, poisoned, keep))
        self.assertEqual(guarded(requests), solve(requests))

    def test_fourth_block(self):
        p, ch, family = example()
        r = ch["R"]
        added = replace(r, origins=replace(r.origins, channels=frozenset("D")))
        out = trajectory(p, {**ch, "D": added}, "RGCD", family)
        self.assertEqual(out["stroke_ml"].bounds, [51.5, 52.5])
        failed = replace(added, y=(8, -8, 16))
        self.assertIsNone(trajectory(p, {**ch, "D": failed}, "RGCD", family))

    def test_reject_cross_record_and_leaks(self):
        p, ch, f = example()
        r = ch["R"]
        for change in (dict(session="other"), dict(cycle="other"), dict(setup="other"),
                       dict(record="other"), dict(time=(0, 1, 2, 4))):
            scope = replace(p.scope, **change)
            with self.assertRaises(ValueError):
                select(p, {**ch, "R": replace(r, scope=scope)}, ("R", "G"))
            with self.assertRaises(ValueError):
                trajectory(p, ch, (), replace(f, scope=scope))
        for deps in (replace(r.origins, channels=frozenset("RG")),
                     replace(r.origins, fitted_records=frozenset({p.scope.record})),
                     replace(r.origins, other_ct_phases=True)):
            with self.assertRaises(ValueError):
                select(p, {**ch, "R": replace(r, origins=deps)}, ("R",))
            with self.assertRaises(ValueError):
                select(replace(p, origins=deps), ch, ("R",))
            with self.assertRaises(ValueError):
                trajectory(p, ch, ("R",), replace(f, origins=deps))
        for keep in (("R", "R"), ("missing",)):
            with self.assertRaises(ValueError):
                select(p, ch, keep)
        with self.assertRaises(ValueError):
            select(p, {**ch, "R": replace(r, y=(1,))}, ("R",))
        with self.assertRaises(ValueError):
            replace(p.scope, source="unverified")

    def test_coverage_loss_and_nesting(self):
        cases, count = scenario()
        self.assertEqual(count, 72)
        selected = [r for r in cases if r["metric"] == "stroke_ml" and r["keep"] == "RGC"]
        self.assertEqual([r["inside"] for r in selected], [1, 0])
        np.testing.assert_allclose([r["width"] for r in selected], [1., 1.], atol=1e-8)

    def test_archive(self):
        data, audit = replay()
        self.assertEqual((audit["intervals"], audit["pair_checks"], audit["nesting"]), (120, 40, 80))
        self.assertEqual((audit["refused"], audit["pair_refused"]), (9, 9))
        self.assertEqual(len(list(summary(data))), 24)
        omitted = list(holdout(data))
        self.assertEqual(len(omitted), 80)
        self.assertEqual(sum(r["compatible"] for r in omitted), 62)
        self.assertTrue(all(r["width"] == "" for r in data if r["refused"]))
        clipped, = [r for r in data if r["rr"] == "2" and r["start"] == "11" and
                    r["motion"] == "known" and r["law"] == "tied" and r["keep"] == "TB"]
        self.assertEqual((clipped["inside"], clipped["low_box"]), (0, "0-"))
        self.assertAlmostEqual(clipped["width"], .790603774, places=7)


if __name__ == "__main__":
    unittest.main()
