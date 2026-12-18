"""Математические проверки IX и повторное чтение результатов без вызова решателя."""
import csv
import gzip
import json
import random
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path

if __package__:
    from . import evaluate as ev, intervals as iv, source as src
else:
    import evaluate as ev
    import intervals as iv
    import source as src


def field(f, mode="free"):
    return iv.Field.build({p: f(*p) for c in iv.DOMAINS[mode] for p in c}, mode)


def oracle(tables, observed, tolerance):
    """Независимый перебор пересечений прямых в барицентрических координатах."""
    solution = []
    for vertices in iv.DOMAINS["free"]:
        constraints = [(-1., 0., 0.), (0., -1., 0.), (1., 1., 1.)]
        for name, table in tables.items():
            a, b, c = (table[p] for p in vertices)
            for s in (-1, 1):
                constraints.append((s*(b-a), s*(c-a), s*(observed[name]-a)+tolerance))
        hits = []
        for (a, b, c), (d, e, f) in combinations(constraints, 2):
            determinant = a*e-b*d
            if abs(determinant) < 1.e-13:
                continue
            u, v = (c*e-b*f)/determinant, (a*f-c*d)/determinant
            if all(x*u+y*v <= t+1.e-9 for x, y, t in constraints):
                hits.append(sum(p[0]*w for p, w in zip(vertices, (1-u-v, u, v))))
        if hits:
            solution.append((min(hits), max(hits)))
    return iv.merge(solution)


class Inversion(unittest.TestCase):
    def test_exact_oracle(self):
        rng = random.Random(217)
        for i in range(90):
            t = {k: {p: rng.uniform(-5., 5.) for p in iv.NODES} for k in range(i%3+1)}
            y = {k: rng.uniform(-3., 3.) for k in t}
            tau = (0., .2, 1.)[i//3%3]
            expected = oracle(t, y, tau)
            actual = iv.invert({k: iv.Field.build(a) for k, a in t.items()}, y, tau).project()
            self.assertEqual(len(expected), len(actual))
            for (p, q), (x, z) in zip(expected, actual):
                self.assertAlmostEqual(p, x, places=8)
                self.assertAlmostEqual(q, z, places=8)

    def test_gaps_and_point(self):
        table = {"A": field(lambda h, z: abs(h))}
        pieces = iv.invert(table, {"A": 5}).project()
        self.assertEqual(pieces, ((-6., -4.), (4., 6.)))
        self.assertEqual(iv.distance(pieces, 0), 4.)
        self.assertEqual(iv.length(pieces), 4.)
        self.assertEqual(iv.center(pieces), -4.)
        self.assertFalse(iv.contains(pieces, 0.))
        self.assertEqual(iv.invert(table, {"A": 7.}).project(), ((-6., -6.), (6., 6.)))
        self.assertFalse(iv.invert(table, {"A": 7.001}).project())

    def test_shared_motion(self):
        # Оба наблюдения по отдельности совместимы с любым ΔH, но требуют разного z.
        a = field(lambda h, z: 8*z)
        self.assertEqual(iv.invert({"A": a}, {"A": 3.}).project(), ((-6., 6.),))
        self.assertEqual(iv.invert({"A": a}, {"A": -3.}).project(), ((-6., 6.),))
        self.assertFalse(iv.invert({"A": a, "B": a}, {"A": 3., "B": -3.}).project())
        b = field(lambda h, z: h+2*z)
        c = field(lambda h, z: h-2*z)
        fit = iv.invert({"B": b, "C": c}, {"B": 2., "C": 1.}, 0.)
        self.assertEqual(fit.project(), ((1.5, 1.5),))
        self.assertEqual(fit.project(a), ((2., 2.),))

    def test_hidden_does_not_change_fit_or_forecast(self):
        h = field(lambda x, z: x)
        a = field(lambda x, z: abs(x))
        model = {"A": a, "B": h, "C": h}
        for target in (-5., 100.):
            y = {"C": 4., "B": target, "A": 5.}
            preds = ev.forecast(model, h, y)
            self.assertEqual(preds["A",], ev.predict(model, {"A": 5.}, h))
            projected = dict(preds["A",].held)["B"]
            self.assertEqual(projected, ((-6., -4.), (4., 6.)))
            self.assertFalse(ev.hidden_score(projected, 0.)["compatible"])
            scores = list(ev.compare(preds, y, 0.))
            self.assertEqual(len(scores), 7)
            self.assertEqual(sum(len(s[2]) for s in scores), 9)
            self.assertFalse(scores[0][1]["covered"])
            self.assertEqual(scores[0][2][0]["compatible"], target == -5.)
            self.assertFalse(preds["A","B","C"].intervals)
        with self.assertRaises(ValueError):
            iv.invert(model, {"A": 1.})

    def test_empty_is_not_zero(self):
        f = field(lambda x, z: 0.)
        for y in (1., -1.):
            self.assertEqual(iv.invert({"A": f}, {"A": y}).project(), ((-6., 6.),))
        p = ev.predict({"A": f, "B": f}, {"A": 2.}, f)
        s = ev.score(p, 0.)
        self.assertEqual(s["status"], "empty")
        self.assertIsNone(s["width_ml"])
        self.assertIsNone(s["absolute_error_ml"])
        self.assertIsNone(ev.hidden_score((), 0.)["compatible"])

    def test_bad_inputs(self):
        t = {p: 0. for p in iv.NODES}
        zero = iv.Field.build(t)
        for tau in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                iv.invert({"A": zero}, {"A": 0.}, tau)
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                iv.invert({"A": zero}, {"A": bad})
            with self.assertRaises(ValueError):
                iv.Field.build({**t, (0, 0): bad})
        with self.assertRaises(ValueError):
            iv.Field.build(t, "omit")
        with self.assertRaises(ValueError):
            iv.Field.build({})
        with self.assertRaises(ValueError):
            iv.invert({}, {})
        rows = [dict(lead="A", dh_ml=h, z_mm=z, direct_mohm=0, actual_ml=h) for h,z in t]
        for bad in (rows[:-1], rows+[rows[0]], [*rows, dict(rows[0], lead="X")]):
            with self.assertRaises(ValueError):
                src.grid(bad, ("A",))

    def test_omitted_rows_are_invisible(self):
        table = {p: p[0]+p[1] for p in iv.NODES}
        packet = src.Packet({}, ("A",), {"A": table}, table, {})
        before = ev.fields(packet, "omit")
        for p in table:
            if abs(p[1]) == .25:
                table[p] = float("nan")
        self.assertEqual(before, ev.fields(packet, "omit"))


def audit(path):
    """Независимый прямой перебор дискретных узлов и повторный подсчёт исходов."""
    packets, _ = src.accepted()
    totals = Counter()
    hidden = 0
    with gzip.open(path/"cases.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = packets[r["batch_id"]]
            parts = json.loads(r["intervals_ml"])
            truth = float(r["truth_ml"])
            covered = any(lo-1.e-10 <= truth <= hi+1.e-10 for lo, hi in parts)
            iv.require(covered == (r["covered"] == "True"), "coverage")
            if r["test"] == "self":
                leads = r["opened"].split("+")
                h0 = (truth, float(r["step"]))
                valid = {h for h,z in iv.NODES if all(
                    abs(p.values[k][h,z] - p.values[k][h0]) <= 1+1.e-10 for k in leads)}
                iv.require(parts == [[h,h] for h in sorted(valid)], "nodes")
            group = r["test"]+"/"+p.meta["role"]+"/all"
            for k, n in (("total", 1), ("covered", covered), ("empty", not parts),
                         ("disconnected", len(parts) > 1)):
                totals[group, k] += n
    summary = json.loads((path/"summary.json").read_bytes())
    for (group, k), n in totals.items():
        iv.require(n == summary[group][k], "summary")
    with gzip.open(path/"hidden.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            parts = json.loads(r["predicted_mohm"])
            y = float(r["measured_mohm"])
            ok = any(a-1.-1.e-10 <= y <= b+1.+1.e-10 for a,b in parts)
            iv.require(r["compatible"] == (str(ok) if parts else ""), "hidden")
            hidden += 1
    print("Сверены исходы", sum(n for (_, key), n in totals.items() if key == "total"),
          "и прогнозы", hidden)


if __name__ == "__main__":
    unittest.main()
