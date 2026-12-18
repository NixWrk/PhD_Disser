"""Проверка различимости на восьми условных циклах. Запускать с ключом -B."""
import io
import os
import unittest

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

if __package__:
    from . import fit as f
else:
    import fit as f
import numpy as np


class TestFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = f.cycles()
        cls.keys, cls.x, cls.lung = f.dictionary(cls.data)
        cls.rows = list(f.evaluate(cls.data))

    def group(self, name):
        return [r for r in self.rows if r["trial"] == name]

    def test_inventory_and_table(self):
        self.assertEqual(len(set(self.keys)), 8*17*4)
        self.assertEqual(self.x.shape, (544, 2, 80))
        self.assertEqual(len(self.rows), 112)
        for t in f.TRIALS:
            self.assertCountEqual([r["case"] for r in self.group(t.label)], f.p.CASES)
        out = io.StringIO()
        f.write_csv(self.rows, out)
        self.assertEqual(out.getvalue(), (f.HERE/"trials.csv").read_text(encoding="utf-8"))

    def test_example(self):
        rows = list(f.example(self.data))
        self.assertEqual([r["time_ms"] for r in rows], list(range(0, 800, 10)))
        self.assertTrue(all(abs(r["main_140_70_15ms_fat_10ms"]-r["lung_target"]) < 1e-8
                            for r in rows))
        self.assertAlmostEqual(max(abs(r["main_140_70_5ms_soft_then_fat"]-r["lung_target"])
                                   for r in rows), 2527.1029, places=4)
        out = io.StringIO()
        f.write_csv(rows, out)
        self.assertEqual(out.getvalue(), (f.HERE/"example.csv").read_text(encoding="utf-8"))

    def test_shift_sign_and_lung_against_pulse8(self):
        for i, k in enumerate(self.keys):
            if k.shift in (-40, -15, 0, 15, 40):
                y, target = f.sample(self.data[k.case], k)
                np.testing.assert_allclose(self.x[i], y, rtol=0, atol=1e-8)
                np.testing.assert_allclose(f.predict([k], self.lung)[0], target,
                                           rtol=0, atol=1e-8)

    def test_identical_open_different_hidden(self):
        for case in self.data:
            truth = f.Model(case, 15, "fat_10ms")
            alias = f.Model(case, 5, "soft_then_fat")
            y, target = f.sample(self.data[case], truth)
            ix = f.fit(y, self.x, 1e-6)[0]
            found = [self.keys[i] for i in ix]
            self.assertCountEqual(found, [truth, alias])
            np.testing.assert_array_equal(self.x[ix[0]], self.x[ix[1]])
            pred = f.predict(found, self.lung)
            stats = f.check_hidden(pred, target)
            self.assertEqual(stats["hidden"], "some")
            self.assertLess(stats["best"], 1e-8)
            self.assertTrue(2031 < stats["worst"] < 2542)
            self.assertEqual(f.check_hidden(pred, -target)["hidden"], "none")
            # При замене скрытой истины состав и порядок прогнозов не меняются.
            np.testing.assert_array_equal(f.predict(found, self.lung), pred)

    def test_gain_intersection_and_zero_samples(self):
        x = np.zeros((3, 2, 80))
        x[:, :, :3] = [-10., 10., 0.]
        y = x[0]*np.array([[.4], [1.6]])
        x[1, 0, 1] = -10.
        x[2, 1, 0] = 0.
        ix, lo, hi = f.fit(y, x, 1., free=True)
        self.assertEqual(ix.tolist(), [0])
        for a in (lo, hi):
            np.testing.assert_allclose(a, [[.5, 1.5]], atol=2e-10, rtol=0)
        self.assertFalse(len(f.fit(y, x, .99, free=True)[0]))
        y[0, 2] = 2.
        self.assertFalse(len(f.fit(y, x, 1., free=True)[0]))
        # При двух нулевых формах усиление остаётся неопределённым.
        ix, lo, hi = f.fit(y*0, x*0, 1., free=True)
        self.assertEqual(len(ix), 3)
        self.assertTrue((lo == .5).all() and (hi == 1.5).all())

    def test_gain_against_observe8(self):
        for case in self.data:
            key = f.Model(case, 15, "fat_10ms")
            y, _ = f.sample(self.data[case], key, (1.2, .8), .5)
            ix, low, high = f.fit(y, self.x, 1., free=True)
            unbounded = np.flatnonzero(f.o.compatible(y, self.x, 1., True))
            np.testing.assert_array_equal(ix, unbounded)
            self.assertIn(self.keys.index(key), ix)
            for gain in (low, high):
                error = np.abs(gain[:, :, None]*self.x[ix]-y)
                self.assertLessEqual(error.max(), 1.+2e-10)

    def test_scale_shape_and_time(self):
        for t, sv, shape, shift in (("clock", 8, 8, 8), ("clock_gain", 4, 8, 8),
                                    ("shift", 8, 8, 0), ("shift_gain", 2, 8, 0),
                                    ("soft_only", 0, 5, 0), ("wide", 0, 1, 0)):
            rows = self.group(t)
            self.assertTrue(all(r["covered"] for r in rows))
            self.assertEqual([sum(r[k] for r in rows) for k in ("sv", "profile", "shift")],
                             [sv, shape, shift])
            self.assertEqual(sum(r["scale_min"] == r["scale_max"] for r in rows), sv)
        self.assertTrue(all(r["count"] == 1 and r["hidden"] == "all"
                            for r in self.group("exact_clock")))
        self.assertTrue(all(r["covered"] for r in self.group("perturbed")))

    def test_refusals(self):
        for name, n in (("wrong_order", 8), ("main_only", 4), ("uncalibrated", 8)):
            refused = [r for r in self.group(name) if not r["count"]]
            self.assertEqual(len(refused), n)
            for r in refused:
                self.assertEqual(r["hidden"], "no_fit")
                self.assertTrue(all(r[k] is None for k in ("width", "best", "worst", "span_ms")))
        for r in self.group("wrong_delay"):
            self.assertEqual((r["count"], r["covered"], r["hidden"]), (1, 0, "none"))
        key = f.Model("main_140_70", -15, "common")
        y, _ = f.sample(self.data[key.case], key)
        self.assertFalse(len(f.fit(y, self.x, 1e-6, free=True)[0]))

    def test_bad_inputs(self):
        y = self.x[0].copy()
        for bad in (y[:, :-1], np.vstack([y, y[0]]), y*np.nan):
            with self.assertRaises(ValueError):
                f.fit(bad, self.x, 1.)
        for eps in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                f.fit(y, self.x, eps)
        with self.assertRaises(ValueError):
            f.check_hidden(y, y[0, :-1])


if __name__ == "__main__":
    unittest.main()
