"""Воспроизведение КР5.1 без исходных КТ и без решения поля."""
import math
import unittest
import numpy as np
from resolution import DMM, EPS, examples, first_shift, gap, table


class Control(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tab = table()

    def test_examples(self):
        base, shifted, scaled = examples().to_dict("records")
        self.assertEqual(base["SV_ml"], shifted["SV_ml"])
        self.assertNotEqual(base["EF_percent"], shifted["EF_percent"])
        self.assertEqual(shifted["max_diff_vs_base_ml"], 0.)
        self.assertAlmostEqual(base["EF_percent"], scaled["EF_percent"])
        self.assertAlmostEqual(scaled["SV_ml"]/base["SV_ml"], .512)

    def test_prior_only(self):
        # При фиксированном коэффициенте отклика и вычитании базы разность не зависит от КДО.
        q = np.array([0., .3, 1., .6, .1])
        a = np.array([2., .1])[:, None]
        def y(edv):
            raw = a*(edv-70*q)
            return raw-raw[:, :1]
        loss = np.array([np.sum((y(v)-y(140))**2) for v in range(90, 211)])
        self.assertLess(max(loss), 1.e-20)
        for centre in (120, 180):
            self.assertEqual(np.argmin(loss+(np.arange(90,211)-centre)**2)+90, centre)

    def test_two_and_three_sources(self):
        a = np.array([[1., 0.], [0., 1.]])
        self.assertEqual(np.linalg.cond(a), 1.)
        self.assertEqual(gap(a[:, 0], a[:, 1:])[0], 1.)
        self.assertEqual(gap(a[:, 0], np.array([[0., 1.], [1., 1.]]))[0], 0.)
        # Матрица одинаково обусловлена, но чувствительность уменьшилась в 100 раз.
        self.assertEqual(np.linalg.cond(.01*a), 1.)
        self.assertAlmostEqual(gap(.01*a[:, 0], .01*a[:, 1:])[0], .01)

    def test_bounds_and_conflict(self):
        self.assertEqual(gap([4.], [[1.]])[0], 3.)
        self.assertEqual(gap([4., 4.], [[2.], [-2.]])[0], 4.)
        self.assertEqual(gap([1., 2., 3.], np.eye(3))[0], 2.)
        for s, b in (([], [[]]), ([np.nan], [[1.]]), ([1., 0.], [[1.]])):
            with self.assertRaises(ValueError):
                gap(s, b)

    def test_threshold(self):
        for s, z, want in (([3.], [2.], .5), ([2.], [0.], 0.), ([2.5, 1.], [-2., 1.], .25)):
            self.assertAlmostEqual(first_shift(np.array(s), np.array(z), EPS), want)
        for s, z in (([2.1], [0.]), ([3., 3.], [2., -2.])):
            self.assertTrue(math.isnan(first_shift(np.array(s), np.array(z), EPS)))

    def test_archive(self):
        for step in (1, 2):
            data = self.tab.query("derivative_step==@step and channels==2")
            x = data.query("axes=='z'")
            self.assertEqual(len(x), 40)
            self.assertTrue((x["rank"] == 2).all())
            self.assertEqual(data.query("axes=='fixed'").separated.sum(), 12)
            self.assertTrue((x.min_gap_mohm <= EPS).all())
            self.assertTrue(x.first_overlap_mm.between(0, DMM).all())
            self.assertEqual((x.first_overlap_mm > 0).sum(), 12)
            self.assertEqual(data.query("axes=='xyz'").separated.sum(), 0)
        example = self.tab.query("setup=='U1_T4_R100' and rr==1 and grid==2 and "
                                 "policy=='nearest' and derivative_step==1 and axes=='z'").iloc[0]
        self.assertAlmostEqual(example.first_overlap_mm, .258916, places=5)
        self.assertAlmostEqual(example.min_gap_mohm, .368144, places=5)

    def test_configurations(self):
        self.assertEqual([3*math.comb(k, 4) for k in (8,12,16,24,32,48,64)],
                         [210,1485,5460,31878,107880,583740,1906128])


if __name__ == "__main__":
    unittest.main()
