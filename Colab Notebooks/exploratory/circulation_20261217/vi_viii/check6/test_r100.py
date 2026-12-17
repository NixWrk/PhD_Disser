"""Геометрические контроли R100. Не нужны снимки или электрический расчёт."""
import unittest
from r100_levels import interpolation, lift, split_limits
from r100 import (canonical_order, compare_columns, contact_mass, key_rows,
                  nesting, np, resample, volume)


class Geometry(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[[0., 0, 0], [1., 0, 0], [0., 2, 0], [0., 0, 3]]])
        self.y = self.x[:, [2, 0, 1, 3]]

    def test_nonuniform_positive_contact(self):
        a = np.diag([1e-18, .01, .003])
        self.assertLess(contact_mass(a, a*(1+1e-13)), 1e-10)
        self.assertRaises(ValueError, contact_mass, a, a*1.001)
        self.assertRaises(ValueError, contact_mass, a, a[::-1, ::-1])

    def test_sign_and_volume(self):
        self.assertAlmostEqual(volume(self.x)[0], .001)
        self.assertAlmostEqual(volume(self.y)[0], .001)
        self.assertRaises(ValueError, volume, self.x[:, [0, 1, 3, 2]])

    def test_local_order(self):
        np.testing.assert_array_equal(canonical_order(self.x), canonical_order(self.y))
        np.testing.assert_array_equal(key_rows(np.array([[0, 1, 2, 3]])),
                                      key_rows(np.array([[2, 0, 1, 3]])))

    def test_replay_boundary(self):
        from types import SimpleNamespace
        def image():
            return SimpleNamespace(affine=np.diag([-1., -1., 1., 1.]), shape=(3, 4, 5),
                                   dataobj=np.zeros((3, 4, 5), np.uint8))
        masks = {k: image() for k in ("lung", "bone", "heart", "fat")}
        masks["fat"].dataobj[:, 1:, 1:] = 1
        a, b = resample(self.x, self.y, masks)
        self.assertAlmostEqual(a.sum(), 1)
        self.assertTrue(0 < a[-1] < 1 and not np.array_equal(a, b))
        a, b = resample(canonical_order(self.x), canonical_order(self.y), masks)
        np.testing.assert_array_equal(a, b)

    def test_missing_vertex(self):
        u, v = self.x[0], self.y[0]
        self.assertEqual(nesting(u, v, u)["missing"], 0)
        self.assertEqual(nesting(u, v[:-1], u)["missing"], 1)

    def test_strip_midpoint(self):
        x = self.x[0, :3]
        y = np.vstack([x, [.5, 0, 0]])
        args = np.arange(3), np.arange(4), np.array([3]), np.array([0]), np.array([[0, 1, 2]])
        p = lift(x, y, *args)
        np.testing.assert_array_equal(p[3], [.5, .5, 0])
        y[3, 0] += 1e-4
        self.assertRaises(ValueError, lift, x, y, *args)

    def test_components(self):
        bounds = split_limits(44.2779924, 44.7733919)
        b1, b2 = bounds["max_b_mesh_ohm"], bounds["min_b_remap_ohm"]
        self.assertAlmostEqual(b1 - 44.2779924, .02 + .005*b1)
        self.assertAlmostEqual(44.7733919 - b2, .02 + .005*44.7733919)
        self.assertGreater(bounds["separation_ohm"], .0089)
        self.assertLess(split_limits(44., 44.3)["separation_ohm"], 0)
        self.assertRaises(ValueError, split_limits, 44., -44.)

    def test_restrict_block(self):
        x = self.x[0]
        y = np.vstack([x, [.5, 0, 0], [.5, 1, 0]])
        owners = np.tile(np.arange(4), (6, 1))
        p = interpolation(x, y, np.arange(2), np.arange(6), owners)
        np.testing.assert_array_equal(p.toarray(), [[1, 0], [0, 1], [0, 0], [0, 0], [.5, .5], [0, .5]])
        y[4, 1] = .1
        self.assertRaises(ValueError, interpolation, x, y, np.arange(2), np.arange(6), owners)

    def test_support_columns(self):
        a = self.x[0], np.arange(4), np.ones(4)
        self.assertEqual(compare_columns([a], [a])[0]["entries"], 4)
        self.assertRaises(ValueError, compare_columns, [a], [(self.y[0], *a[1:])])


if __name__ == "__main__":
    unittest.main()
