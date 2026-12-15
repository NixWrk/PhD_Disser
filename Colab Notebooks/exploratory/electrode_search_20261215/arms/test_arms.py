"""Small synthetic tests independent of archived data."""
import unittest
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull

from sections import ray_lengths
from sources import Record
from scenarios import (MATERIALS, cdf, face_pairs, variant, volumes, check_volume,
                       patch, fractions, deform)


class TestArms(unittest.TestCase):
    def setUp(self):
        self.x = np.vstack([np.zeros((1, 3)), np.eye(3)])
        self.e = np.arange(4)[None]

    def test_signed_volume(self):
        v = volumes(self.x, self.e)
        self.assertAlmostEqual(v.item(), 1/6000)
        self.assertLess(check_volume(self.x, self.e, v), 1e-14)
        with self.assertRaises(ValueError):
            volumes(self.x, self.e[:, [0, 1, 3, 2]])
        with self.assertRaises(ValueError):
            volumes(self.x, self.e[:, [0, 1, 3, 3]])

    def test_plane_clipping_vs_convex_hull(self):
        rng = np.random.default_rng(42)
        s = np.sort(rng.normal(size=(500, 4)), axis=1)
        for z, predicted in zip(s, cdf(s, 0)):
            pts = list(self.x[z < 0])
            for i, j in combinations(range(4), 2):
                if z[i]*z[j] < 0:
                    t = z[i]/(z[i]-z[j])
                    pts.append(self.x[i]*(1-t)+self.x[j]*t)
            exact = ConvexHull(pts).volume*6 if len(pts) else 0
            self.assertAlmostEqual(predicted, exact, places=11)

    def test_tied_values(self):
        s = np.array([[0, 0, 1, 1], [0, 0, 0, 1], [0, 1, 1, 1], [.5]*4])
        np.testing.assert_allclose(cdf(s, .5), [.5, .875, .125, 0])
        with self.assertRaises(ValueError):
            cdf(np.array([[0., 1, 2, np.nan]]), .7)

    def test_shared_faces(self):
        e = np.array([[0,1,2,3], [0,1,2,4], [3,0,1,5], [0,7,8,9]])
        pairs = face_pairs(e, np.arange(2), np.arange(2, 4))
        self.assertEqual(set(zip(pairs.i, pairs.j)), {(0, 1), (0, 2)})
        e[3] = [0, 1, 2, 7]
        with self.assertRaises(ValueError):
            face_pairs(e, np.arange(2), np.arange(2, 4))

    def test_layer_vs_mixture(self):
        e = np.arange(12).reshape(3, 4)
        w = np.array([3., 20., 4.])
        r = np.array([4., 7., 13., 15., 22., 31., 29., 39., 53., 57., 59., 58.])
        b, f, level = fractions(r, e, w)
        self.assertTrue(53 < level < 59)
        vals = {k: variant(k, b, f) for k in MATERIALS}
        np.testing.assert_allclose(w @ vals["mixed10"], w @ vals["layer10"])
        self.assertFalse(np.array_equal(vals["mixed10"], vals["layer10"]))
        self.assertAlmostEqual(w @ vals["both"][:, 2], 2.7)
        with self.assertRaises(ValueError):
            variant("both", b+2, f)

    def test_contact_shift_and_rejection(self):
        p = Record(faces=np.array([[0, 1, 2]]), p=np.array([.3, .4, 0]),
                   qc={"actual_area_mm2": .5, "centroid_lps_mm": [1/3, 1/3, 0]})
        dx = np.array([0., 0., -.25])
        patch(self.x+dx, p, dx)
        p.p[2] = .2
        with self.assertRaises(ValueError):
            patch(self.x+dx, p, dx)

    def test_unprotected_ct(self):
        d = Record(xyz=self.x, elements=self.e)
        a = Record(yz=np.zeros(2), sign=1)
        part = Record(u=np.full(4, 160), guard=np.array([False]))
        with self.assertRaisesRegex(ValueError, "CT domain"):
            deform(d, a, part, "longer")

    def test_missing_rays_are_not_zero(self):
        x = np.arange(-18., 19.)
        dist = np.hypot(x[:, None], x)
        body, fat = dist < 14, dist >= 10
        measured, cropped, missing = ray_lengths(body, fat, (x[:, None] > -12)
                              & np.ones_like(body), [x, x], count=4)
        self.assertEqual((len(measured), cropped, missing), (3, 1, 0))
        np.testing.assert_allclose(measured, 4., atol=.25)
        measured, cropped, missing = ray_lengths(body, ~body, np.ones_like(body), [x, x], count=4)
        self.assertEqual((len(measured), cropped, missing), (0, 0, 4))


if __name__ == "__main__":
    unittest.main()
