"""Synthetic tests plus consistency of the anonymized output CSVs."""
from itertools import product
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from agreement import metrics, surface, surface_distances
from exact import fraction
import intervals
from motion import center_shift, frame_rotation
import occupancy as occ
from phases import HERE, STATUS, balance, read
from timing import one_frame


class Segmentation(unittest.TestCase):
    def test_overlap_is_not_counted_twice(self):
        # Triple chamber overlap at 0, blood/myocardium overlap at 2.
        masks = {k: np.isin(np.arange(7), v) for k,v in
                 dict(H=range(5), LV=[0, 1], RV=[0,2], LA=[0], RA=[5], M=[2,3,6]).items()}
        x = balance(masks, 1.)
        self.assertEqual((x["B_ml"], x["B_in_ml"], x["B_out_ml"]), (4,3,1))
        self.assertEqual((x["chambers_excess_ml"], x["chambers_overlap_ml"]), (2,1))
        self.assertEqual((x["BM_overlap_in_ml"], x["M_out_ml"], x["residual_ml"]), (1,1,1))

    def test_volume_surface_and_edge(self):
        a = np.zeros((8, 8, 9), bool)
        a[1:3, 1:4, 5:] = True
        spacing = np.array([3., 2., 1.])
        m = metrics(a, spacing)
        self.assertEqual((m["edge"], m["superior_mm2"]), (1, 36))
        self.assertAlmostEqual(m["ml"], 0.144)
        self.assertEqual(m["voxel_faces_mm2"], 168)
        x = surface(a, spacing)
        self.assertEqual(surface_distances(x,x)["mean_surface_mm"], 0)


class Time(unittest.TestCase):
    def setUp(self):
        self.seq = [dict(rr=1, pct=10*i, version="v1", t_ms=80*i, LV_ml=v, resolution_ms=140.)
                    for i,v in enumerate([8,2,6])]

    def test_no_crossing(self):
        for key, new in (("rr", 2), ("version", "v2"), ("t_ms", 0), ("pct", 0)):
            seq = self.seq[:-1] + [dict(self.seq[-1], **{key:new})]
            with self.assertRaises(ValueError):
                one_frame(seq)

    def test_order_and_extrema(self):
        self.assertEqual(intervals.extremum(self.seq, "LV", min)["interior"], 1)
        self.assertEqual(intervals.extremum(self.seq, "LV", max)["interior"], 0)
        self.assertEqual(intervals.extremum([self.seq[0], self.seq[2]], "LV", min)["interior"], 0)
        self.assertTrue(all(x["start"] < x["stop"] for x in one_frame(self.seq)))
        tied = self.seq[:2] + [dict(self.seq[2], LV_ml=2)]
        self.assertEqual(intervals.extremum(tied, "LV", min)["interior"], 0)


def dense(target, raw, loc, fraction):
    a = raw.astype(float)
    a[loc] = fraction
    s = occ.score(target, raw, loc, fraction, 1.)
    np.testing.assert_allclose(s["render_ml"], a.sum())
    np.testing.assert_allclose(s["symmetric_diff_ml"], np.abs(a-target).sum())
    np.testing.assert_allclose(occ.centroid(raw, loc, fraction),
                               np.average(np.indices(a.shape).reshape(3,-1), axis=1,
                                          weights=a.ravel()))
    return a


def brute(shape, inside, n):
    grid = np.indices(shape).reshape(3,-1)
    count = np.zeros(grid.shape[1])
    for step in product((np.arange(n)+0.5)/n-0.5, repeat=3):
        count += inside(grid + np.array(step)[:,None])
    return count.reshape(shape)/(n**3)


class Rendering(unittest.TestCase):
    def test_exact_resampling(self):
        x = np.zeros((2,3,4), bool)
        x[0,0,0] = True
        x[1,2,3] = True
        a = fraction(x, (7,8,9), 1.5, (1.25, 1.25, 1.25))
        self.assertAlmostEqual(a.sum(), 2*1.5**3)
        self.assertEqual(a[1,1,1], 1)
        self.assertEqual(a[2,2,2], 0.125)
        self.assertEqual(a[3,4,6], 1)
        self.assertEqual(a[2,5,5], 0.125)
        np.testing.assert_array_equal(fraction(x, x.shape, 1, (0,0,0)), x)
        with self.assertRaises((ValueError, AssertionError)):
            fraction(x, x.shape, 1.1, (0,0,0))

    def test_isometry(self):
        u = Rotation.from_euler("zy", [18,9], degrees=True).as_matrix()
        r = frame_rotation(np.eye(3), u @ np.diag([-1,1,-1]))
        np.testing.assert_allclose(r, u, rtol=0, atol=1e-12)
        for k, s in (("x",[1,0,0]), ("y",[0,2,0]), ("z",[0,0,3]),
                     ("xyz",[1,2,3]), ("fixed",[0,0,0])):
            np.testing.assert_array_equal(center_shift(np.arange(1,4), k), s)

    def test_binary_boundaries_and_extension(self):
        rng = np.random.default_rng(128)
        a = rng.random((7,8,9)) > 0.6
        shape = (13, 14, 15)
        u = Rotation.from_euler("zy", [12,7], degrees=True).as_matrix()/0.94
        bias = np.array([-1.12,-4.41,-2.36])
        raw, loc, inside = occ.native(occ.prepare(a), shape, u, bias)

        def direct(x):
            z = np.floor(u @ x + bias[:, None]+0.5).astype(int)
            keep = ((z>=0) & (z < np.array(a.shape)[:,None])).all(0)
            ans = np.zeros(z.shape[1], bool)
            ans[keep] = a[tuple(z[:,keep])]
            return ans

        for n in (1,2,4):
            actual = dense(raw, raw, loc, occ.integrate(loc, inside, n))
            np.testing.assert_array_equal(actual, brute(shape, direct, n))
        with self.assertRaises(ValueError):
            occ.native(occ.prepare(a), shape, 2*np.eye(3), bias)

    def test_identity_and_fractional_translation(self):
        a = np.zeros((9,9,10), bool)
        a[3:7,2:4,1:7] = True
        variants = []
        for delta in (0., 0.25):
            raw, loc, inside = occ.native(occ.prepare(a), a.shape, np.eye(3),
                                          np.array([-delta,0.,0.]))
            f = occ.integrate(loc, inside, 4)
            self.assertEqual(occ.score(a, raw, loc, f, 1.)["symmetric_diff_ml"], 24*delta)
            dense(a, raw, loc, f)
            variants.append((raw,loc,f))
        self.assertEqual(occ.contrast(*variants, a, a, 1.), 6.)

    def test_ellipsoid_subdivision(self):
        shape = (13, 14, 15)
        c = np.array([5.4,6.8,7.1])
        u = Rotation.from_euler("zy",[41,7],degrees=True).as_matrix()
        r = np.array([4.7,3.8,2.1])
        q = (u/r**2) @ u.T
        raw, loc, inside = occ.ellipsoid(shape, q, c)

        def direct(x):
            return ((u.T @ (x-c[:,None]) / r[:,None])**2).sum(0) <= 1

        for n in (1,2,4):
            d = dense(raw, raw, loc, occ.integrate(loc, inside, n))
            np.testing.assert_array_equal(d, brute(shape, direct, n))


class Tables(unittest.TestCase):
    def test_reference_checks(self):
        controls = read(HERE / "verification.csv")
        self.assertEqual(len(controls), 12)
        for r in controls:
            self.assertLess(abs(float(r["dice_difference"])), 1e-10)
            self.assertLess(abs(float(r["volume_difference_ml"])), 1e-8)
        precise = read(HERE / "exact.csv")
        self.assertEqual(len(precise), 50)
        for r in precise:
            self.assertLess(abs(float(r["volume_error_ml"])), 1e-8)
            self.assertLessEqual(float(r["dice"]), 1)
            self.assertGreater(float(r["dice"]), 0)
            self.assertAlmostEqual(1-float(r["dice"]),
                                   float(r["symmetric_diff_ml"])/(2*float(r["render_ml"])))

    def test_complete_versions(self):
        entries = read(HERE / "phases.csv")
        keys = {(x["version"], x["rr"], x["pct"]) for x in entries}
        self.assertEqual(len(entries), 24)
        self.assertEqual(len(keys), 24)
        for r in entries:
            self.assertEqual(r["status"], STATUS)
            self.assertEqual(r["H_version"], "v2")
            x = {k: float(v) for k,v in r.items() if k.endswith("_ml")}
            self.assertAlmostEqual(x["H_ml"], x["B_in_ml"] + x["M_in_ml"] +
                                   x["residual_ml"] - x["BM_overlap_in_ml"], places=7)
            for tag in ("LV","RV","LA","RA","B","M"):
                self.assertAlmostEqual(x[tag+"_ml"], x[tag+"_in_ml"]+x[tag+"_out_ml"], places=7)
        self.assertEqual(len(read(HERE / "mask_qc.csv")), 132)
        self.assertEqual(len(read(HERE / "versions.csv")), 60)
        self.assertEqual(len(read(HERE / "overlaps.csv")), 240)
        self.assertEqual(len(read(HERE / "timing.csv")), 12)

    def test_pairs_and_omissions(self):
        rows = read(HERE / "pairs.csv")
        self.assertEqual(len(rows), 78)
        self.assertEqual(sum(int(t["adjacent"]) for t in rows), 20)
        self.assertEqual(len(read(HERE / "omitted.csv")), 16)
        self.assertEqual(len(read(HERE / "extrema.csv")), 160)
        for r in rows:
            self.assertEqual(int(r["adjacent"]), int(r["below_resolution"]))
            self.assertLess(int(r["start"]), int(r["stop"]))
            self.assertAlmostEqual(float(r["dH_ml"]), sum(float(r[k]) for k in
                ("dB_in_ml", "dM_in_ml", "dresidual_ml")), places=7)

    def test_shape_pairs(self):
        states = read(HERE / "shape.csv")
        changes = read(HERE / "shape_changes.csv")
        movement = read(HERE / "motion.csv")
        phases = {(z["rr"], z["pct"]): z for z in movement}
        self.assertEqual(len(states), 312)
        self.assertEqual(len(changes), 260)
        for r in states:
            target = phases[r["rr"], r["pct"]]
            remaining = {"fixed": "xyz", "x": "yz", "y": "xz", "z": "xy", "xyz": ""}
            missing = remaining[r["mode"]]
            norm = np.linalg.norm([float(target[f"d{k}_mm"]) for k in missing])
            self.assertAlmostEqual(float(r["continuous_center_error_mm"]), norm)
            self.assertAlmostEqual(float(r["target_ml"]), float(target["H_ml"]))
            self.assertEqual(r["anchor"], "14" if r["rr"] == "1" else "1")
            self.assertTrue(0 < float(r["dice"]) <= 1)
            if r["form"] != "static":
                self.assertAlmostEqual(float(r["continuous_minus_target_ml"]), 0)
            if r["mode"] == "xyz":
                self.assertAlmostEqual(float(r["continuous_center_error_mm"]), 0)
            if r["anchor"] == r["pct"] and r["form"] in ("native", "static"):
                self.assertAlmostEqual(float(r["dice"]), 1)
        for r in changes:
            target = phases[r["rr"], r["stop"]]
            missing = remaining[r["mode"]]
            norm = np.linalg.norm([float(target[f"step_d{k}_mm"]) for k in missing])
            self.assertAlmostEqual(float(r["center_step_error_mm"]), norm)
            if r["form"] == "static":
                self.assertAlmostEqual(float(r["relative_error"]), 1)
            self.assertGreaterEqual(float(r["increment_error_ml"])+1e-7, abs(float(r["derror_ml"])))


if __name__ == "__main__":
    unittest.main()
