"""Synthetic tests plus optional checks of the verified private CT handoff."""
import sys
import unittest

from inputs_iv import RR, PRIVATE, np, queue, placements
from prepare import one_ct, plan, Preparation, check_pair, composition
from sample_iv import Pair
import models as m

REAL = "--real" in sys.argv
if REAL:
    sys.argv.remove("--real")


class Geometry(unittest.TestCase):
    def setUp(self):
        self.pivot = np.array([0., 0., 0.])
        self.ref = dict(index=0, rr=1, pct=14, center=np.array([5., 1., 3.]), H_ml=8.,
                        axes=np.eye(3), radii=np.array([5., 4., 3.]))
        theta = np.pi/6
        c, s = np.cos(theta), np.sin(theta)
        self.R = np.array([[c,-s,0], [s,c,0], [0,0,1]])
        self.g = dict(self.ref, index=1, pct=23, H_ml=1., center=self.ref["center"]+[1.,2.,3.],
                      axes=self.R)

    def form(self, v=False, d=False, move="fixed", r=False):
        return m.recipe(self.ref, self.g, self.pivot, "native", v, d, move, r)

    def test_isolated_axes(self):
        for mode, xyz in zip(("fixed","x","y","z","xyz"),
                             ([0,0,0],[1,0,0],[0,2,0],[0,0,3],[1,2,3])):
            s = self.form(move=mode)
            m.close(s["center_mm"], xyz)
            self.assertEqual(s["volume_ml"], 8.)

    def test_volume_and_rotation(self):
        for v, r, value in [(True,False,np.eye(3)*.5), (False,True,self.R), (True,True,self.R*.5)]:
            s = self.form(v=v, r=r)
            m.close(np.asarray(s["source_lps_to_static_lps"])[:3,:3], value)
            self.assertEqual(s["source"], 0)

    def test_deformation_only(self):
        s = self.form(d=True)
        self.assertEqual(s["source"], 1)
        self.assertEqual(s["volume_ml"], 8.)
        A = np.asarray(s["source_lps_to_static_lps"])[:3,:3]
        m.close(A, 2*self.R.T)
        m.close(A @ self.g["axes"], 2*np.eye(3))

    def test_full_and_bounds(self):
        s = self.form(True, True, "xyz", True)
        A = np.asarray(s["source_lps_to_static_lps"])
        m.close(A[:3,:3], np.eye(3))
        m.close(A[:3,3], self.pivot-self.ref["center"])
        a = np.ones((3,3,3), bool)
        x = np.array([[0,0,0],[2,2,2],[3,0,1],[-1,0,1]]) + A[:3,3]
        np.testing.assert_array_equal(m.inside(s,x,a,np.eye(4)), [1,1,0,0])

    def test_no_mixed_cycles(self):
        self.g["rr"] = 2
        with self.assertRaises(ValueError):
            self.form()
        with self.assertRaises(ValueError):
            check_pair(dict(rr=1,start=92,stop=1))
        with self.assertRaises(ValueError):
            one_ct(2, dict(rr=2,pct=11), "sha")

    def test_sphere_has_no_orientation(self):
        self.assertEqual(len(set(m.key(*s) for s in m.settings())), 90)
        with self.assertRaises(ValueError):
            m.recipe(self.ref,self.g,self.pivot,"sphere",True,False,"xyz",True)


class Partition(unittest.TestCase):
    def test_swap_and_reversal(self):
        a = np.array([1,0,1,1,0,0], bool)
        b = np.array([0,1,1,0,0,1], bool)
        old = np.array([3,3,3,4,0,1], np.uint8)
        alt = np.array([4,1,1,4,0,1], np.uint8)
        f = m.flux(a,b,old,alt,0.5)
        r = m.flux(b,a,old,alt,0.5)
        self.assertEqual(f["policy_difference_ml"], 1.)
        self.assertEqual(f["nearest_released_fat_ml"], 1.)
        self.assertEqual(f["soft_occupied_lung_ml"], .5)
        for k in m.POLICIES:
            for t in m.TISSUES.values():
                self.assertEqual(f[f"{k}_occupied_{t}_ml"], r[f"{k}_released_{t}_ml"])
        self.assertEqual(m.flux(a,a,old,alt,.5)["released_ml"], 0)

    def test_reject_bone_or_outside(self):
        for k in (m.OUT, m.BONE):
            with self.assertRaises(ValueError):
                m.assign(np.array([k]), np.array([True]))
            with self.assertRaises(ValueError):
                m.background(np.array([m.HEART]), np.array([k]), "nearest")

    def test_tissues_outside_grid(self):
        base = np.ones((2,2,2), np.uint8)
        result = m.tissue_at(dict(labels=base,nearest=base,affine=np.eye(4)),
                             np.array([[0,1,1], [1,1,1], [2,0,1], [-1,0,1]]))
        np.testing.assert_array_equal(result[0], [1,1,5,5])

    def test_composition(self):
        for rr in RR:
            for v in ("v1","v2"):
                c = composition(rr,v)
                for k, s in c["phases"].items():
                    f = s["f"]
                    self.assertLessEqual(f["residual_nonblood"]-1e-10, f["fixed_high"])
                    self.assertLessEqual(f["fixed_low"], f["residual_blood"]+1e-10)
                    for name, n in zip(("fixed_low","fixed_high"), c["nonblood_limits_ml"]):
                        self.assertAlmostEqual((1-f[name])*s["H_ml"], n)


class Safety(unittest.TestCase):
    def test_placements(self):
        leads = placements()
        self.assertEqual(len(leads), 11)
        for k, row in leads.items():
            self.assertNotIn("T3",k)
            self.assertEqual(row["shift_mm"],0)
            self.assertFalse(row["simultaneous_record_assumed"])
            self.assertEqual(row["caution"], "posterior_contour" if "_R" in k else "")

    def test_dependencies(self):
        p = plan({})
        self.assertFalse(p["electrical"])
        self.assertEqual(p["signal_inputs"], [])
        self.assertTrue(queue.validate_plan(p))
        self.assertEqual(len([s for s in p["tasks"] if s.get("hold")]), 2)
        p["tasks"][1]["after"] = ["missing"]
        with self.assertRaises(ValueError):
            queue.validate_plan(p)

    def test_anchor_allowlist(self):
        a = one_ct(1, dict(rr=1,pct=14,secret=1234), "sha")
        self.assertEqual(set(a), {"rr","anchor_pct","mask_sha256","role","status","coordinate_system"})

    def test_immutable_queue(self):
        from tempfile import TemporaryDirectory
        PRIVATE.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=PRIVATE) as d:
            root = PRIVATE / d
            calls = []
            def work(job, tmp, tick):
                calls.append(job["id"])
                return {"value":1}
            def accept(job, payload):
                self.assertEqual(payload, {"value":1})
            p = {"tasks":[dict(id="a"),dict(id="b",after=["a"]),dict(id="hold",hold="test")]}
            for _ in range(2):
                out,state = queue.execute(root,p,work,accept)
                self.assertEqual(state,dict(a="ok",b="ok",hold="excluded"))
            self.assertEqual(calls, ["a","b"])
            f = out / "a" / "accepted.json"
            bad = queue.read(f)
            bad["payload"]["value"] = 9
            f.write_bytes(queue.encode(bad))
            _,state = queue.execute(root,p,work,accept)
            self.assertEqual(state,dict(a="invalid",b="blocked",hold="excluded"))


@unittest.skipUnless(REAL, "requires verified private inputs")
class RealInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prep = Preparation()
        cls.prep.run()

    def test_block_reader(self):
        for rr in RR:
            reader = Pair(self.prep,rr,*RR[rr][:2])
            p = self.prep.static["center"]
            x = np.arange(-70,71,5)
            xyz = np.stack(np.meshgrid(x,x,x,indexing="ij"),-1).reshape(-1,3)+p
            full = reader.sample(xyz)["materials"]
            self.assertTrue(np.any(full[0] != full[1]))
            for model in self.prep.plan["models"]:
                states = reader.sample(xyz, model=model, policy="nearest")["materials"]
                self.assertTrue(np.all(np.any(states == m.HEART, axis=1)))
            for v in ("v1","v2"):
                x1 = reader.sample(xyz,law="f_only_fixed_shape",version=v,fraction="fixed_low")
                np.testing.assert_array_equal(*x1["materials"])
                x2 = reader.sample(xyz,law="f_with_real_shape",version=v,fraction="fixed_low")
                np.testing.assert_array_equal(x1["blood_fraction"], x2["blood_fraction"])
                np.testing.assert_array_equal(full, x2["materials"])
                spatial = reader.sample(xyz, law="spatial_chambers_with_residual",version=v)
                np.testing.assert_array_equal(full==m.HEART, spatial["compartments"]>0)
                self.assertEqual(set(np.unique(spatial["compartments"])), set(range(7)))
            with self.assertRaises(ValueError):
                reader.sample(xyz,law="spatial_chambers_with_residual",version="v2",model=m.DEFORM)
            reader.mask.cache_clear()
            reader.compartments.cache_clear()

    def test_provenance(self):
        with self.assertRaises(ValueError):
            Pair(self.prep,1,92,1)
        for rr in RR:
            bad = self.prep.read_cycle(rr)["payload"]
            bad["phases"][str(RR[rr][0])]["mask_sha256"] = "bad"
            with self.assertRaises(ValueError):
                self.prep.accept(dict(kind="geometry",rr=rr),bad)


if __name__ == "__main__":
    unittest.main()
