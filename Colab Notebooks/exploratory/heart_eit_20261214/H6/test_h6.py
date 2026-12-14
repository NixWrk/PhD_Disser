"""Independent algebra, controls and saved aggregate checks. Run with python -B."""
import csv
import unittest
import numpy as np
from scipy.optimize import linprog
from transfer import HERE, original, weights, metrics, geometry
from run import harmonics, fit, SAMPLES


def rows(name):
    with (HERE/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class CheckH6(unittest.TestCase):
    def test_geometry(self):
        r = original()
        self.assertAlmostEqual(r[0]["k"], 1.2)
        self.assertAlmostEqual(r[1]["tissue_fraction"], 11/36)
        self.assertAlmostEqual(r[4]["tissue_fraction"], 0)
        self.assertGreater(abs(r[8]["tissue_fraction"]), .1)
        with self.assertRaises(ValueError):
            geometry(20, 20)

    def test_one_direction_and_leakage(self):
        a = np.array([[4., 6., 8., 1.], [2., 3., 4., .5]])
        k = dict(weights(a))["LS"]
        self.assertAlmostEqual(metrics(a,k)["worst_fraction"], 0)
        self.assertAlmostEqual((np.r_[1.,-k] @ a)[3], 0)
        a[1, 3] = 0
        self.assertAlmostEqual(metrics(a,k)["heart"], 1)

    def test_minimax_independently(self):
        leads = rows("leads")
        for r in rows("model"):
            if r["method"] != "minimax":
                continue
            t,l = [np.array([float(a[j+"_ohm"]) for j in "SLF"]) for a in leads
                   if (a["uid"], a["lead"]) == (r["uid"],r["lead"])]
            # min u subject to -u <= 1-k*l/t <= u
            p = linprog([0,1], A_ub=np.c_[np.r_[l/t, -l/t],-np.ones(6)],
                        b_ub=np.repeat([1,-1],3), bounds=[(None,None),(0,None)])
            self.assertTrue(p.success)
            np.testing.assert_allclose(p.x,[float(r["k1"]), float(r["worst_fraction"])],atol=1e-8)
            self.assertGreater(p.fun,.2)

    def test_independent_arms_and_three_references(self):
        for r in rows("model"):
            if r["lead"] != "140+100+60" or r["method"] != "LS":
                continue
            a = np.array([[float(y[j+"_ohm"]) for j in "SLFH"] for y in rows("leads")
                          if y["uid"]==r["uid"] and (y["lead"]=="140" or
                            (y["role"]=="L" and y["lead"] in ("100","60")))])
            k = np.linalg.solve(a[1:, :3].T, a[0,:3])
            np.testing.assert_allclose(k,[float(r[f"k{i}"]) for i in [1,2,3]],rtol=1e-7)
            w = np.r_[1.,-k]
            np.testing.assert_allclose(w @ a[:,:3], 0, atol=1e-10)
            arm = np.array([1.,0.,0.,0.])
            self.assertEqual(w @ arm, 1)
            self.assertEqual(np.linalg.matrix_rank(np.column_stack([a[:,:3],arm])),4)
            self.assertAlmostEqual(w @ a[:,3]/a[0,3],float(r["heart"]),places=6)

    def test_phase_and_gain(self):
        phi = np.arange(SAMPLES)*2*np.pi/SAMPLES
        c = np.array([[np.cos(phi), np.sin(phi)]])
        d = harmonics(c,1.)
        self.assertAlmostEqual(d["phase_LT_deg"],-90)
        self.assertAlmostEqual(d["phase_out_T_deg"],45)
        self.assertAlmostEqual(d["rms_ratio"],np.sqrt(2))
        self.assertAlmostEqual(fit(c),0)

    def test_records_and_holdout(self):
        data = rows("levels")
        self.assertEqual(len({(r["uid"],r["rec"]) for r in data}),15)
        for group in ("repeat","holdout"):
            seen = {}
            for r in rows(group):
                key = (r["uid"],r["rec"],r["method"])
                self.assertEqual(seen.setdefault(key,r["k"]),r["k"])
                if r["method"]=="raw":
                    self.assertEqual(float(r["rms_ratio"]),1.)
                if group=="repeat":
                    self.assertIn(r["segment"],("1","3"))
                    self.assertGreaterEqual(int(r["n"]),2)
        self.assertEqual({r["tag"] for r in rows("breath")},
                         {"A01","A02","A04","A05","A06","A08","B01","B02","B03","B04"})


if __name__=="__main__":
    unittest.main()
