"""Unit tests and independent checks of the published summary for KR3."""
import unittest
import numpy as np
from scipy.optimize import linprog
from recover import HERE, rows, ES
from check_tables import passed
from conditions import signed_test
from effects import alias,scale

class Audit(unittest.TestCase):
    def test_components(self):
        self.assertFalse(passed(1.,2.,1.))
        self.assertFalse(passed(-1.,1.,-1.))
        self.assertFalse(passed(0.,0.,0.))
        self.assertTrue(passed(-2.,-2.1,-2.05))

    def test_gain_lp(self):
        q=np.array([[1.,1.],[2.,1.],[1.27,3.25],[.5,2.1]])
        for x,e in zip(q,scale(q)):
            a=np.r_[x,-x]
            sol=linprog([0.,1.],A_ub=np.stack((a,-np.ones(4)),axis=1),b_ub=[1,1,-1,-1])
            self.assertTrue(sol.success)
            self.assertAlmostEqual(sol.fun,e,places=11)
        with self.assertRaises(ValueError):scale(np.array([[0.,2.]]))

    def test_alias(self):
        j=np.zeros((2,11))
        j[:,0]=[1,2]
        j[:,10]=[3,4]
        j[:,7]=[1,1]
        a,s,k,x,_=alias(j,(0,1))
        np.testing.assert_allclose(x,[.5,-.5],atol=1.e-14)
        j[:,10]=[2,4]
        with self.assertRaises(ValueError):alias(j,(0,1))

    def test_sign_limit(self):
        m=np.array([[1.,1.,1.],[1.,2.,3.]])
        self.assertAlmostEqual(signed_test(m,np.array([1.,2.5])),0.)
        self.assertAlmostEqual(signed_test(m,np.array([1.,4.])),1./np.sqrt(10.))
        self.assertAlmostEqual(signed_test(m,np.array([3.,1.])),2./np.sqrt(2.))

    def test_pair_raw(self):
        steps=list(rows(ES/"arm_series/electric/findings/heart.csv"))
        for r in rows(HERE/"order.csv"):
            b=r["setup"]
            def h(s,lead):
                v,=[float(t["heart_step_mohm"]) for t in steps if t["id"]==b+"_"+s and t["channel"]==lead and
                     t["integration"]=="fresh" and t["level"]=="2"]
                return v
            for i,k in enumerate(b.split("_")[1:],1):
                ref=h("reference_soft",k)
                alt=h(r["scenario"],k)
                self.assertAlmostEqual(abs(alt/ref-1)*100,float(r["relative_"+str(i)+"_pct"]),places=10)

    def test_distinct_trials(self):
        t=list(rows(HERE/"observed.csv"))
        self.assertEqual(len(t),10)
        self.assertEqual(sum(r["pulse"]=="insufficient" for r in t),1)
        self.assertTrue(all(float(r["A_min"])>float(r["A_observed"]) for r in t))
        self.assertTrue(all(float(r["A_max_coverage_pct"])<.46 for r in t))
        for r in t:
            self.assertEqual(r["setup"].split("_")[1],"A")
            self.assertEqual(r["date"]=="2026-10-05","_T" in r["setup"])

if __name__=="__main__":unittest.main()
