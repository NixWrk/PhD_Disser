import math
import unittest
import mixing as m


class Tests(unittest.TestCase):
    def test_bounds_and_inverse(self):
        for a,b in [(1.,4.),(20.,1.4),(4.,4.)]:
            for x in (0.,1.e-4,.001,.01,.5,1.):
                y=[m.value(a,b,x,key)[0] for key in m.LAWS]
                self.assertLessEqual(y[0],y[1]+1.e-14)
                self.assertLessEqual(y[1],y[2]+1.e-14)
                if a!=b and 0<x<1:
                    self.assertAlmostEqual(m.fricke_fraction(a,b,a*math.exp(y[1])),x,places=13)
            for k in m.LAWS:
                self.assertAlmostEqual(m.value(a,b,0.,k)[0],0.)
                self.assertAlmostEqual(a*math.exp(m.value(a,b,1.,k)[0]),b)

    def test_derivative(self):
        for row in m.contrast():
            a,b,k = row["base_ohm_m"],row["blood_ohm_m"],row["law"]
            change,slope=m.value(a,b,1.e-8,k)
            self.assertAlmostEqual(change/1.e-8,slope,delta=2.e-6)
            if row["region"]=="L" and row["replaced_ml_L"]>0:
                self.assertFalse(row["inside_reference"])

    def test_negative_controls(self):
        for bad in (-.001,1.01,math.nan):
            with self.assertRaises(ValueError):
                m.value(3.,1.,bad)
        with self.assertRaises(ValueError):
            m.fricke_fraction(1.,1.,1.)
        with self.assertRaises(ValueError):
            m.value(3.,0.,.001)
        with self.assertRaises(ValueError):
            m.fricke_fraction(2.,1.,3.)

    def test_publications(self):
        a,b=m.reproduce()
        self.assertAlmostEqual(a["computed"],12.*(1.-7./800.)/(1.+14./800.))
        self.assertNotEqual(round(a["computed"],2),a["target"])
        self.assertEqual(round(b["computed"],2),b["target"])

    def test_equivalent(self):
        seen=[]
        for r in m.equivalent():
            a=m.limits.anchor[m.TISSUES[r["region"]]]
            change,_=m.value(a,m.limits.ref["Blood"],r["fricke_replaced_ml_L"]/1000.)
            self.assertAlmostEqual(change,r["dlogrho"])
            seen.append(r["fricke_replaced_ml_L"])
        self.assertEqual(len(set(seen)),3)


if __name__=="__main__":
    unittest.main()
