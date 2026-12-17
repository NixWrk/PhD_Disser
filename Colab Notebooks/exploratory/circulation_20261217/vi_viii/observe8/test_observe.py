import unittest
import numpy as np
from scipy.optimize import linprog
if __package__:
    from . import observe as o, threshold as t
else:
    import observe as o, threshold as t


class Observation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank=o.load()
        cls.results=o.evaluate(cls.bank)
        cls.limits=t.evaluate(cls.bank)

    def test_constants(self):
        x=next(iter(self.bank.values()))
        np.testing.assert_allclose(o.view(x,-20),o.view(x+55,-20),atol=1.e-10)
        np.testing.assert_allclose(o.view(x,0),o.view(x,1600))

    def test_origin(self):
        tags,z=o.dictionary(o.candidates(self.bank,"main"))
        self.assertEqual(len(tags),68)
        keep=o.match(z[0,:1],(tags,z),1,True,.0001,False)
        self.assertEqual(list(keep),[0])
        self.assertNotIn(0,o.match(z[0,:1],(tags,z),1,False,.0001,False))

    def test_gain(self):
        x=np.array([[[0.,1.,-1.]],[[0.,-.5,.5]],[[0.,0.,0.]]])
        y=x[0]*2
        self.assertEqual(o.compatible(y,x,1.,False).tolist(),[True,False,False])
        self.assertEqual(o.compatible(y,x,.01,True).tolist(),[True,False,False])
        self.assertFalse(o.compatible(y+2,x,.01,True).any())
        self.assertFalse(o.compatible(y,x,.01,False).any())

    def test_bad_inputs(self):
        x=np.zeros((1,1,80))
        for bad in (0,-1):
            with self.assertRaises(ValueError):o.compatible(x[0],x,bad,False)
        with self.assertRaises(ValueError):o.match(x[0],([],x),3,False,1,False)
        x[0,0,0]=np.inf
        with self.assertRaises(ValueError):o.compatible(x[0],x,.1,True)

    def test_prior(self):
        a=self.results.query("channels==0")
        self.assertEqual(len(a),96)
        self.assertTrue(((a["count"]==4)&(a.covered==1)).all())

    def test_contrasts(self):
        d=self.results.query("test=='main' and model=='main' and gain_free==0 and tol_ml==3 and channels==1")
        self.assertEqual(d.query("shift_free==0").unique_correct.sum(),4)
        l=d.query("shift_free==1")
        self.assertTrue(((l.edv_count==2)&(l.sv_count==1)&(l.covered==1)).all())
        bad=self.results.query("test=='altered' and model=='main' and gain_free==1 and tol_ml==6 and channels==1 and shift_free==0")
        self.assertEqual((bad.refused.sum(),bad.false_single.sum()),(3,1))
        self.assertEqual(bad.query("false_single==1").answers.iloc[0],"175/56")

    def test_no_hidden(self):
        copy={k:t.copy() for k,t in self.bank.items()}
        for s in copy.values():s[2]*=140.
        different=o.evaluate(copy)
        self.assertTrue(different.answers.equals(self.results.answers))
        self.assertFalse(different.hidden_worst_ml.equals(self.results.hidden_worst_ml))

    def test_second(self):
        a,b=[self.results[self.results.channels==i].reset_index(drop=True) for i in [1,2]]
        self.assertEqual(len(a),384)
        self.assertTrue(a.answers.equals(b.answers) and a.curves.equals(b.curves))
        q=self.limits.query("test=='main' and model=='main' and gain_free==0 and independent==0 and eligible==1")
        self.assertEqual(len(q),8)
        self.assertTrue(((q.bound_ml<1.)==q.correct).all())

    def test_lp(self):
        _,data=o.dictionary(self.bank)
        y=data[0,1:2]
        x=data[::5,1:2]
        u=t.mismatch(y,x,True)
        for cost,s in zip(u,x,strict=True):
            mat=np.stack([np.r_[s[0],-s[0]],-np.ones(160)],axis=1)
            ref=linprog([0.,1.],A_ub=mat,b_ub=np.r_[y[0],-y[0]],bounds=(0,None),method="highs")
            self.assertTrue(ref.success)
            self.assertAlmostEqual(ref.fun,cost,places=6)

    def test_shared_time(self):
        a,b=[self.limits[self.limits.independent==i].reset_index(drop=True) for i in [0,1]]
        self.assertTrue(a.eligible.equals(b.eligible))
        self.assertTrue((a.bound_ml.dropna()>=b.bound_ml.dropna()-1.e-10).all())


if __name__=="__main__":unittest.main()
