"""Synthetic tests independent of all electrical solutions."""
import unittest
from scipy.optimize import linprog
from source import np
from projection_check import Facets, stages, build


def lp(matrix,bounds,y,tau):
    n=len(bounds)
    ends=[]
    for sign in (1,-1):
        res=linprog(np.r_[sign,np.zeros(n-1)],A_ub=np.vstack((matrix,-matrix)),
                    b_ub=np.r_[y+tau,-y+tau],bounds=bounds,method="highs")
        if res.status==2:
            return None
        if not res.success:
            raise RuntimeError(res.message)
        ends.append(res.x[0])
    return ends


class TestBounds(unittest.TestCase):
    def test_saturated(self):
        f=Facets([[2.]], [[-10,10]])
        self.assertEqual(f.project([0],1),(-.5,.5))
        self.assertEqual(f.project([21],1),(10.,10.))
        self.assertIsNone(f.project([22],1))
        self.assertEqual(f.need([5],-.5),6)
        self.assertEqual(f.need([0],11),float("inf"))

    def test_parallel(self):
        f=Facets([[1.,-1.],[2.,-2.],[0.,0.]], [[-10,10],[0,2]])
        self.assertEqual(f.project([0,0,0],1),(-.5,2.5))
        self.assertIsNone(f.project([0,0,-1.1],1))
        self.assertEqual(f.rank,f.nuisance)
        self.assertAlmostEqual(f.need([0,0,-1.1],1),1.1)

    def test_no_response(self):
        f=Facets([[0,0],[0,0]],[[-60,60],[0,1]])
        self.assertEqual(f.project([-1,1],1),(-60.,60.))
        self.assertIsNone(f.project([0,1.1],1))
        with self.assertRaises(ValueError):
            f.project([0,0],0)

    def test_intersection(self):
        self.assertEqual(len(stages()),26)
        box=dict(V=[-60,60],S=[-1,2],F=[-2,1],A=[-4,4],J=[0,5])
        row=dict(J=dict.fromkeys(box,1.))
        doc=dict(box=box,setups=dict(sample=dict(channels=dict(t=row))))
        f=build(doc,"sample",["t"],"common")
        self.assertEqual(f.project([0],1),(-5,1))

    def test_against_linprog(self):
        random=np.random.default_rng(20261217)
        count=0
        for d in (1,2,3):
            for m in (1,2,4,8,14):
                for i in range(10):
                    mat=random.normal(size=(d,m))
                    b=random.uniform(.25,5.,(m,2))
                    b[:,0]*=-1
                    if m>1:
                        b[1,0]=0
                    if d>1 and i%2==0:
                        mat[1]=mat[0]
                    y=random.normal(size=d)*(1 if i<5 else 50)
                    tau=random.uniform(.2,2)
                    f=Facets(mat,b)
                    pred=f.project(y,tau)
                    expected=lp(mat,b,y,tau)
                    self.assertEqual(pred is None,expected is None)
                    if pred is not None:
                        np.testing.assert_allclose(pred,expected,rtol=0,atol=1.e-7)
                    h=random.uniform(*b[0])
                    b[0]=h
                    gap=f.need(y,h)
                    self.assertEqual(gap<=tau,lp(mat,b,y,tau) is not None)
                    self.assertIsNotNone(lp(mat,b,y,gap+1.e-6))
                    if gap>1.e-5:
                        self.assertIsNone(lp(mat,b,y,gap-1.e-6))
                    count+=1
        self.assertEqual(count,150)


if __name__=="__main__":
    unittest.main()
