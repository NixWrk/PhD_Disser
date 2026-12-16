"""Queue gates, a pure geometry cross-check and a synthetic comparison."""
import unittest
from types import SimpleNamespace
from autonomous4 import passed_derivatives,make_jobs,Domain,RR,STATES
from solve4 import np,validate,compare,read,sha,PILOTS,placements,q,pinned_meta
from domain4 import gradient,m,array,binding,invoke,sobol,loadmat
from results4 import metric,layers,pair_differences,pilot_report

class Checks(unittest.TestCase):
    def test_bad_field(self):
        for v in (1e-7,-1.,np.nan):
            with self.assertRaises(ValueError):validate(np.eye(2),dict(residual=v,reciprocity=0.),1)
        with self.assertRaises(ValueError):validate([[1.,2.],[0.,1.]],dict(residual=0.,reciprocity=0.),1)

    def test_limit(self):
        compare(np.array([1.0249]),np.array([1.]))
        with self.assertRaises(ValueError):compare(np.array([1.026]),np.array([1.]))

    def test_step(self):
        z=np.array([.5,.5/16,.5/32,.5-.001,.5-.0005])
        self.assertLess(max(passed_derivatives(z,0.,1.,.5)),1.e-10)
        z[2]=.04
        with self.assertRaises(ValueError):passed_derivatives(z,0.,1.,.5)

    def test_sign(self):
        self.assertFalse(metric(np.array([[-.1,.3],[.2,.3]]))[-1])
        self.assertFalse(metric(np.array([[.4,.3],[.2,.1]]))[-1])
        self.assertTrue(metric(np.array([[.3,.3],[.2,.3]]))[-1])

    def test_axes(self):
        v=np.arange(2*4*4*3).reshape((2,4,4,3))
        x=layers(v)
        r=pair_differences(x[:,2]-x[:,0],["A","T4","R100"],1,14,23,"k")
        self.assertEqual(len(r),6)
        self.assertEqual(r[-1][6],(v[1,2,-1,-1]-v[1,0,-1,-1])*1000)

    def test_tetra(self):
        x=np.r_[np.zeros((1,3)),np.eye(3)]*10
        nodes,G,v=gradient(x[None],np.array([[0,1,2,3]]))
        np.testing.assert_allclose(G@(x/1000),np.sqrt(1e-6*v[0])*np.eye(3))

    def test_cubature(self):
        w=sobol()
        lib=binding()
        # A tetrahedron touching soft, lung, bone, heart, fat and exterior.
        t=array([[[0.,0.,0.],[5.,0.,0.],[0.,5.,0.],[0.,0.,5.]]])
        a=array(np.arange(64).reshape((4,4,4))%5,np.uint8)
        b=np.where(a==3,4,a).astype(np.uint8)
        d=array(a.shape,np.int32)
        atlas=np.empty((1,4096),np.uint8)
        counts=np.zeros((1,2,2,6),np.int32)
        invoke(lib.atlas,t,w,a,b,d,atlas,counts)
        old,near=m.tissue_at(dict(labels=a,nearest=b,affine=np.eye(4)),w@t[0])
        np.testing.assert_array_equal(atlas[0],old+16*near)
        for native in (True,False):
            out=np.zeros((1,2,11))
            mask=array(a>1,np.uint8)
            invoke(lib.sample,t,w,mask,d if native else d*0,atlas,t,out)
            pts=w@t[0]
            take=np.isin(old,[2,3,4]) if native else np.linalg.norm(pts,axis=1)<=1
            invalid=take & np.isin(old,[2,5])
            self.assertEqual(out[:,:,6:8].sum(),invalid.sum())
            np.testing.assert_allclose(out[:,:,8:].sum((0,1)),pts[take & ~invalid].sum(0))
            for j,s in enumerate((np.where(old==3,0,old),near)):
                for col,label in enumerate((0,1,4)):
                    self.assertEqual(out[:,:,j*3+col].sum(),(take & (s==label)).sum())

    def test_scope(self):
        p=placements()
        self.assertEqual(sorted(len(r["leads"]) for r in p.values()),[1]*4+[2]*5+[3]*2)
        self.assertTrue(all("T3" not in row["leads"] for row in p.values()))
        self.assertEqual(sum(len(x)-1 for x in RR.values()),10)

    def test_plan(self):
        d=Domain()
        table,_=pinned_meta(d,False)
        obj=SimpleNamespace(table=table,d=d,cases=placements())
        tasks=make_jobs(obj)
        q.validate_plan(dict(tasks=tasks))
        self.assertEqual(sum(len(j["names"]) for j in tasks),22*798+8)
        self.assertEqual(len(table["aliases"]),1080)
        self.assertEqual(len(table["items"]),877)
        self.assertTrue(all(table["items"][s]["blocked"]==[0,0] for s in STATES))

if __name__=="__main__":unittest.main()
