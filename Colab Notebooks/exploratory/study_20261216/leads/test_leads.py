"""Numerical audit of existing tables, including an independent separation test."""
import unittest
from xml.etree import ElementTree as ET
from collections import Counter
import itertools
from inputs import HERE, SUBJECTS, np, Group, inputs, table, series_three, series_one, teps
from directions import angle, axes, distance, residual, screen, witness
from run import products
from scipy.optimize import linprog


def dual(states):
    """Independent LP only on channel weights w and a signal margin t, never on rho."""
    states = np.asarray(states)
    n = states.shape[1]
    planes = np.concatenate([m[:,:-1].T for m in states])
    # Homogeneous constraints on very small derivatives can otherwise fit inside
    # a solver's absolute feasibility tolerance. Normalisation does not rotate them.
    planes = planes/np.max(np.abs(planes),axis=1,keepdims=True)
    h = states[:,:,-1]
    signs = np.array(list(itertools.product((-1.,1.), repeat=n)))
    a = np.vstack((np.c_[planes,np.zeros(len(planes))],np.c_[-h,np.ones(len(h))],
                   np.c_[signs,np.zeros(len(signs))]))
    b = np.r_[np.zeros(len(planes)+len(h)),np.ones(len(signs))]
    result = linprog(np.r_[np.zeros(n),-1.],A_ub=a,b_ub=b,bounds=(None,None),method="highs",
                     options={"primal_feasibility_tolerance":1e-10,
                              "dual_feasibility_tolerance":1e-10})
    assert result.success
    return -result.fun


class Algebra(unittest.TestCase):
    def test_signed_angles(self):
        self.assertAlmostEqual(angle([0,2],[0,-3]),180)
        self.assertAlmostEqual(angle(np.array([1.,0.]),np.array([0.,-1.])),90)
        with self.assertRaises(ValueError):
            angle(np.zeros(2),np.ones(2))

    def test_known_distance(self):
        # The nearest ray to (4,1) is (1,1). A free span already contains (4,1).
        m = np.array([[1.,1.,4.],[1.,2.,1.]])
        self.assertAlmostEqual(distance(m),1.5)
        self.assertAlmostEqual(distance(m,True),3/np.sqrt(2))
        self.assertEqual(residual(m[:,-1],m[:,:2]),0.)
        self.assertTrue(np.isclose(distance(np.array([[1.,1.,3.],[1.,2.,4.]])),0.))
        with self.assertRaises(ValueError):
            witness([np.array([[1.,0.,1.],[2.,1.,2.]])])

    def test_numerical_equality_unresolved(self):
        q = np.ones((3,2,6))
        q[1,0,4]=2
        self.assertEqual(screen(q),(True,False))
        q[1,0,4]=-1
        self.assertEqual(screen(q),(True,False))
        q[1,0,4]=1
        q[1,0,0]=1.05
        self.assertEqual(screen(q),(False,True))

    def test_refusals(self):
        for names in (("T3","R100"),("A","A")):
            with self.assertRaises(ValueError):
                Group("I","U1",names,np.ones((1,2,6)))
        invalid = np.ones((1,2,6))
        invalid[0,0,3]=float("nan")
        with self.assertRaises(ValueError):
            Group("I","U2",("T4","R100"),invalid)
        with self.assertRaises(ValueError):
            Group("III","U1",("T4","R100"),np.ones((2,2,6)))

    def test_multiple_subjects_no_common_direction(self):
        x = np.array([[1.,2.],[1.,1.]])
        y = x[::-1]
        self.assertGreater(min(distance(x),distance(y)),0)
        self.assertEqual(witness([x,y])["margin"],0.)
        self.assertEqual(dual([x,y]),0.)


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = inputs()
        cls.one = series_one()
        cls.three = series_three()
        cls.chest, cls.fd = teps(cls.profile)
        cls.multi = [g for g in cls.chest+cls.one+cls.three if len(g.names)>1 and g.case=="reference_soft"]

    def test_dual_check_all_47_installations(self):
        self.assertEqual(len(self.multi),47)
        for g in self.multi:
            for rel in (True,False):
                a = axes(g.last,rel)
                self.assertAlmostEqual(distance(a),dual([a]),places=8)
                self.assertEqual(residual(a[:,-1],a[:,:-1]),0.)
                self.assertEqual(np.linalg.matrix_rank(a[:,:-1]),len(g.names))

    def test_shared_margin_with_regional_changes(self):
        for q in table(HERE/"partition.csv"):
            states=[]
            for g in self.three:
                if g.names!=("T4",q["rear"]) or q["owner"] not in (g.subject,"both"):
                    continue
                for m, j in zip(g.data,g.details,strict=True):
                    components = {"uniform":[m[:,1]],"regional":[j[:,:3].sum(1),j[:,3],j[:,4]],
                                  "local":list(j[:,:5].T)}[q["partition"]]
                    a = np.column_stack([*components,m[:,2:5]])
                    if q["unit"]=="ppm":
                        a *= 1000/m[:,:1]
                    states.append(a)
            self.assertEqual(len(states),int(q["states"]))
            self.assertAlmostEqual(dual(states),float(q["margin"]),places=8)
            self.assertAlmostEqual(float(q["error_limit"])*2,float(q["margin"]),places=8)

    def test_angle_scale_and_determinant(self):
        for g in self.multi:
            x,y = axes(g.last),axes(g.last,True)
            for i,j in itertools.combinations(range(len(g.names)),2):
                self.assertAlmostEqual(angle(x[i],x[j]),angle(y[i],y[j]),places=9)
                for k,l in itertools.combinations(range(4),2):
                    a,b = x[[i,j]][:,[k,l]],y[[i,j]][:,[k,l]]
                    self.assertEqual(np.sign(np.linalg.det(a)),np.sign(np.linalg.det(b)))
                    expected = np.degrees(np.arctan2(abs(np.linalg.det(a)),a[:,0]@a[:,1]))
                    self.assertAlmostEqual(angle(a[:,0],a[:,1]),expected,places=9)

    def test_mesh_and_order(self):
        self.assertTrue(all(all(screen(q.data)) for q in self.chest+self.three))
        for sub in SUBJECTS:
            cases = [g for g in self.three if g.subject==sub and g.names==("T4","R100")]
            self.assertEqual(len(cases),30)
            for g in cases:
                ratios = g.data[:,1,1:5]/g.data[:,0,1:5]
                self.assertTrue((np.diff(ratios[:,[3,2,1,0]],axis=1)>0).all())
        self.assertLess(self.fd,4e-7)

    def test_gain_boundary(self):
        for r in table(HERE/"partition.csv"):
            g = float(r["gain_limit_pct"])/100
            k = float(r["k"])
            h = float(r["heart_ratio_min"])
            self.assertAlmostEqual(k*(1+g)/(1-g),h*(1-g)/(1+g),places=7)

    def test_noisy_pair_stability(self):
        # 2 x 2 singular values from trace and determinant instead of SVD.
        n = 0
        for g in self.three:
            if len(g.names)!=2:
                continue
            mats = g.data[:,:,1:3]
            def extremes(m):
                trace = float(np.sum(m*m))
                det = m[0,0]*m[1,1]-m[1,0]*m[0,1]
                big = np.sqrt((trace+np.sqrt(max(0.,trace**2-4*det**2)))/2)
                return (abs(det)/big if big else 0.), big
            drift = max(extremes(a-b)[1] for a,b in itertools.combinations(mats,2))
            n += extremes(mats[-1])[0]>drift
        self.assertEqual(n,396)

    def test_no_pooling_and_no_rear_invention(self):
        q = table(HERE/"trials.csv")
        keys = {(r["subject"],r["date"],r["posture"],r["trial"]) for r in q}
        self.assertEqual(len(q),len(keys))
        self.assertEqual(len(q),31)
        self.assertEqual(Counter(x["pulse_status"] for x in q),
                         {"candidate":23,"insufficient":6,"missing_window":2})
        for row in q:
            self.assertNotIn("T4/R",row["ratio"])
            self.assertNotIn("R100/T",row["ratio"])
            if row["pulse_status"]!="candidate":
                self.assertEqual(row["pulse_observed"],"")
            if row["ratio"].startswith(("R60","R140","L")):
                self.assertEqual(row["model"],"separate_CEM")
            if row["pulse_observed"]:
                self.assertAlmostEqual(float(row["heart_over_observed"])/float(row["Z_model_over_observed"]),
                                       float(row["normalized_heart_over_observed"]),places=7)

    def test_all_artifacts(self):
        for name,data in products().items():
            self.assertEqual(data,(HERE/name).read_bytes().replace(b"\r\n",b"\n"),name)
            self.assertNotIn(str(HERE).encode(),data)
            if name.endswith(".svg"):
                self.assertEqual(ET.fromstring(data).tag,"{http://www.w3.org/2000/svg}svg")
        self.assertEqual(len(table(HERE/"signed.csv")),131)
        self.assertEqual(len(table(HERE/"regional.csv")),113)
        self.assertEqual(len(table(HERE/"pad_effect.csv")),52)
        self.assertEqual(len(table(HERE/"proximity.csv")),29)


if __name__=="__main__":
    unittest.main()
