"""Independent arithmetic checks of observed arrays. No simulated clinical records."""
import unittest
import numpy as np
from scipy.optimize import linprog
from checks import HERE, PRIVATE, rows
from cycle import windows, fixed_floor, free_ratio, at_ratio
from signs import feasible, normal, projections
from spatial import inputs, MAIN
from geometry import arrays


class ElectricalCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.holds = [w for w in windows() if w[4]=="H6"]
        cls.raw, cls.ws, cls.ops, cls.rec, cls.split, cls.partner, cls.P, cls.obs = inputs()

    def test_equivalent_distance_to_primal_lp(self):
        for series, label, A, bounds, _, c in self.holds:
            y=c.mean(0)
            d=fixed_floor(y,A,bounds)
            for i in [0, 6, 32, 63, 64, 65, 98, 120, 128, 203, 255, d.argmax()]:
                res=linprog([0.,0.,0.,0.,1.], A_ub=np.c_[np.vstack([A,-A]), -np.ones(4)],
                            b_ub=np.r_[y[i],-y[i]],bounds=[*bounds,(0.,None)],method="highs")
                self.assertTrue(res.success)
                self.assertAlmostEqual(d[i],res.fun,places=6)

    def test_ratio_thresholds(self):
        for k in ("EIT_JUL_L","EIT_SEP1_M"):
            _, _, A, box, _, _=next(w for w in self.holds if w[0]==k)
            v=np.vstack([w[-1].mean(0) for w in self.holds if w[0]==k])
            optimum,_=free_ratio(v,A,box)
            self.assertFalse(feasible(v,A,box,optimum-.00001))
            self.assertTrue(feasible(v,A,box,optimum+.00001))
            for t in np.linspace(-1,1,79):
                z=projections(v,A[:,1:],box[1:],normal(t))
                self.assertGreaterEqual(max(z.max(),0.)+1.e-6,optimum)
            b=A[1,0]/A[0,0]
            self.assertLessEqual(at_ratio(v,A,box,b),max(fixed_floor(v,A,box))+1.e-6)

    def test_two_independent_wave_examples(self):
        import sources
        for k, sets, _, _, _ in sources.operators().values():
            w=[r for r in rows(HERE/"witness.csv") if r["series"]==k]
            self.assertEqual(len(w),2)
            tag=w[0]["operator"]
            row=sets[tag,4096][sources.tr.CASES[0]]
            box=sources.bounds(row["rho_ohm_m"], sources.SCALES["uniform"])
            J=sources.matrix(row)[:2]*1000.
            ref=next(r for r in rows(HERE/"heart.csv") if
                     (r["series"],r["operator"],r["variant"])==(k,tag,w[0]["ratio"]))
            J[1,0]=float(ref["b_test"])*J[0,0]
            # Independent feasibility construction by fixing one of the three
            # nuisance variables at a bound and solving two linear equations.
            y=np.vstack([r[-1].mean(0) for r in self.holds if r[0]==k])
            for heart in [np.zeros(len(y)), .01*np.sin(np.pi*np.arange(len(y))/256)**2]:
                possible=np.zeros(len(y),bool)
                for j in range(3):
                    other=[i for i in range(3) if i!=j]
                    for point in box[j]:
                        rhs=y-J[:,j]*point-np.outer(heart,J[:,3])
                        X=np.linalg.solve(J[:,other],rhs.T).T
                        possible |= np.all((X>=box[other,0]-1e-9)&(X<=box[other,1]+1e-9),axis=1)
                self.assertTrue(possible.all())

    def test_template_direct_formula(self):
        trials=[r for r in rows(HERE/"transfer.csv") if r["kind"]=="same_person"]
        self.assertEqual(len(trials),24)
        for r in trials:
            self.assertNotEqual(r["target"],r["source"])
            v=self.P[r["source"]]
            ref=[]; diff=[]
            for g,(a,b) in self.split.items():
                self.assertFalse(set(a)&set(self.partner[b]))
                Y=self.obs[r["target"]][r["sample"]][g]
                pred=np.outer(v[b],v[a]@Y[a]/(v[a]@v[a]))
                ref.extend(Y[b].ravel())
                diff.extend((pred-Y[b]).ravel())
            self.assertAlmostEqual(float(r["E_single"]),100*np.linalg.norm(diff)/np.linalg.norm(ref),places=6)

    def test_prediction_invariance(self):
        # A perturbation confined to withheld rows must not change the estimate.
        for k in MAIN:
            for a,t in self.split.values():
                z=self.P[k].copy()
                Y=self.obs[k]["full"]
                b=next(iter(Y.values())).copy()
                fit=np.linalg.lstsq(z[a,None],b[a],rcond=None)[0]
                b[np.r_[t,self.partner[t]]]=np.nan
                np.testing.assert_array_equal(fit,np.linalg.lstsq(z[a,None],b[a],rcond=None)[0])

    def test_breath_endpoints(self):
        x=[r for r in rows(HERE/"respiration.csv") if r["target"].startswith("B")]
        self.assertEqual(len(x),2)
        norms=[float(r["measured_mV"])*float(r["transfer_error"]) for r in x]
        self.assertAlmostEqual(*norms,places=5)

    def test_geometry_vs_independent_steps(self):
        data=arrays()
        for rr in (1,2):
            steps=[r for r in rows(PRIVATE/"H3/steps.csv") if r["bridge"]=="0" and int(r["rr"])==rr]
            for k in ("LV","RV","A","B","V","H","LV1","V1","B1"):
                region=data[k][:9] if rr==1 else data[k][9:]
                np.testing.assert_allclose(np.diff(region),[float(r["d"+k+"_mL"]) for r in steps],atol=1.e-7)
        for r in rows(HERE/"geometry.csv"):
            label=r["predictor"]
            if label not in ("H","V","B","A","RV"):
                continue
            suf="" if r["segmentation"]=="current" else "1"
            x=data[label if label=="H" else label+suf]
            y=data["LV"+suf]
            b=np.linalg.lstsq((x[:9]-x[0])[:,None],y[:9]-y[0],rcond=None)[0][0]
            np.testing.assert_allclose(float(r["coefficient"]),b,atol=1.e-8)
            e=np.diff(b*x[9:]-y[9:])
            np.testing.assert_allclose(float(r["rmse_ml"]),np.linalg.norm(e)/np.sqrt(2.),atol=1.e-7)


if __name__=="__main__":
    unittest.main()
