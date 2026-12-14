"""Small independent checks. No access to CT, electrical traces or MATLAB."""
import csv
import unittest
from unittest.mock import patch
import numpy as np
from absolute import HERE, classify, bounds, anchor, fit, source, DATA
from scoped import scalar


def check(rho,mode="primary",frequency=100000,device="Scorpion"):
    return classify(rho,mode=mode,frequency_hz=frequency,device=device)


def table(name):
    with (HERE/(name+".csv")).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


class Policy(unittest.TestCase):
    def test_scopes(self):
        for v in (float("nan"), -1, 100, float("inf")):
            for m in ("primary","trend"):
                with self.assertRaises(ValueError):
                    check([anchor[0],v,*anchor[2:]],m)
        r=list(anchor)
        r[1]=22
        with self.assertRaises(ValueError):
            check(r)
        self.assertEqual(check(r,"trend")[0],"trend_only")
        self.assertEqual(check([x for x,y in bounds()])[1],["soft_background","lung","heart","fat"])
        for kw in (dict(frequency=50000),dict(device="unknown")):
            with self.assertRaises(ValueError):
                check(anchor,**kw)

    def test_wrong_input(self):
        with patch("absolute.digest",return_value="invalid"):
            with self.assertRaisesRegex(ValueError,"Unverified"):
                source(next(iter(DATA)))

    def test_same_level(self):
        # The exact best constant for relative errors at 40 and 50 is their harmonic mean.
        m=np.array([40.,50.])
        j=np.zeros((2,5))
        j[:,0]=30
        sol=fit(m,np.full(2,46.),j,"primary")
        self.assertAlmostEqual(sol["relative"],1/9,places=8)
        self.assertAlmostEqual(46+30*np.log(sol["rho"][0]/anchor[0]),2*40*50/90)
        with self.assertRaises(ValueError):
            fit([0.,40.],m,j,"primary")

    def test_lp_order_and_reversal(self):
        y=np.array([2.31,11.,anchor[2],2.65,14.])
        jac=np.diag([5.,6.,7.,8.,9.])
        z0=np.full(5,70.)
        target=z0+jac@np.log(y/anchor)
        for ix in [slice(None),slice(None,None,-1)]:
            sol=fit(target[ix],z0[ix],jac[ix],"primary")
            np.testing.assert_allclose(sol["rho"],y,rtol=1.e-9)
            self.assertEqual(sol["status"],"interior_candidate")

    def test_observed_levels(self):
        lv=table("levels")
        self.assertEqual(len(lv),46)
        self.assertEqual(len([v for v in lv if v["use"]=="other_record"]),14)
        for r in table("fit"):
            trial=[v for v in lv if v["person"]==r["person"] and v["pose"]==r["pose"] and v["use"]=="fit"]
            self.assertEqual(len(trial),8)
            self.assertEqual(len({v["FEM_ohm"] for v in trial if v["lead"]=="arm"}),1)
            y=np.array([float(v["observed_ohm"]) for v in trial])
            z=np.array([float(v["FEM_ohm"]) for v in trial])
            self.assertAlmostEqual(max(abs(z/y-1))*100,float(r["FEM_max_pct"]),places=6)
            self.assertAlmostEqual(np.linalg.norm(z-y)/np.sqrt(8),float(r["FEM_rmse_ohm"]),places=6)

    def test_spatial(self):
        q=table("spatial")
        self.assertEqual(len(q),90)
        for key in {(r["person"],r["lead"]) for r in q}:
            v=[r for r in q if (r["person"],r["lead"])==key]
            self.assertEqual(len(v),5)
            self.assertAlmostEqual(sum(float(r["element_magnitude_share_pct"]) for r in v),100,places=7)
            for r in v:
                x=[float(r[f"within_{d}mm_pct"]) for d in (20,40,80)]
                self.assertTrue(0<=x[0]<=x[1]<=x[2]<=100)
                self.assertLessEqual(abs(float(r["signed_over_absolute"])),1+1e-10)

    def test_second_check(self):
        trial=[r for r in table("second_levels") if r["scenario"]=="second"]
        self.assertEqual(len(trial),32)
        pairs=[]
        for r in table("second"):
            if r["scenario"]!="second":
                continue
            self.assertEqual(r["status"],"bound_active")
            group=[x for x in trial if x["person"]==r["person"] and x["pose"]==r["pose"]]
            ratios={(x["record"],x["lead"]):float(x["FEM_ohm"])/float(x["observed_ohm"]) for x in group}
            self.assertAlmostEqual(max(abs(v-1) for v in ratios.values())*100,float(r["FEM_max_pct"]),places=6)
            for lead in ("R60","R100","R140","R200"):
                self.assertTrue(ratios[lead,lead]<1<ratios[lead,"arm"])
                pairs.append(ratios[lead,"arm"]/ratios[lead,lead])
        self.assertEqual(len(pairs),16)
        self.assertEqual((round(min(pairs),2),round(max(pairs),2)),(1.46,2.55))

    def test_rank_stability(self):
        for name in ("designs","designs_second"):
            data=table(name)
            for scale in ("mOhm","relative"):
                for n,mode,lead in (("2","linked","R100+R200"),("3","free","A+R100+R200")):
                    opts=[r for r in data if (r["n"],r["mode"],r["scale"])==(n,mode,scale)]
                    self.assertEqual(max(opts,key=lambda r:float(r["worst_sigma_min"]))["leads"],lead)

    def test_gain(self):
        cases={"a":{"R100":{"x":2,"y":1},"A":{"x":5,"y":5}}}
        g=scalar(cases,("x","y"))
        self.assertAlmostEqual(g,10/3)
        worst=lambda a:max(abs(1-.4*a),abs(1-.2*a))
        self.assertTrue(worst(g-.001)>worst(g)<worst(g+.001))
        rows=[r for r in table("coefficients") if r["mode"]=="linked" and r["fit"]=="STL"]
        self.assertEqual(len(rows),9)
        self.assertEqual(len({r["g"] for r in rows}),1)
        self.assertEqual(sum(r["kv_retained"]!="" for r in rows),5)
        for r in rows:
            self.assertAlmostEqual(float(r["noise_gain"])**2,1+float(r["g"])**2,places=7)


if __name__=="__main__":
    unittest.main()
