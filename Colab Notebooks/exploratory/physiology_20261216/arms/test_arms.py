"""Offline tests. Integration cases read existing de-identified tables and completed III only."""
import unittest
from collections import Counter
import copy
from sources import HERE,III,read
import anatomy
from audit import np,control,protocol,check_profile,BASE,SHAPES,GRIDS
from controls import match_ii,pad_controls,prior,swap,pad_row,isolated_i
from effects import assess,effects,interactions
from linearity import errors,log_mix,summaries,trials


class Math(unittest.TestCase):
    def test_interaction(self):
        v = interactions(-2,3,-4,8)
        self.assertEqual((v["first"],v["second"],v["additive"],v["joint"],v["interaction"]),
                         (5,-2,3,10,7))
        self.assertEqual(interactions(8,-4,3,-2)["interaction"],7)

    def test_hidden_grid_failure(self):
        self.assertEqual(assess(np.array([-1.,1,-1,1]))["pass_L2"],0)
        self.assertEqual(assess(np.array([-1.,1,1,1]))["pass_L2"],1)
        self.assertEqual(assess(np.array([-1.,1,1,1]))["pass_L1"],0)
        self.assertEqual(assess(np.array([1.,1,2,1]))["pass_L2"],0)
        self.assertEqual(assess(np.zeros(4))["pass_L2"],0)
        with self.assertRaises(ValueError):
            assess(np.array([1.,1,np.nan,1]))

    def test_bound(self):
        self.assertEqual(anatomy.membership([1,1,1,5],2),"nearer_thorax")
        self.assertEqual(anatomy.membership([-1,-1,-1,-5],2),"nearer_humerus")
        for t in ([-1,1,1,5],[1,1,1,4],[1,1,-1,-5]):
            self.assertEqual(anatomy.membership(t,2),"ambiguous")

    def test_error_sign_and_zero(self):
        delta,pct = errors(np.array([-2.,0]),np.array([-2.2,0]))
        self.assertAlmostEqual(delta[0],-.2)
        self.assertAlmostEqual(pct[0],10)
        self.assertTrue(np.isnan(pct[1]))

    def test_hide_vs_remove(self):
        a,b = np.ones(10),np.ones(10)
        b[0] = .999
        b[8] = 1.002
        row = pad_row("U2","A+T4","T4","I_L0",a,b)
        self.assertEqual(row["hidden_Z_mohm"],0)
        self.assertAlmostEqual(row["removal_Z_mohm"],-1)
        self.assertAlmostEqual(row["removal_Jheart_mohm"],2)


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rho,cls.raw,cls.ch = control()

    def test_wrong_profile(self):
        p = protocol(III,"III")
        p["rho"]["heart_down"][2]*=1.003
        with self.assertRaises(AssertionError):
            check_profile(p)

    def test_all_contacts(self):
        c = read(HERE/"contacts.csv")
        self.assertEqual(len({(v["subject"],v["lead"],v["role"]) for v in c}),48)
        self.assertEqual(Counter(x["status"] for x in c),
                         {"nearer_thorax":40,"nearer_humerus":4,"cut":2,"scheme_excluded":2})
        self.assertEqual(sum(int(x["QC_checks"]) for x in c),216)
        self.assertTrue(all(x["status"]=="nearer_thorax" for x in c if x["lead"]=="T4"))
        self.assertTrue(all(float(x["artificial_clearance_lower_mm"])>0 for x in c
                            if x["artificial_clearance_lower_mm"]))
        self.assertEqual({x["role"] for x in c if x["lead"]=="T3" and x["status"]=="cut"},{"I+","I−"})

    def test_coverage_and_peaks(self):
        o,t,j = effects(self.ch)
        self.assertEqual((len(o),len(t),len(j)),(11,1221,330))
        self.assertEqual(len({(x["subject"],x["leads"],x["channel"],x["effect"]) for x in t}),1221)
        self.assertEqual(sum(x["A_present"] for x in o),3)
        self.assertTrue(all(x["Z_pass"]==x["H_pass"]==29 and x["highest"]=="radius_both" for x in o))
        self.assertEqual(sum(1-x["H_pass"] for x in t),35)
        self.assertTrue(all(x["Z_pass"] and x["Jheart_pass"] for x in t))
        self.assertTrue(all(x["signs_match"] for x in t if x["H_pass"]))
        for x in o:
            self.assertAlmostEqual(x["reference_both_mohm"],x["reference_core_mohm"]+
                x["reference_layer10_mohm"]+x["core_x_layer_mohm"],places=10)
            self.assertAlmostEqual(x["dZ_mohm"],x["reference_both_mohm"]+
                x["radius_soft_mohm"]+x["radius_x_both_mohm"],places=10)
        a = [x for x in o if x["A_present"]]
        self.assertEqual([round(float(x["dZ_mohm"]),4) for x in a],[2.4032,69.3164,.8459])

    def test_fixed_geometry(self):
        t = summaries(self.raw,self.ch,self.rho)
        h = [z for z in t if z["test"]=="heart_down"]
        self.assertEqual(sum(z["n_all"] for z in h),1320)
        self.assertLess(max(z["max_pct_all"] for z in h),.01577)
        self.assertFalse(any(z["sign_mismatch"] for z in t))
        self.assertAlmostEqual(np.exp(log_mix(self.rho))*self.rho[0],
                               1/(.9/self.rho[0]+.1/self.rho[8]))
        for k in self.ch:
            for mode,test,state,obs,pred,_ in trials(self.raw,k,self.rho):
                if test=="soft_to_mixed10" and mode=="base":
                    a = self.ch[k][state+"_soft"]
                    b = self.ch[k][state+"_mixed10"]
                    np.testing.assert_array_equal(obs,1000*(b[0]-a[0]))
                    np.testing.assert_allclose(pred,1000*log_mix(self.rho)*a[3:6].sum(0))
                if test=="core_to_soft" and mode=="base":
                    j = self.ch[k][state+"_core"][12]
                    np.testing.assert_allclose(pred,1000*j*np.log(self.rho[0]/self.rho[9]))

    def test_no_grid_borrowing(self):
        k = ("U1_T4_R100","T4")
        bad = copy.deepcopy(self.ch)
        bad[k][BASE][3,1]+=1.e-9
        with self.assertRaisesRegex(ValueError,"J mismatch"):
            match_ii(bad,self.rho)
        data = match_ii(self.ch,self.rho)
        self.assertEqual(len(data),42)
        self.assertTrue(all("R" in x["leads"] and x["exact_pass"] for x in data))
        self.assertLess(max(x["max_pct_all"] for x in data if x["mode"]=="arm_up"),.00945)
        for x in data:
            if x["mode"]=="both":
                self.assertGreater(abs(x["actual_mohm"]),abs(x["interaction_mohm"]))

    def test_partner_is_not_removal(self):
        a = pad_controls(self.rho)
        b,early = prior(self.rho)
        self.assertEqual((len(a),len(b),len(swap(self.ch))),(9,6,8))
        self.assertTrue(all(x["subject"]=="U2" for x in b))
        self.assertEqual([z["record"] for z in early if z["record"]],[f"0{i}" for i in range(12,18)])
        self.assertTrue(all(x["remaining"]==x["leads"][2:] for x in a+b))
        self.assertTrue(all(x["removal_Z_mohm"]>0 for x in a+b))

    def test_isolated_leads(self):
        x = isolated_i(self.rho)
        self.assertEqual([(t["subject"],t["only"]) for t in x],[("U1","T4"),("U2","T3"),("U2","T4")])
        for t in x:
            self.assertTrue(t["arm_down_mohm"]<0<t["arm_up_mohm"])
            self.assertAlmostEqual(t["central_Jext_ohm"]/t["Jext_ohm"],1,places=6)


if __name__=="__main__":
    unittest.main()
