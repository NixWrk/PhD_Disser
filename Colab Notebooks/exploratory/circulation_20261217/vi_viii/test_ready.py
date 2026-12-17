"""Совместные проверки VI и VIII без нового решения поля."""
import unittest as ut
import numpy as np
import pandas as pd
from coupling import region, matrix_rho, effective, couple, BLOOD, laws, HERE
from link8 import report, evaluate, signals
from contrast6 import compare, review
from design import matrix
from queue6 import group, variants, prepare_one, version, EXTRA, GRIDS
from size import kernel
from size.protocol6 import ANCHORS, read
from passive6 import extend

class Coupling(ut.TestCase):
    def test_roundtrip(self):
        for law in laws.LAWS:
            for host in (BLOOD/2, BLOOD, 2.71, 8., 21.):
                for f in (0.,.03,.4,.92):
                    y=effective(host,BLOOD,f,law)
                    self.assertAlmostEqual(matrix_rho(y,BLOOD,f,law),host,places=9)
    def test_domain(self):
        for args in [(21.,1.,.1,"parallel"),(.1,2.,.9,"series"),(3.,1.,1.,"fricke"),(1.,1.,0.,"x")]:
            with self.assertRaises(ValueError):matrix_rho(*args)
        for b in [[0,2],[0,np.nan],[-1,0]]:
            with self.assertRaises(ValueError):region(b,2,2.7,"fricke",index=0)
        with self.assertRaises(ValueError):region([0,1],3,2.7,"fricke",index=0,deep=True)
    def test_changing_domain(self):
        for law in laws.LAWS:
            case=region([1,2,3],[20,40,60],2.7,law,index=0)
            np.testing.assert_allclose(case["dln"],0.,atol=1.e-14)
            self.assertLess(region([1,2],20,2.7,law,index=0)["dln"][1],0.)
    def test_refusal(self):
        data=pd.read_csv(HERE/"flow/demo.csv")
        mix,pulse=couple(data)
        self.assertEqual(len(mix),15)
        self.assertEqual(len(pulse.columns),13)
        self.assertEqual(len(mix[mix.outside==1599]),3)
        self.assertTrue((mix[mix.outside>0].region=="lung").all())
        data.loc[30,"B_soft_ml"]+=1
        with self.assertRaises(ValueError):couple(data)
    def test_hidden(self):
        a={r["case"]:r for r in report()}
        self.assertEqual(len(a),8)
        self.assertLess(a["fricke"]["fitted_hidden"],1.e-9)
        x=a["fat_10ms"]
        self.assertLess(x["fitted_fat"],1.e-10)
        self.assertGreater(x["fitted_hidden"],15*x["prior_hidden"])
        self.assertLess(x["fitted_visible"],x["prior_visible"])
        self.assertEqual(a["omit_soft"]["rank"],2)
    def test_inconsistent_prior(self):
        t,s=signals()
        x=evaluate(s,t,"test","parallel")
        self.assertGreater(x["fitted_hidden"],1.e-3)
        self.assertLess(x["fitted_visible"],x["prior_visible"])

class Geometry(ut.TestCase):
    def test_matrix(self):
        self.assertEqual(len(version()),64)
        w,links,b=matrix()
        self.assertEqual((len(w),len(links),len(b)),(144,58,2024))
        self.assertEqual(len(variants(w,b)),2040)
        self.assertEqual(sum(r["role"]=="main" for r in b),506)
        self.assertEqual(sum(r["role"]=="pair_pending" for r in w),1)
        self.assertEqual(len({r["record_id"] for r in links}),58)
        self.assertTrue(all(prepare_one(r["batch_id"])["request"] is None for r in b))
    def test_groups(self):
        self.assertEqual(len(GRIDS),7)
        self.assertEqual(group("U2",2,["B60","BV60"]),"central")
        self.assertEqual(group("U2",2,["B140","BV140"]),"lateral")
        with self.assertRaises(ValueError):group("U2",2,["T4"],True)
        with self.assertRaises(ValueError):kernel.check_session("U1",["B60","A"],"U3/2026-10-22/unmarked/007")
        with self.assertRaises(ValueError):kernel.check_session("U3",["A","B60"],"U3/2026-10-22/unmarked/007")
    def test_passive(self):
        p=np.kron(np.eye(2),np.array([[1,0],[0,1],[0,-1],[-1,0]]))
        v=dict(terminal=np.arange(1,9),area_mm2=np.ones(8))
        r,z=extend(v,p,[([1],np.eye(1),1.,0,0)]*4)
        self.assertEqual(len(r["terminal"]),12)
        self.assertEqual(len(v["terminal"]),8)
        self.assertTrue(np.all(z[8:]==0.))
        self.assertTrue(np.array_equal(z[:8],p))

    @ut.skipUnless((HERE/"private/checked.json").is_file(),"local geometry")
    def test_review(self):
        s=read(HERE/"private/checked.json")
        self.assertEqual(len(s["tickets"]),1728)
        self.assertTrue(any(x.startswith(EXTRA) for x in s["tickets"]))
        self.assertFalse(any(x.startswith(("U1_S_T3_","U1_S_BV60_","U2_S_R100_","U2_S_R200_"))
                             or "_AE5_" in x for x in s["tickets"]))
        v=next(iter(s["tickets"]))
        with self.assertRaises(ValueError):prepare_one(v,dict(batch_id=v,ticket_sha="broken"))
        for a in ANCHORS:
            for level in (1,2):
                g=group(a[:2],level,["A"])
                loc=HERE/"private/nested"/f"{a[:2]}_{g}_L{level}"
                contact=read(loc/"pads/report.json")["sets"][a[:2]+"_S_A"]
                ret=kernel.prepare(a,level,"soft",contact,external_grid=read(loc/"parts.json"))
                self.assertIsNone(ret["request"])
                self.assertIn("contacts_unconfirmed",ret["reasons"])

class Metrics(ut.TestCase):
    def test_thresholds(self):
        for distance,exact,overlap in [(1,1,1),(1.2,0,1),(2,0,1),(2.1,0,0)]:
            _,h=compare([0,0],[distance,0],-1,1,1)
            self.assertEqual((h["other_fits_exact"],h["boxes_intersect"]),(exact,overlap))
    def test_asymmetric(self):
        r,_=compare([-4,-3],[6,-4],-2,3,2)
        self.assertEqual(r[0]["zero_offset_mohm"],0)
        self.assertEqual(r[0]["actual_per_ml"],2)
        self.assertEqual(r[1]["local_turn"],1)
        for args in [([1],[], -1,1,1),([np.nan],[1],-1,1,1),([1],[2],1,2,1)]:
            with self.assertRaises(ValueError):compare(*args)
    def test_saved(self):
        pairs,channels=review()
        self.assertEqual((len(pairs),len(channels)),(4,10))
        self.assertAlmostEqual(max(r["max_gap_mohm"] for r in pairs if r["step_ml"]==6),7.5072936929)
        self.assertEqual(sum(r["boxes_intersect"] for r in pairs),2)

if __name__=="__main__":
    ut.main()
