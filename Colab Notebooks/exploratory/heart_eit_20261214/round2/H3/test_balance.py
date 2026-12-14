"""Run with python -B -m unittest -v test_balance in this directory."""
import os
for env_var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env_var]="1"
import unittest
from itertools import product
from scipy.optimize import linprog
from balance import (WORK, HERE, SCHEDULE, S, readframes, diff, line, side,
                     compute, table, ml, limits, sign, np)
from masks import touch


class Methods(unittest.TestCase):
    def test_faces_not_diagonals_or_outside(self):
        a = np.zeros((3,4,5),bool)
        a[0,0,0] = a[1,1,1] = True
        b = np.zeros_like(a)
        b[1,0,0] = True
        self.assertEqual(touch(a,b),1)
        b[0,1,0] = True
        self.assertEqual(touch(a,b),1)
        # Two edge sites have four neighbours each, two of them shared.
        self.assertEqual(touch(~b,b),6)
        self.assertEqual(touch(a,~a),2)
        self.assertEqual(touch(np.ones_like(a),np.zeros_like(a)),0)

    def test_exact_tie_is_not_flip(self):
        a = dict(rr=1,t_ms=0,pct=10,B_n=43,H_n=100,Bin_n=40,Bin_skin_n=9,B_skin_n=6,
                 voxel_ml=.25,LV_n=8,V_n=16)
        b = dict(a,t_ms=10,pct=11,B_n=37,Bin_n=32,H_n=80)
        z=limits(a,b,"B")
        self.assertEqual((z["one_tie_ml"],z["each_tie_ml"],z["strict_remove_n"],z["fits_skin"]),
                         (1.5,.75,7,0))
        self.assertEqual(sign(diff(a,b,"f")),0)
        self.assertEqual(limits(a,b,"f")["each_tie_ml"],0)
        f = limits(a,dict(b,Bin_n=31),"f")
        self.assertEqual(f["strict_remove_n"],2)
        self.assertAlmostEqual(f["one_tie_ml"],.3125)
        self.assertAlmostEqual(f["each_tie_ml"],25/180)

    def test_exact_line_and_nonnegative_slope(self):
        self.assertEqual(line([0,2,3],[2,4,5]),(0,1,2))
        self.assertEqual(line([0,1,2],[5,4,2]),(1.5,0,3.5))
        self.assertEqual(line([0,1,2],[3,7,7]),(1,2,4))

    def test_side_minimum(self):
        for d in product((-2,0,3), repeat=3):
            q=side(*d)
            self.assertEqual(min(q),0)
            np.testing.assert_array_equal(-np.diff(q),d)
            np.testing.assert_array_equal(-np.diff(side(*d,q[0]+1)),d)
            with self.assertRaises(ValueError):
                side(*d,q[0]-1)


class RealCT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g,cls.static = readframes()
        cls.detail,cls.public = compute()

    def test_times_and_no_wrap(self):
        a,b=self.g.values()
        with self.assertRaises(ValueError):
            diff(a[-1],b[0],"LV")
        with self.assertRaises(ValueError):
            diff(a[1],a[0],"LV")
        steps=self.detail["steps"]
        self.assertEqual(len(steps),18)
        for r,q in SCHEDULE.items():
            s=[z for z in steps if z["rr"]==r]
            self.assertEqual({(v["start_pct"],v["end_pct"]) for v in s},
                             set(zip(q,q[1:]))|set(zip(q,q[2:])))
            for z in s:
                self.assertEqual(z["dt_ms"]>140,bool(z["bridge"]))
                self.assertAlmostEqual(z["dB_mL"],z["dA_mL"]+z["dV_mL"],places=7)
                self.assertAlmostEqual(z["dBU_mL"],z["dB_mL"]+z["dAo_ml"]+z["dPA_ml"],places=7)

    def test_omissions(self):
        for z in self.detail["omission"]:
            rows=[x for x in self.g[z["rr"]] if x["pct"]!=z["omit_pct"]]
            def values(k):
                return np.array([a["Bin_n"]/a["H_n"] if k=="f" else a[k+"_n"] for a in rows])
            d=np.sign(np.diff(values(z["ref"])))*np.sign(np.diff(values(z["target"])))
            self.assertEqual(int(sum(d<0)),z["opposite"])
            self.assertEqual(int(sum(d==0)),z["zero"])
            self.assertEqual(z["n"],len(rows)-1)
            self.assertEqual(z["opposite"],z["retained_opposite"]+z["new_opposite"])
        for k,r,n in [("B",1,2),("BU",1,5),("B",2,0),("BU",2,0)]:
            obj=next(o for o in self.public if (o["rr"],o["ref"],o["target"])==(r,"LV",k))
            self.assertEqual(obj["opposite"],n)

    def test_switches(self):
        crossings=[]
        for z in self.detail["switches"]:
            self.assertAlmostEqual(z["delta_fixed_ml"]+z["tie_share"]*z["extra_ml"],0)
            self.assertEqual(z["crossing"],z["delta_fixed_ml"]*z["delta_full_ml"]<0)
            if z["crossing"] and not z["bridge"]:
                crossings.append((z["rr"],z["start_pct"],z["full"]))
        self.assertEqual(crossings,[(1,14,"BU"),(1,33,"B"),(1,43,"BU"),(1,53,"BU"),(1,82,"B")])

    def test_discrete_thresholds(self):
        for v in self.detail["limits"]:
            a,b=[next(x for x in self.g[v["rr"]] if x["pct"]==v[tag]) for tag in ("start_pct","end_pct")]
            hi,lo=(a,b) if v["hi_pct"]==a["pct"] else (b,a)
            k=v["target"]
            key="Bin" if k=="f" else k
            def signed(n):
                return ((hi[key+"_n"]-n)*(lo["H_n"] if k=="f" else 1)
                        -lo[key+"_n"]*(hi["H_n"] if k=="f" else 1))
            self.assertLess(signed(v["strict_remove_n"]),0)
            self.assertGreaterEqual(signed(v["strict_remove_n"]-1),0)
            self.assertEqual(v["fits_skin"],v["strict_remove_n"]<=hi[key+"_skin_n"])
            if k!="f":
                self.assertAlmostEqual(v["each_tie_ml"]*2,abs(v["delta"]),places=8)
            else:
                e=v["each_tie_ml"]
                self.assertAlmostEqual((ml(hi,"Bin")-e)/ml(hi,"H"),(ml(lo,"Bin")+e)/ml(lo,"H"))

    def test_minimax_against_linear_program(self):
        for z in self.detail["affine"]:
            if z["n"]<3:
                self.assertEqual(z["sup_ml"],"")
                continue
            rows=[v for v in self.g[z["rr"]] if z["start_pct"]<=v["pct"]<=z["end_pct"]
                  and v["pct"]!=z["omit_pct"]]
            y=np.array([ml(v,z["variable"]) for v in rows])
            t=np.array([v["t_ms"]/1000 for v in rows])
            a=np.stack([np.ones_like(t),t],axis=1)
            m=np.column_stack([np.vstack([a,-a]),-np.ones(2*len(t))])
            res=linprog([0,0,1],A_ub=m,b_ub=np.r_[y,-y],bounds=[(None,None),(0,None),(0,None)])
            self.assertTrue(res.success)
            self.assertAlmostEqual(res.fun,z["sup_ml"],places=7)

    def test_reservoirs_and_valves(self):
        for z in self.detail["flows"]+self.detail["example"]:
            for names,targets in [(["IL","M","Eao","Oao"],["LA","LV","Ao"]),
                                  (["IR","T","Epa","Opa"],["RA","RV","PA"])]:
                q=[z[k+"_ml"] for k in names]
                self.assertGreaterEqual(min(q),-1e-8)
                for i,k in enumerate(targets):
                    self.assertAlmostEqual(q[i]-q[i+1],z["d"+k+"_ml"])
        for r in SCHEDULE:
            rows=[z for z in self.detail["flows"] if z["rr"]==r and z["method"].startswith("constant")]
            self.assertAlmostEqual(np.ptp([z["IL_rate_ml_s"] for z in rows]),0)
            self.assertAlmostEqual(np.ptp([z["IR_rate_ml_s"] for z in rows]),0)
            self.assertTrue(any(z["closed_AV"]==0 for z in rows))

    def test_counterexample(self):
        ex=self.detail["example"]
        self.assertEqual(len(ex),3)
        for k in ("LV0_ml","RV0_ml","dLA_ml","dRA_ml","dAo_ml","dPA_ml","dB_ml","dV_ml","dBU_ml"):
            self.assertAlmostEqual(np.ptp([z[k] for z in ex]),0)
        self.assertEqual([x["closed_AV"] for x in ex],[1,1,0])
        self.assertGreater(abs(ex[0]["dLV_ml"]-ex[1]["dLV_ml"]),6)
        self.assertLess(ex[0]["dLV_ml"]*ex[2]["dLV_ml"],0)

    def test_loss_bounds(self):
        for z in self.detail["law"]:
            a,b=[next(x for x in self.g[z["rr"]] if x["pct"]==z[tag]) for tag in ("start_pct","end_pct")]
            self.assertLessEqual(z["left_loss_min_ml"],-diff(a,b,"LV"))
            self.assertGreaterEqual(z["left_loss_max_ml"],-diff(a,b,"LV"))
            for dl in (z["left_loss_min_ml"],z["left_loss_max_ml"]):
                dr=z["loss_ml"]-dl
                self.assertGreaterEqual(min(dl,dr,dl-diff(a,b,"Ao"),dr-diff(a,b,"PA"),
                                           ml(a,"LV")-dl,ml(a,"RV")-dr),-1e-8)

    def test_static_only(self):
        rows=[x for x in self.public if x["series"]==S]
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]["pairs"],rows[0]["opposite"]),(0,""))
        q=self.static
        self.assertGreater(q["B_n"],q["Bin_n"])
        self.assertEqual(q["B_n"],sum(q[k+"_n"] for k in ["LA","LV","RA","RV"]))
        self.assertAlmostEqual(ml(q,"B"),440.0572416,places=5)

    def test_saved_tables(self):
        for path,rows in [(HERE/"balance.csv",self.public)]+[(WORK/(k+".csv"),v) for k,v in self.detail.items()]:
            saved=table(path)
            self.assertEqual(len(saved),len(rows))
            for a,b in zip(saved,rows):
                self.assertEqual(set(a),set(b))
                for k,v in b.items():
                    if isinstance(v,float):
                        self.assertAlmostEqual(float(a[k]),v,delta=1e-9*max(1.,abs(v)))
                    else:
                        self.assertEqual(a[k],str(v))
