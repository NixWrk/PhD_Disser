"""Public numerical and regression tests, no access to private recordings."""
import csv
import hashlib
import re
import unittest
import numpy as np
from readings import HERE, EX, OCT, NOV, selected, index, metrics, switched_export
from analysis_z03 import circle, gap, phase_defect, ce_fit, transfer


def table(name):
    with (HERE/(name+".csv")).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


class Calculations(unittest.TestCase):
    def test_signed_coupling(self):
        for c,d in ((4.,2.),(-4.,2.),(-4.,-2.),(7.,20.)):
            a,b,x = 10.,6.,4.
            m = a,b,c,d
            # Independent reproduction with phase as free argument. Includes 0 and pi.
            z = x*np.exp(1j*np.linspace(0,2*np.pi,2049))
            ratio = (z-a)/c
            y = abs(b+d/ratio)
            np.testing.assert_allclose(circle(m,x), [min(y),max(y)],atol=1e-12)
            self.assertAlmostEqual(gap(m,x,y[100]),0)
            self.assertAlmostEqual(gap(m,x,max(y)+1),1)
            w = b+d/ratio[300]
            records = [dict(BEI=abs(v),BPH_deg=np.angle(v,deg=True)) for v in (z[300],w)]
            self.assertLess(phase_defect(m,*records),1e-11)

    def test_circle_domain(self):
        for m,x in [((2,1,1,1),2),((2,1,1,1),0),((2,1,1,0),1),((2,-1,1,1),1)]:
            with self.assertRaises(ValueError):
                circle(m,x)

    def test_october_selection(self):
        r = dict(samples="12000",date=OCT,start_s="2",stop_s="10",cycles="5")
        pairs = [(2000+i*1200,3000+i*1200) for i in range(5)]
        win = dict(accepted=pairs,start=2000,stop=10000)
        _,_,idx = selected(r,win)
        self.assertEqual(len(idx),5000)
        self.assertNotIn(3000,idx)
        with self.assertRaises(ValueError):
            selected(r,dict(win,accepted=pairs[:-1]+[pairs[-2]]))
        with self.assertRaises(ValueError):
            selected(dict(r,date=NOV),win)

    def test_raw_units_and_parity(self):
        a,b,idx = selected(dict(samples="10000",date=NOV,start_s="1",stop_s="9"),None)
        t = np.zeros((10000,11))
        t[:,3] = 50
        t[:,5] = -60
        t[:,7] = 123
        t[:,9] = -7
        t[::2,3] += 1
        t[1::2,3] -= 1
        m = metrics(t,t[:,3:5],1,idx,a,b)
        self.assertEqual((m["BEI"],m["half_parity"],m["CE"],m["CPH_deg"]),(50,1,123,-7))
        self.assertAlmostEqual(m["as_real"],25)
        self.assertAlmostEqual(m["as_abs"],100)
        with self.assertRaises(ValueError):
            metrics(t,1000*t[:,3:5],1,idx,a,b)
        t[:,5] = 90
        with self.assertRaises(ValueError):
            metrics(t,t[:,3:5],1,idx,a,b)

    def test_switch_bytes(self):
        a = np.zeros((3,37),dtype=np.uint8)
        a[:,0],a[:,8] = 16,1
        a[:,1],a[:,9] = [255,0,1],[0,2,1]
        a[:,13:17] = np.frombuffer((5000000).to_bytes(4,"little"),dtype=np.uint8)
        a[:,21:23] = np.frombuffer((-3600).to_bytes(2,"little",signed=True),dtype=np.uint8)
        t = np.zeros((3,11))
        t[:,0],t[:,3],t[:,5] = a[:,1],50,-10
        flags = []
        switched_export(a,t,flags)
        self.assertEqual(flags[0].tolist(),[0,2,1])
        for col in (3,5,7):
            changed = t.copy()
            changed[0,col] += 1
            with self.assertRaises(ValueError):
                switched_export(a,changed,[])
        a[1,9]=3
        with self.assertRaises(ValueError):
            switched_export(a,t,[])

    def test_rank_and_keys(self):
        with self.assertRaises(ValueError):
            ce_fit([dict(CE=1,BEI=3)]*4)
        with self.assertRaises(ValueError):
            index([dict(k=1)]*2,"k")


class Findings(unittest.TestCase):
    def test_fingerprints(self):
        for line in (HERE/"sources.sha256").read_text(encoding="utf-8").splitlines():
            expected,name = line.split("  ")
            data = (EX/name).read_bytes().replace(b"\r\n",b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(),expected)

    def test_sources(self):
        primary = table("exports")
        extra = {(r["date"],r["record"]):int(r["samples"]) for r in table("controls")}
        self.assertEqual((len(primary),len(extra)),(31,8))
        self.assertEqual(sum(int(q["samples"]) for q in primary)+sum(extra.values()),2807315)
        self.assertEqual(sum(r["base"]=="missing_window" for r in primary),2)
        self.assertLess(max(float(r["max_BEI"]) for r in primary+table("controls")),3e-14)
        self.assertLess(max(float(r["max_BPH"]) for r in primary+table("controls")),5e-7)

    def test_residuals(self):
        readings = index(table("signals"),"trial","ch")
        rows = table("residuals")
        self.assertEqual((len(rows),sum(r["model"]=="III" for r in rows)),(58,20))
        self.assertEqual(sum(r["lead"]=="A" for r in rows),22)
        for r in rows:
            signal = readings.pop((r["trial"],r["ch"]))
            self.assertEqual((signal["lead"],signal["BEI"]),(r["lead"],r["BEI"]))
            x,z = float(r["BEI"]),float(r["Z"])
            self.assertAlmostEqual(z-x,float(r["e"]),places=7)
            self.assertAlmostEqual((z-x)*100/x,float(r["e_pct"]),places=6)
            self.assertTrue(float(r["e_real"])*float(r["e"])>0)
            self.assertTrue(float(r["e_abs"])*float(r["e"])>0)
            if r["lead"]=="A":
                self.assertGreater(z-float(signal["raw_max"]),39.62)
            if r["trial"].startswith("U2") and r["lead"] in ("R100","R200"):
                self.assertEqual(r["flag"],"posterior_contour")
        self.assertFalse(readings)

    def test_scope_and_exception(self):
        rows = table("ports")
        self.assertEqual((len(rows),sum(int(r["n"]) for r in rows)),(14,1204))
        for r in rows:
            x,y,a,b,c,d = [float(r[k]) for k in ("x","y","A","B","C_A","C_B")]
            self.assertAlmostEqual(gap((a,b,c,d),x,y),float(r["gap"]),places=7)
            self.assertGreater(float(r["product_ratio"]),1.04)
            self.assertGreater(float(r["e_swap_A"]),43)
            if r["n"]=="120":
                self.assertGreater(float(r["min_gap_L2_fresh"]),.15)
                self.assertEqual(r["hits_L1_inherit"],"30" if r["trial"]=="U2_lying_back_arm_200" else "0")
                self.assertTrue(all(r[k]=="0" for k in ("hits_L1_fresh","hits_L2_fresh","hits_L2_inherit")))

    def test_transfer_no_target_leak(self):
        data = table("residuals")
        for r in data:
            r["ch"]=int(r["ch"])
            for k in ("Z","BEI","gain"):
                r[k]=float(r[k])
        a = transfer(data)
        for r in data:
            if r["trial"].startswith("U1_"):
                r["gain"] = 99.
                r["BEI"] *= 2
        b = transfer(data)
        for r,s in zip(a,b):
            if r["trial"].startswith("U1_"):
                self.assertEqual(r["lead_prediction"],s["lead_prediction"])
                self.assertEqual(r["ch_prediction"],s["ch_prediction"])

    def test_contact_folds(self):
        folds = [r for r in table("contact_test") if r["set"]=="05_LOO"]
        self.assertEqual(len(folds),6)
        for target in folds:
            train = [r for r in folds if r["trial"]!=target["trial"]]
            x,y = np.array([(float(q["CE"]),float(q["BEI"])) for q in train]).T
            line = np.polyfit(x,y,1)
            self.assertAlmostEqual(np.polyval(line,float(target["CE"])),float(target["prediction"]),places=7)
        for r in table("scores"):
            if r["method"] in ("CE","constant"):
                key = "error" if r["method"]=="CE" else "constant_error"
                errors = [float(q[key]) for q in table("contact_test") if q["set"]==r["group"]]
            else:
                errors = [float(q[r["method"]+"_error"]) for q in table("transfer")
                          if q["lead"].startswith(r["group"][-1])]
            self.assertEqual(len(errors),int(r["n"]))
            self.assertAlmostEqual(sum(abs(v) for v in errors)/len(errors),float(r["MAE"]),places=7)

    def test_report_and_links(self):
        for doc in ("README.md","RUN.md"):
            body = (HERE/doc).read_text(encoding="utf-8")
            for path in re.findall(r"\]\(([^)]+)\)",body):
                self.assertTrue((HERE/path).is_file(),path)
        lines = (HERE/"README.md").read_text(encoding="utf-8").splitlines()
        data = table("residuals")
        used = set()
        for line in lines:
            if not re.match(r"^\| (01[2-7]|У[12] (сидя|лёжа)) \|",line):
                continue
            fields = [v.strip() for v in line.strip("|").split("|")]
            if fields[0].startswith("У"):
                pose = "seated" if "сидя" in fields[0] else "lying"
                key = "U"+fields[0][1]+"_"+pose+"_back_arm_"+fields[3].split()[1]
            else:
                key = "U2_unspecified_"+fields[0]
            a,b = sorted((r for r in data if r["trial"]==key),key=lambda q:q["lead"]!="A")
            for row,k,i in ((a,"BEI",1),(a,"e",2),(b,"BEI",4),(b,"e",5)):
                shown = float(fields[i].replace("−","-").replace(",","."))
                self.assertAlmostEqual(float(row[k]),shown,delta=.00500001)
            used.add(key)
        self.assertEqual(len(used),14)

    def test_contacts_and_switch(self):
        g = index(table("geometry"),"subject","lead")
        self.assertNotIn(("U1","T3"),g)
        self.assertAlmostEqual(float(g["U2","T5"]["min_IV"]),12.988,places=3)
        for u in ("U1","U2"):
            for k in ("Ip_Vp","Im_Vm"):
                self.assertLess(abs(float(g[u,"A"][k])-100),.138)
        sw = table("switch")
        self.assertEqual(len(sw),12)
        self.assertLess(max(abs(float(r["d_BEI"])) for r in sw if r["connected_ch"]=="1"),.024)
        self.assertLess(max(abs(float(r["d_BEI"])) for r in sw if r["connected_ch"]=="2"),.257)


if __name__=="__main__":
    unittest.main()
