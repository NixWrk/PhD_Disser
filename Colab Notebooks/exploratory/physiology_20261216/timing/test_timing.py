"""Математика, отказы, проверка измерений по сохранённым независимым представлениям."""
import unittest
from recordings import HERE,OUT,V,table,read,sha,filter_bei
import numpy as np
from measure import metrics,phase,delta,leave_one_out,one_match,repeat,timing
from precision import TEST,paired_stats,verify_inputs
from additional import summarize


class Analytic(unittest.TestCase):
    def test_scale_and_polarity(self):
        s = metrics(np.array([1.,-2.,7.,2.]))
        self.assertEqual((s["tmin_ms"],s["tmax_ms"],s["ptp_mohm"],s["min_mohm"]),(1,2,9,-3))
        self.assertEqual(metrics(np.array([7.,3.,1.]))["edge"],1)
        for invalid in ([1.,1.],[2.,np.nan,3.]):
            with self.assertRaises(ValueError):
                metrics(np.array(invalid))

    def test_filter(self):
        t = np.arange(60000)/1000
        y = 30+.01*np.cos(4*np.pi*t)
        for source in (False,True):
            z = filter_bei(y,1000,"main",source)
            self.assertAlmostEqual(np.ptp(z[25000:30000]),20.,delta=.01)
            self.assertEqual(np.argmax(z[29750:30250]),250)
        # Проверяем цифровую обработку в центре длинного сигнала. Аппаратной задержки в тесте нет.
        y[30000:30400] = np.nan
        self.assertTrue(np.isnan(filter_bei(y,1000,"main",True)[29500:30600]).all())

    def test_phase_sign_and_scale(self):
        z = np.arange(5000)*.02
        w = phase(z,[(0,1000),(1100,1900)])
        np.testing.assert_allclose(delta(w,14,23),[1.8,1.44])
        np.testing.assert_allclose(delta(-w+35,14,23),[-1.8,-1.44])
        with self.assertRaises(ValueError):
            delta(w,23,14)

    def test_missing_reference(self):
        self.assertIsNone(one_match(50,np.array([],int)))
        self.assertIsNone(one_match(50,np.array([48,52])))
        self.assertEqual(one_match(50,np.array([130])),130)
        self.assertIsNone(one_match(50,np.array([131])))
        row = dict(bounds=(100,1500),ref=np.array([100,800,1500]),pairs=[(100,1500)])
        with self.assertRaises(ValueError):
            timing(row,[])

    def test_repeat(self):
        np.testing.assert_allclose(leave_one_out(np.array([1,2,3,4,50])),[3.5,3.5,3,2.5,2.5])
        x = np.arange(10)[None,:]+np.arange(5)[:,None]
        r,e = repeat(x)
        np.testing.assert_allclose(r,1.)
        np.testing.assert_allclose(e,0.)

    def test_400_hz(self):
        y = np.tile(np.cos(2*np.pi*np.arange(400)/400),6)
        results = []
        summarize({},y,[(400*i,400*(i+1)) for i in range(5)],400,results,[])
        self.assertEqual(results[0]["tmin_ms_med"],500)

    def test_two_channels(self):
        e = np.zeros((2,10,5))
        e[0,0,0] = 1.
        e[1,2,1] = 1.01
        self.assertEqual(paired_stats(e)["within_1"],49)
        self.assertEqual(paired_stats(e)["cycles_all_1"],4)
        with self.assertRaises(ValueError):
            paired_stats(e[:1])
        e[1,2,1] = np.nan
        with self.assertRaises(ValueError):
            paired_stats(e)


class Local(unittest.TestCase):
    def test_revision(self):
        a = verify_inputs()
        self.assertEqual(a["dependencies"][V.name],sha(V))
        for name in ("recordings.py","measure.py"):
            self.assertEqual(a["dependencies"][name],sha(HERE/name))
        extra = read(OUT/"extra_audit.json")
        self.assertEqual(extra["code"],sha(HERE/"additional.py"))
        for k,v in extra["results"].items():
            self.assertEqual(sha((OUT if k=="extra_cycles.csv" else HERE)/k),v)
        self.assertEqual(a["nov"]["report"]["matched_rows"],1719833)
        self.assertEqual(sum(r["n"] for r in a["oct"]["files"].values()),458897)

    def test_selection(self):
        cov = table(HERE/"coverage.csv")
        self.assertEqual(len(cov),31)
        for day,n,m,e,f in [("05.10",6,79,85,85),("19.11",17,131,153,146)]:
            v = [r for r in cov if r["day"]==day and r["status"]=="descriptive"]
            self.assertEqual(len(v),n)
            for name,total in (("used",m),("markers",e),("second_n",f),("notch50_n",e)):
                self.assertEqual(sum(int(r[name]) for r in v),total)
            self.assertTrue(all(int(r["abs_notch_max_ms"])==0 for r in v))
            self.assertTrue(all(int(r["positive"]) in (0,int(r["markers"])) for r in v))
        extras = table(HERE/"extra_coverage.csv")
        self.assertEqual(len(extras),12)
        self.assertEqual(sum(int(r["used"]) for r in extras if r["status"]=="descriptive"),82)
        self.assertEqual(sum(int(r["n"]) for r in table(HERE/"extra.csv") if r["mode"]=="single_only"),40)

    def test_all_beats(self):
        cycles = table(OUT/"cycles.csv")
        counts = table(HERE/"tolerance.csv")
        steps = [(int(r["start"]),int(r["stop"])) for r in table(V)]
        self.assertEqual(len(cycles),420)
        self.assertEqual(len(counts),23)
        edge = 0
        for r in counts:
            with np.load(OUT/(r["trial"]+".npz")) as w:
                errors = []
                spans = []
                for i in (1,2):
                    src = [b for b in cycles if b["trial"]==r["trial"] and int(b["bei"])==i]
                    spans.append([(int(b["start"]),int(b["stop"])) for b in src])
                    self.assertEqual(len(src),int(r["n"]))
                    times = w["ms"]
                    phase_matrix = w[f"phase{i}"]
                    for b,z,p in zip(src,w[f"bei{i}"],phase_matrix,strict=True):
                        self.assertEqual(z[times==0][0],0.)
                        self.assertEqual(np.argmin(z[times>=0]),int(b["tmin_ms"]))
                        self.assertAlmostEqual(np.min(z[times>=0]),float(b["min_mohm"]),places=5)
                        self.assertAlmostEqual(float(b["max_mohm"])-float(b["min_mohm"]),float(b["ptp_mohm"]),places=5)
                        self.assertGreater(int(b["tmin_ms"]),0)
                        self.assertLess(int(b["tmin_ms"]),int(b["rr_ms"]))
                        edge += int(b["edge"])
                        self.assertEqual(p[0],0.)
                    # Независимый расчёт по матрицам кривых, без чтения таблицы приращений.
                    mat = np.array([phase_matrix[:,2*end]-phase_matrix[:,2*start] for start,end in steps])
                    errors.append(np.array([abs(mat[:,j]-np.median(np.delete(mat,j,axis=1),axis=1))
                                            for j in range(len(src))]))
                self.assertEqual(spans[0],spans[1])
                for k in TEST:
                    joint = (errors[0]<=k)&(errors[1]<=k)
                    self.assertEqual(int(r["within_"+str(k)]),int(joint.sum()))
                    self.assertEqual(int(r["cycles_all_"+str(k)]),int(joint.all(axis=1).sum()))
        self.assertEqual(edge,23)

    def test_paired(self):
        raw = table(OUT/"cycles.csv")
        for r in table(HERE/"paired.csv"):
            a,b = [[int(v["tmin_ms"]) for v in raw if v["trial"]==r["trial"] and v["bei"]==ch]
                   for ch in ("1","2")]
            self.assertEqual(float(np.median(np.subtract(b,a))),float(r["dtmin_ms_med"]))
        bands = table(OUT/"paired_bands.csv")
        for key,bounds in [("100",(16.,66.5)),("200",(52.,56.))]:
            seq = [r for r in bands if r["trial"]=="U1_lying_back_arm_"+key]
            self.assertEqual(len(seq),4)
            self.assertTrue(all(v["negative"]==v["n"] for v in seq))
            med = [-float(v["dtmin_ms_med"]) for v in seq]
            self.assertEqual((min(med),max(med)),bounds)

    def test_output(self):
        import fitz
        from PIL import Image
        sheets = read(OUT/"sheets.json")
        self.assertEqual(sheets["code"],sha(HERE/"charts.py"))
        self.assertEqual(len(sheets["files"]),25)
        for name,digest in sheets["files"].items():
            if name.endswith(".png"):
                path = OUT/"figures"/name
                with Image.open(path) as img:
                    self.assertEqual(img.size,(2400,1350))
                    img.verify()
            else:
                path = OUT/name
            self.assertEqual(sha(path),digest)
        with fitz.open(OUT/"timing.pdf") as pdf:
            self.assertEqual(len(pdf),24)
            for i,page in enumerate(pdf):
                self.assertEqual(page.rect.width/page.rect.height,16/9)
                self.assertIn("мОм",page.get_text())
                if i<23:
                    self.assertIn("Время от метки",page.get_text())
                for word in page.get_text("words"):
                    self.assertTrue(page.rect.contains(fitz.Rect(word[:4])),f"page {i+1}: {word[4]}")
        self.assertEqual(len(table(HERE/"evidence.csv")),2)
        self.assertFalse(any(f.suffix.lower() in (".pdf",".png",".npz",".mat") for f in HERE.iterdir()))


if __name__=="__main__":
    unittest.main()
