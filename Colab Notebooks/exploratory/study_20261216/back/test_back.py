"""Повторное чтение первичных отсчётов, независимые расчёты и сверка готовых файлов."""
import csv
from pathlib import Path
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from signals import (HERE,OUT,SUBJECTS,POSITIONS,read,sha,table,tag,np,source,iter_exports,
                     expected_records,matched,indexed,review_windows,FS,prepare_archive)
import paired_results as model
from reproduce import verify_inputs,counts
from PIL import Image
import fitz


def waveform(name):
    return np.genfromtxt(OUT/"curves"/(name+".csv"),delimiter=",",names=True)


def sheet(book,n):
    return ET.fromstring(book.read(f"xl/worksheets/sheet{n}.xml"))


def numeric_rows(book,n,first_col):
    for r in sheet(book,n).findall(".//{*}row"):
        if int(r.attrib["r"])<7:
            continue
        yield [float(c.find("{*}v").text) for c in r.findall("{*}c")
               if c.attrib["r"][0]>=first_col and c.find("{*}v") is not None]


class BackStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all=table(OUT/"registry.csv")
        cls.signals=table(OUT/"signals.csv")
        cls.paired=table(OUT/"paired.csv")
        cls.summary=indexed(cls.signals,lambda r:(r["trial"],int(r["channel"])))
        cls.ordered=sorted(cls.paired,key=lambda v:(v["subject"],int(v["mm"]),
                           ("seated","lying").index(v["posture"]),int(v["channel"])))

    def test_versions(self):
        verify_inputs()
        _,v=prepare_archive(False)
        self.assertEqual(len(v),25)
        self.assertEqual({tag(k):h for k,h in v.items()},{r["trial"]:r["txt_sha"] for r in self.all})
        self.assertEqual(read(OUT/"binary.json")["audit"]["matched_rows"],1719833)

    def test_deduplication(self):
        with self.assertRaises(ValueError):
            indexed(self.all+self.all[:1],lambda r:r["trial"])

    def test_coverage(self):
        self.assertEqual({r["trial"] for r in self.all},{tag(k) for k in expected_records()})
        self.assertEqual([sum(r[k] for r in counts()) for k in
            ("records","windows","pulse_accepted","insufficient","missing","linked_to_III")],
            [25,23,17,6,2,8])
        self.assertEqual(table(HERE/"counts.csv"),[{k:str(v) for k,v in r.items()} for r in counts()])
        self.assertEqual(len(self.paired),16)
        self.assertEqual(len(self.signals),46)
        self.assertEqual(len(list((OUT/"curves").glob("*.csv"))),40)

    def test_excluded_channels(self):
        self.assertFalse(matched(("U1","seated","bilateral",200)))
        self.assertFalse(matched(("U2","lying","back_arm",140)))
        self.assertEqual({r["trial"] for r in self.paired},{tag(k) for k in expected_records() if matched(k)})
        self.assertEqual({r["trial"] for r in self.all if not r["start_s"]},
                         {"U2_lying_bilateral_100","U2_seated_bilateral_60"})

    def test_original_samples(self):
        windows=review_windows()
        for k,x in iter_exports(source()):
            name=tag(k)
            bounds=windows[k][0]
            if not bounds:
                self.assertFalse((OUT/"curves"/(name+".csv")).exists())
                continue
            start,end=(int(v*FS) for v in bounds)
            q=waveform(name)
            self.assertEqual(len(q),8000)
            np.testing.assert_array_equal(q["source_s"],np.arange(start,end)/FS)
            np.testing.assert_array_equal(q["elapsed_s"],np.arange(8000)/FS)
            for i,f in enumerate(("counter","ecg1_mv","ecg2_mv","bei1_ohm","bei2_ohm")):
                np.testing.assert_array_equal(q[f],x[start:end,i])
            for i in [1,2]:
                r=self.summary[name,i]
                y=x[start:end,i+2]
                z=sum(sorted(y)[3999:4001])/2
                self.assertAlmostEqual(z,float(r["median_ohm"]),places=12)
                np.testing.assert_allclose(q[f"bei{i}_centred_mohm"],(y-z)*1000,atol=1e-10)
                shifts=[np.median(x[start+d:end+d,i+2])-z for d in (-1000,1000)]
                self.assertAlmostEqual(max(map(abs,shifts)),float(r["shift_abs_ohm"]),places=12)

    def test_cycles_and_phase(self):
        records=table(OUT/"cycles.csv")
        for r in self.signals:
            if r["channel"]!="1":continue
            t=r["trial"]
            q=waveform(t)
            n=int(r["common"])
            accepted=[c for c in records if c["trial"]==t and c["common"]=="1"]
            self.assertEqual(len(accepted),n)
            self.assertEqual(r["pulse"]=="candidate",n>=5)
            if n<5:
                self.assertFalse((OUT/"curves"/(t+"_phase.csv")).exists())
                for i in (1,2):
                    self.assertEqual(self.summary[t,i]["median_ptp_mohm"],"")
                continue
            wave=waveform(t+"_phase")
            self.assertEqual(len(wave),201)
            for i in (1,2):
                v=q[f"bei{i}_pulse_mohm"]
                curves=[]
                for c in accepted:
                    a,b=[round(1000*(float(c[k])-float(r["start_s"]))) for k in ("start_s","end_s")]
                    curves.append(v[a:b+1])
                p=np.quantile([max(x)-min(x) for x in curves],[.25,.5,.75])
                np.testing.assert_allclose(p,[float(self.summary[t,i][field]) for field in
                    ("q25_mohm","median_ptp_mohm","q75_mohm")],atol=1e-9,rtol=0)
                for name in ("p25","median","p75"):
                    self.assertEqual(wave[f"bei{i}_{name}_mohm"][0],0)
                self.assertTrue((wave[f"bei{i}_p25_mohm"]<=wave[f"bei{i}_median_mohm"]).all())

    def test_failure_retained(self):
        r=self.summary["U2_lying_back_arm_100",1]
        self.assertEqual((r["common"],r["channel_pass"],r["timing_pass"]),("3","3","8"))
        self.assertIn("bei1_low_pulse_consistency",r["flags"])
        self.assertTrue(all(not v["median_ptp_mohm"] for v in self.signals if v["mm"]=="60"))
        self.assertEqual(sum(r["lead"]!="A" and float(r["filter_change_pct"] or 0)>20
                             for r in self.paired),3)

    def test_models(self):
        plan=read(model.RUN/"plan.json")
        self.assertEqual(sha(model.RUN/"plan.json"),model.VER)
        self.assertEqual((plan["device"],plan["frequency"]),("Scorpion",100000))
        for k,h in read(OUT/"model.json")["accepted"].items():
            self.assertEqual(sha(model.RUN/k/"accepted.json"),h)
        states={}
        for r in table(OUT/"levels.csv"):
            states[r["setup"],r["lead"],r["level"],r["method"]]=r
        self.assertEqual(len(states),24)
        for r in self.paired:
            self.assertEqual(r["lead"],"R"+r["mm"] if r["channel"]=="1" else "A")
            self.assertEqual(r["flag"],"posterior_contour")
            self.assertEqual(r["disputed_U2"],str(int(r["subject"]=="U2")))
            a,b,c=[float(states[r["setup"],r["lead"],str(l),m]["z_ohm"]) for l,m in model.STATES]
            self.assertAlmostEqual(c-a,float(r["mesh_ohm"])+float(r["remap_ohm"]),places=11)
            self.assertAlmostEqual(b-a,float(r["mesh_ohm"]),places=11)
            z=float(r["median_ohm"])
            self.assertAlmostEqual(c-z,float(r["residual_ohm"]),places=11)
            self.assertAlmostEqual(100*(c/z-1),float(r["relative_pct"]),places=10)
            self.assertAlmostEqual(sum(float(r[k]) for k in ("J_arm_ohm","J_joint_ohm","J_other_soft_ohm")),
                                   float(r["J_soft_ohm"]),places=10)
            self.assertLess(abs(float(r["heart_step_mohm"])/float(r["J_heart_ohm"])+1),.001)

    def test_refuse_mislabelling(self):
        for unit in [{"pair":"bilateral"},{"mm":"140"},{"lead":"A","channel":"1"}]:
            with self.assertRaises(ValueError):
                model.attach([dict(self.paired[0],**unit)],{})

    def test_conclusions(self):
        pairs={(r["subject"],r["posture"],int(r["mm"])):r for r in self.paired if r["lead"]!="A"}
        self.assertEqual(sum(float(pairs[s,p,200]["median_ptp_mohm"])>float(pairs[s,p,100]["median_ptp_mohm"])
                         for s in SUBJECTS for p in POSITIONS if pairs[s,p,100]["median_ptp_mohm"]),3)
        for s,ratio in zip(SUBJECTS,[3.10,3.36]):
            x=[float(pairs[s,"seated",k]["J_heart_ohm"]) for k in (100,200)]
            self.assertAlmostEqual(x[1]/x[0],ratio,places=2)
        self.assertTrue(all(abs(float(r["residual_ohm"]))>float(r["grid_max_ohm"]) and
                            abs(float(r["residual_ohm"]))>float(r["shift_abs_ohm"]) for r in self.paired))

    def test_figures(self):
        f=read(OUT/"figures.json")
        self.assertEqual(f["pdf_sha"],sha(OUT/"back_19_11.pdf"))
        self.assertEqual(len(list((OUT/"figures").glob("*.png"))),12)
        with fitz.open(OUT/"back_19_11.pdf") as pdf:
            self.assertEqual(len(pdf),12)
            for info,page in zip(f["images"],pdf,strict=True):
                name=OUT/"figures"/info["figure"]
                self.assertEqual(info["sha256"],sha(name))
                with Image.open(name) as img:
                    self.assertEqual(img.size,(2400,1350))
                    img.verify()
                self.assertAlmostEqual(page.rect.width/page.rect.height,16/9)
                self.assertIn("100 кГц",page.get_text())
                self.assertNotIn("�",page.get_text())
            for r in self.paired:
                pretty=lambda x,d:f"{float(x):.{d}f}".replace(".",",")
                if r["channel"]=="1":
                    self.assertIn(pretty(r["median_ohm"],3),pdf[int(r["posture"]=="lying")].get_text())
                for field in ("median_ohm","z_ohm"):
                    self.assertIn(pretty(r[field],2),pdf[6].get_text())

    def test_excel(self):
        with ZipFile(OUT/"back_19_11.xlsx") as book:
            self.assertIsNone(book.testzip())
            self.assertEqual(len(ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")),6)
            for i in range(1,7):
                self.assertNotIn(b't="e"',book.read(f"xl/worksheets/sheet{i}.xml"))
            first=sheet(book,1)
            for i,row in enumerate(self.ordered,7):
                for col,field,factor in [("F","median_ohm",1),("G","z_ohm",1),("H","residual_ohm",1),
                                         ("I","relative_pct",.01),("L","median_ptp_mohm",1)]:
                    item=first.find(f".//{{*}}c[@r='{col}{i}']")
                    if not row[field]:
                        self.assertTrue(item is None or item.find("{*}v") is None)
                    else:
                        self.assertAlmostEqual(float(item.find("{*}v").text),float(row[field])*factor,places=9)
                self.assertIn("MEDIAN",first.find(f".//{{*}}c[@r='F{i}']/{{*}}f").text)
            matrix=np.asarray(list(numeric_rows(book,5,"B")))
            self.assertEqual(matrix.shape,(8000,17))
            np.testing.assert_array_equal(matrix[:,0],np.arange(8000)/1000)
            for j,r in enumerate(self.ordered,1):
                expected=waveform(r["trial"])["bei"+r["channel"]+"_ohm"]
                np.testing.assert_allclose(matrix[:,j],expected,atol=1e-12,rtol=0)
            profiles=np.asarray(list(numeric_rows(book,6,"B")))
            self.assertEqual(profiles.shape,(201,15))
            for j,r in enumerate([a for a in self.ordered if a["pulse"]=="candidate"],1):
                expected=waveform(r["trial"]+"_phase")["bei"+r["channel"]+"_median_mohm"]
                np.testing.assert_allclose(profiles[:,j],expected,atol=1e-10,rtol=0)


if __name__=="__main__":
    unittest.main()
