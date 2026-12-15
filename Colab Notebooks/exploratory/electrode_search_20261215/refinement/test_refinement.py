"""Synthetic tests only. Never invoke MATLAB or use a solver as a fixture."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from check_first import (base,first,compare_csv,recover,reconstruct,write,encode,digest,require)
from contrasts import design,selected,comparison,compare,finish
import series_two as two
from queue_ctl import validate_plan,read


def synthetic(q,x):
    n=len(q["leads"])
    t=np.eye(2*n)*100
    for i in range(n):
        t[2*i,2*i+1]=t[2*i+1,2*i]=x+i
    return dict(subject=q["subject"],leads=q["leads"],mode=q["mode"],level=q["level"],
                T=t.tolist(),J=np.ones((n,9)).tolist(),rho=base.properties(q["mode"]),
                qc=dict(system_relative_residual=0.,reciprocity_ohm=0.,factorizations=1,right_hand_sides=2*n))


def cases(delta=0):
    extra=dict(heart_down=-.002,arm_up=.003,both=.0015,arm_down=-.003)
    return {q["id"]:synthetic(q,1+delta+extra.get(q["mode"],0)) for q in selected()}


class Suite(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d=Path(temp.name)

    def test_subset(self):
        jobs=design()
        self.assertEqual(len(jobs),268)
        self.assertEqual(len(validate_plan(dict(tasks=jobs))),64)
        self.assertEqual(sum(q["mode"]=="base" for q in jobs),44)
        cases0={i["id"] for i in base.tasks("factors") if not i["hold"]}
        self.assertTrue(all(q["source"] in cases0 for q in jobs))
        self.assertTrue(all(not q["control"] and not q["hold"] for q in jobs))
        self.assertTrue(all("U1_T4_R100_L2_fresh" in q["after"] for q in jobs[4:]))
        self.assertTrue(all((q["flag"]=="posterior_contour")==
                            (q["subject"]=="U2" and any(k.startswith("R") for k in q["leads"])) for q in jobs))

    def test_balance(self):
        lookup={(q["subject"],tuple(q["leads"]),q["mode"]) for q in selected()}
        for s,leads,m in lookup:
            if "T3" in leads:
                self.assertEqual(s,"U2")
                self.assertIn((s,tuple("T4" if i=="T3" else i for i in leads),m),lookup)

    def test_contrasts(self):
        fields,changes=reconstruct(selected(),cases())
        self.assertEqual(len(fields),118)
        self.assertEqual(len(changes),98)
        self.assertAlmostEqual(changes["U2","T3+R200","R200","both"]["value_mohm"],.5)
        self.assertAlmostEqual(changes["U1","A","A","heart_down"]["value_mohm"],-2)

    def test_central(self):
        jobs=[q for q in base.tasks("factors") if q["id"].startswith("U2_A") and q["leads"]==["A"]]
        values=cases()
        values["U2_A_arm_down"]=synthetic(next(q for q in jobs if q["mode"]=="arm_down"),.997)
        _,delta=reconstruct(jobs,values)
        self.assertAlmostEqual(delta["U2","A","A","central"]["value_mohm"],0)

    def test_cancelled(self):
        self.assertEqual(comparison("J_ohm",4,8,4)["unresolved"],1)
        self.assertEqual(comparison("delta_mohm",1,-.01,1)["unresolved"],1)
        self.assertEqual(comparison("delta_mohm",0,0,0)["unresolved"],1)
        self.assertEqual(comparison("delta_mohm",-1,-1.1,-.95)["unresolved"],0)

    def test_base_thresholds(self):
        masked=comparison("Z_ohm",100,102,100.1)
        self.assertEqual((masked["total_pass"],masked["mesh_pass"],masked["remap_pass"],masked["limit_pass"]),(1,0,0,0))
        self.assertEqual(comparison("Z_ohm",100.6,100.3,100)["limit_pass"],0)
        self.assertEqual(comparison("Z_ohm",100.6,100.3,100)["one_percent_pass"],1)
        self.assertEqual(comparison("Z_ohm",.12,.11,.1)["one_percent_pass"],0)
        self.assertRaises(ValueError,comparison,"J_ohm",1,np.nan,1)

    def test_closure(self):
        table=compare(cases(),{(l,v):cases(.1*l+(.03 if v=="fresh" else 0))
                              for l in (1,2) for v in ("inherit","fresh")})
        self.assertEqual(len(table),2*(118+98+180))
        row=next(r for r in table if r["metric"]=="Z_ohm" and r["level"]==2)
        for k,x in [("mesh",.07),("remap",.03),("total",.1)]:self.assertAlmostEqual(row[k],x)

    def test_missing_results(self):
        tasks=design()
        states={q["id"]:"blocked" for q in tasks}
        states[tasks[0]["id"]]="rejected"
        self.assertEqual(finish(self.d,states,dict(tasks=tasks),{},{}),2)
        self.assertFalse(read(self.d/"summary.json")["complete"])
        self.assertFalse((self.d/"comparison.csv").exists())

    def test_final_tables(self):
        tasks=design()
        vals=cases()
        answers={q["id"]:vals[q["source"]] for q in tasks}
        self.assertEqual(finish(self.d,dict.fromkeys(answers,"ok"),dict(tasks=tasks),vals,answers),0)
        self.assertTrue(read(self.d/"summary.json")["complete"])
        self.assertTrue((self.d/"comparison.csv").exists())

    def test_raw(self):
        q=design()[0]
        tmp=self.d/"try1"
        tmp.mkdir()
        v=synthetic(q,1)
        info=dict(id=q["id"],rho=v["rho"])
        write(tmp/"input.json",encode(info))
        v["input_sha"]=digest(encode(info))
        row=dict(id=q["id"],payload=v,sha256=digest(encode(v)),version="example")
        write(tmp/"checked.json",encode(row))
        write(self.d/"accepted.json",encode(row))
        raw=dict(id=q["id"],**{k:v[k] for k in ("input_sha","qc","T","J")})
        write(tmp/"response.json",encode(raw))
        args=q,self.d,info,"example",{}
        self.assertEqual(recover(*args),v)
        self.assertRaises(ValueError,recover,q,self.d,info,"other",{})
        raw["J"][0][2]=5
        write(tmp/"response.json",encode(raw),True)
        self.assertRaises(ValueError,recover,*args)

    def test_csv_errors(self):
        f=self.d/"table.csv"
        good={("A",):dict(id="A",x=.5),("B",):dict(id="B",x=1.)}
        write(f,first.table(list(good.values())))
        compare_csv(f,good,("id",))
        for end in ("A,.5","B,nan","B,0.9","C,1"):
            write(f,("id,x\nA,.5\n"+end+"\n").encode(),True)
            self.assertRaises(ValueError,compare_csv,f,good,("id",))

    def test_no_launch(self):
        with patch.object(two,"PRIVATE",self.d),patch.object(two,"RUNS",self.d):
            self.assertRaises(ValueError,two.unattended,"123")
            self.assertRaises(FileNotFoundError,two.check_supports,"0"*64)
            write(self.d/"STOP",b"stop")
            self.assertEqual(two.unattended("a"*64),3)


if __name__=="__main__":
    unittest.main()
