"""Queue and input checks without a MATLAB process, electrical estimates or private output."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import sys
import types
import accept3
import catalog3 as cat
import run_arms as runner
from recipes import densities,historical
from queue_ctl import read,write,encode,digest,validate_plan

INTEGRATED="--integrated" in sys.argv


def model():
    base=cat.leads()
    jobs,physical=cat.schedule(cat.tasks(base,cat.sessions(base)))
    fake=dict(root=".",kernel="a",contact_code="b",arm_code="c",boundary_code="d",driver="e",
              device="Scorpion",frequency=100000,nodes=10,files={})
    plan=dict(tasks=jobs,physical=physical,rho={m:densities(m) for m in cat.MODES},programs={},software={"matlab":"mock"})
    return plan,{q["id"]:fake for q in jobs}


def raw(info):
    q,=info["batches"]
    replies={}
    for c in q["cases"]:
        n=len(c["leads"])
        z=10.
        if not q["level"]:
            ref=next(x for x in historical() if x["subject"]==q["subject"])
            z=ref["base_ohm" if q["material"]=="soft" else "mix_all_ohm"]
        modes={}
        for name in cat.MODES:
            t=200*np.eye(2*n)
            for i in range(n):
                t[2*i,2*i+1]=t[2*i+1,2*i]=z+i-(.001 if name=="heart_down" else 0)
            j=np.zeros((n,11))
            j[:,7]=1.
            modes[name]=dict(T=t.tolist(),J=(j[0] if n==1 else j).tolist(),rho=densities(name),
               leads=c["leads"],qc=dict(system_relative_residual=1e-14,reciprocity_ohm=0.,
                                         factorizations=1,right_hand_sides=2*n))
        replies[c["id"]]=modes
    return dict(id=q["id"],version=info["version"],input_sha=digest(encode(info)),answers=replies)


def invoke(tmp,info,beat):
    write(tmp/"input.json",encode(info))
    data=raw(info)
    write(tmp/"response.json",encode(data))
    return data["input_sha"],""


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan,cls.inputs=model()
        cls.version=validate_plan(cls.plan)

    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d=Path(d.name)
        self.job=self.plan["tasks"][4]
        self.info=accept3.header(self.plan,[self.job],self.version,self.inputs)
        self.data=raw(self.info)

    def norm(self):
        return accept3.normalize(self.job,self.data,self.plan,self.version,digest(encode(self.info)))

    def test_inventory(self):
        p=self.plan
        self.assertEqual(len(p["tasks"]),244)
        self.assertEqual(len(p["physical"]),480)
        self.assertEqual(sum(2*len(q["cases"]) for q in p["tasks"]),3848)
        self.assertEqual({q["leads"][0] for q in p["physical"].values() if q["subject"]=="U1"},{"A","T4"})
        self.assertTrue(all(not q["hold"] and "shift" not in q["id"] and
                            not(q["subject"]=="U1" and "T3" in q["leads"]) for q in p["physical"].values()))
        self.assertEqual(sum(q["disputed_U2"] for q in p["physical"].values()),180)
        for job in p["tasks"]:
            for key in job["cases"]:
                q=p["physical"][key]
                self.assertEqual((q["subject"],q["shape"],q["material"]),
                                 (job["subject"],job["shape"],job["material"]))

    def test_control_chain(self):
        jobs=self.plan["tasks"]
        self.assertEqual([q["level"] for q in jobs[:4]],[0]*4)
        self.assertTrue(all(set(q["after"])>={t["id"] for t in jobs[:4]} for q in jobs[4:]))
        self.assertTrue(all(set(q["after"])>={t["id"] for t in jobs[:12]} for q in jobs[12:]))
        self.assertEqual(len({(q["level"],q["variant"],k) for q in jobs[4:] for k in q["cases"]}),1920)

    def test_contacts(self):
        groups=[q for q in self.plan["tasks"] if q["variant"]=="fresh" and q["material"]=="soft"]
        self.assertEqual((len(groups),sum(len(q["cases"]) for q in groups)),(26,194))
        self.assertRaises(ValueError,accept3.header,self.plan,groups,self.version,self.inputs)
        info=accept3.header(self.plan,groups,self.version,self.inputs,check_only=True)
        self.assertTrue(info["check_only"])

    def test_wrong_input(self):
        self.data["input_sha"]="0"*64
        self.assertRaises(ValueError,self.norm)

    def test_swap(self):
        value=next(iter(self.data["answers"].values()))
        value["heart_down"]["leads"]=["R200"]
        self.assertRaises(ValueError,self.norm)

    def test_part_order(self):
        val=self.norm()
        val["answers"][self.job["cases"][0]]["modes"]["base"]["J"][0][9]=1
        self.assertRaises(ValueError,accept3.validate,self.job,val,self.plan,self.version,prior=False)

    def test_missing(self):
        self.data["answers"].pop(self.job["cases"][0])
        self.assertRaises(ValueError,self.norm)

    def test_indefinite(self):
        val=self.norm()
        t=val["answers"][self.job["cases"][0]]["modes"]["base"]["T"]
        t[0][1]=t[1][0]=999
        self.assertRaises(ValueError,accept3.validate,self.job,val,self.plan,self.version,prior=False)

    def test_actual_reference(self):
        # The completed first series supplies this single read-only comparison.
        q=self.plan["physical"]["U1_A_reference_soft"]
        value=read(cat.first.RUNS/cat.ORIGIN/"U1_A/accepted.json")["payload"]
        value["J"][0].extend([0.,0.])
        accept3.compare_prior(q,dict(q,variant="fresh"),"base",value)
        value["J"][0][10]=.01
        self.assertRaises(AssertionError,accept3.compare_prior,q,dict(q,variant="fresh"),"base",value)

    def controls(self):
        records={}
        for q in self.plan["tasks"][4:12]:
            h=accept3.header(self.plan,[q],self.version,self.inputs)
            v=accept3.normalize(q,raw(h),self.plan,self.version,digest(encode(h)))
            entries=accept3.validate(q,v,self.plan,self.version,prior=False)
            for k,val in entries.items():records[q["level"],q["variant"],k]=val
        return records

    def test_baselines(self):
        records=self.controls()
        rows=accept3.control_rows(records,self.plan["physical"])
        self.assertEqual(len(rows),120)
        self.assertTrue(all(r["passed"] for r in rows))
        self.assertEqual(len({r["setup"] for r in rows}),16)

    def test_five_extra(self):
        records=self.controls()
        pair=records[2,"inherit","U2_T3_T4_reference_soft"]
        pair["Z_ohm"]=pair["Z_ohm"]+np.array([1.,0.])
        self.assertFalse(accept3.gate(self.d,records,self.plan["physical"]))

    def test_heart_drift(self):
        records=self.controls()
        records[2,"inherit","U1_A_R100_reference_soft"]["heart_step_mohm"][0]*=-1.
        self.assertFalse(accept3.gate(self.d,records,self.plan["physical"]))

    def test_nonfinite(self):
        v=self.norm()
        v["answers"][self.job["cases"][0]]["modes"]["base"]["J"][0][1]=float("nan")
        self.assertRaises(ValueError,accept3.validate,self.job,v,self.plan,self.version,prior=False)

    def test_raw_tamper(self):
        out=self.d/self.version
        folder=out/self.job["id"]
        tmp=folder/"try1"
        tmp.mkdir(parents=True)
        invoke(tmp,self.info,None)
        val=self.norm()
        row=dict(payload=val,id=self.job["id"],version=self.version,sha256=digest(encode(val)))
        write(folder/"accepted.json",encode(row))
        write(tmp/"checked.json",encode(row))
        self.data["answers"][self.job["cases"][0]]["base"]["T"][0][0]=8
        write(tmp/"response.json",encode(self.data),True)
        self.assertRaises(ValueError,accept3.committed,out,self.job,self.plan,self.inputs)

    def test_no_launch(self):
        with patch.object(runner,"PRIVATE",self.d),patch.object(runner,"RUNS",self.d):
            write(self.d/"STOP",b"")
            self.assertEqual(runner.autonomous(self.version),3)
            self.assertRaises(ValueError,runner.autonomous,"")
            self.assertRaises(FileNotFoundError,runner.check_supports,self.version,self.plan,self.inputs)

    def mockrun(self,fn):
        # Only the acceptance of the complete schedule is exercised. Analysis has its own test suite.
        if INTEGRATED:
            from analysis3 import results3 as scoring
        else:
            scoring=types.ModuleType("analysis3.results3")
            scoring.summarize=lambda out,records:dict(complete=True,accepted=len(records))
        with (patch.object(runner,"PRIVATE",self.d),patch.object(runner,"RUNS",self.d),patch.object(runner,"room",lambda _: ""),
              patch.object(runner,"check_supports",lambda *a:None),patch.object(runner,"programs",lambda:{}),
              patch.object(runner,"sha",lambda p:"mock"),patch.object(runner,"invoke",fn),
              patch.object(accept3,"compare_prior",lambda *args:None),
              patch.dict(sys.modules,{"analysis3.results3":scoring}),contextlib.redirect_stdout(io.StringIO())):
            return runner.run(self.plan,self.inputs)

    def test_bad_legacy(self):
        def altered(tmp,info,beat):
            h,_=invoke(tmp,info,beat)
            data=raw(info)
            m=next(iter(data["answers"].values()))["base"]["T"]
            m[1][0]=m[0][1]=0.
            write(tmp/"response.json",encode(data),True)
            return h,""
        self.assertEqual(self.mockrun(altered),2)
        out=self.d/self.version
        self.assertFalse(read(out/"summary.json")["complete"])
        self.assertFalse((out/self.plan["tasks"][4]["id"]).exists())

    @unittest.skipUnless("--full" in sys.argv or __import__("os").environ.get("ARM_FULL_TEST")=="1","use --full")
    def test_complete_recovery(self):
        self.assertEqual(self.mockrun(invoke),0)
        out=self.d/self.version
        summary=read(out/"summary.json")
        self.assertEqual(summary["analysis"]["accepted"],1920)
        if INTEGRATED:
            self.assertTrue((out/"analysis/result.md").is_file())
            self.assertEqual(summary["analysis"]["cases"],480)
            for name,stats in summary["analysis"]["files"].items():
                self.assertEqual(cat.sha(out/"analysis"/name),stats["sha256"])
        self.assertEqual(summary["accepted_fields"],3848)
        self.assertTrue(summary["complete"])
        self.assertEqual(self.mockrun(lambda *_:self.fail("cache recomputed")),0)
        self.assertEqual(read(out/"summary.json"),summary)


if __name__=="__main__":
    if "--full" in sys.argv:sys.argv.remove("--full")
    if INTEGRATED:sys.argv.remove("--integrated")
    unittest.main(verbosity=2)
