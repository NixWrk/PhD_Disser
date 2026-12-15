"""No field calculations. Fault injection is confined to temporary directories."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from queue_ctl import lock,read,write,encode,execute,digest,supervised,validate_plan
from experiment import tasks,properties,MODES,PARTS,STEP
from batch import contrast,design,HERE,validate,frozen_controls,replay,protocol,report
from shoulders import check_column
from unattended import run


class Cases(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.plan={"tasks":[{"id":"a"},{"id":"b","after":["a"]},{"id":"c"}]}
        self.n=0

    def work(self,t,tmp,beat):
        self.n+=1
        beat()
        return [t["id"]]

    def accept(self,t,data):self.assertEqual(data,[t["id"]])

    def start(self,work=None,**kw):
        return execute(self.root,self.plan,work or self.work,self.accept,**kw)

    def test_lock(self):
        with lock(self.root):
            with self.assertRaises(OSError):self.start()

    def test_dependencies(self):
        self.plan["tasks"][0]["after"]=["b"]
        with self.assertRaises(ValueError):self.start()

    def test_order_and_exclusions(self):
        self.plan["tasks"][0]["hold"]="cut"
        self.assertEqual(self.start()[1],dict(a="excluded",b="blocked",c="ok"))
        self.assertEqual(self.n,1)

    def test_bad_output(self):
        def task(t,tmp,beat):
            return [] if t["id"]=="a" else self.work(t,tmp,beat)
        self.assertEqual(self.start(task)[1],dict(a="rejected",b="blocked",c="ok"))
        self.assertEqual(self.start()[1]["a"],"rejected")
        self.assertEqual(self.n,1)

    def test_timeout_limit(self):
        def task(t,tmp,beat):
            if t["id"]=="a":
                self.n+=1
                raise TimeoutError
            return self.work(t,tmp,beat)
        self.assertEqual(self.start(task)[1],dict(a="failed",b="blocked",c="ok"))
        self.assertEqual(self.start()[1]["a"],"failed")
        self.assertEqual(self.n,3)

    def test_single_timeout(self):
        def task(t,tmp,beat):
            if t["id"]=="a" and tmp.name=="try1":raise TimeoutError
            return self.work(t,tmp,beat)
        out,state=self.start(task)
        self.assertEqual(state["b"],"ok")
        self.assertTrue((out/"a/try2").exists())

    def test_interrupted_write(self):
        def task(t,tmp,beat):
            (tmp/"response.pending").write_text("unfinished")
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):self.start(task)
        out,result=self.start()
        self.assertTrue((out/"a/try2/checked.json").is_file())
        self.assertTrue(all(v=="ok" for v in result.values()))

    def test_interrupted_after_check(self):
        def interrupted(path,*p,**kwargs):
            if path.name=="accepted.json":raise KeyboardInterrupt
            write(path,*p,**kwargs)
        with patch("queue_ctl.write",interrupted):
            with self.assertRaises(KeyboardInterrupt):self.start()
        self.assertEqual(self.start()[1]["a"],"ok")
        self.assertEqual(self.n,3)

    def test_cache(self):
        self.start(select={"a"})
        out,_=self.start()
        self.start()
        self.assertEqual(self.n,3)
        f=out/"a/accepted.json"
        value=read(f)
        value["payload"]=["b"]
        write(f,encode(value),True)
        self.assertEqual(self.start()[1],dict(a="invalid",b="blocked",c="ok"))
        self.assertEqual(self.n,3)

    def test_wrong_version(self):
        a,_=self.start()
        self.plan["profile"]="changed"
        b,_=self.start()
        self.assertNotEqual(a,b)
        self.assertEqual(self.n,6)

    def test_resource_limit(self):
        self.assertEqual(self.start(resource=lambda _:"memory",wait_s=0)[1]["a"],"paused")
        self.assertEqual(self.n,0)
        self.assertEqual(self.start()[1]["a"],"ok")

    def test_stop(self):
        (self.root/"STOP").touch()
        self.assertEqual(self.start()[1]["a"],"paused")
        self.assertEqual(self.n,0)

    def test_process_timeout(self):
        cmd=[sys.executable,"-c","import time; time.sleep(20)"]
        beats=[]
        with self.assertRaises(TimeoutError):
            supervised(cmd,self.root,dict(os.environ),.4,lambda:beats.append(1),.05)
        self.assertTrue(beats)
        self.assertEqual(supervised([sys.executable,"-c","pass"],self.root,dict(os.environ),10,lambda:None),0)

    def test_guard(self):
        for seq,total in [([3,0],2),([2],1),([124,124,124],3)]:
            copyseq=iter(seq)
            calls=[]
            def fake(*p):
                calls.append(p[0])
                return next(copyseq)
            self.assertEqual(run("replay",None,spawn=fake,sleep=lambda _:None,base=self.root),seq[-1])
            self.assertEqual(len(calls),total)
        with self.assertRaises(ValueError):run("base",None,base=self.root)

    def test_bad_subset(self):
        with self.assertRaises(ValueError):self.start(select={"b"})

    def test_cut(self):
        m=np.ones((20,20,6),dtype=bool)
        m[0]=False
        q=check_column(m,np.ones(3),np.array([10,10,3.2]))
        self.assertEqual(q["through"],q["columns"])
        m[10,10,-1]=False
        r=check_column(m,np.ones(3),np.array([10,10,3.2]))
        self.assertLess(r["through"],r["columns"])

    def test_design(self):
        self.assertEqual(design(),(HERE/"design.csv").read_bytes())
        for stage,n,count in [("pilot",4,3),("base",40,31),("factors",184,151)]:
            rows=tasks(stage)
            self.assertEqual(len(rows),n)
            self.assertEqual(sum(not r["hold"] for r in rows),count)
            validate_plan(dict(tasks=rows))
            for r in rows:
                self.assertEqual(bool(r["hold"]),r["subject"]=="U1" and "T3" in r["leads"])
                self.assertEqual(bool(r["flag"]),r["subject"]=="U2" and any(l.startswith("R") for l in r["leads"]))
                self.assertFalse({"R100","R200"}<=set(r["leads"]))

    def test_modes(self):
        base=np.array(properties("base"))
        for mode,sign in MODES.items():
            np.testing.assert_allclose(np.log(np.array(properties(mode))/base),
                                       [STEP*sign.get(k,0) for k in range(9)],atol=1.e-14)
        z=dict(base=10.,both=10.14,arm_up=10.02,arm_down=9.98,heart_down=10.1)
        self.assertAlmostEqual(contrast(z,None,"both"),20.)
        self.assertAlmostEqual(contrast(z,[10.,5.,5.],"central"),0.)

    def test_reject_qc(self):
        q=tasks("replay")[0]
        old=frozen_controls()
        v=dict(T=np.eye(4).tolist(),J=np.zeros((2,9)).tolist(),subject=q["subject"],level=q["level"],
               mode="base",leads=q["leads"],rho=properties("base"),qc=dict(system_relative_residual=0,
               reciprocity_ohm=0,factorizations=1,right_hand_sides=4))
        sample=dict(q,control=False)
        validate(sample,v,old)
        for key,bad in [("J",[[]]),("subject","U2"),("T",np.full((4,4),np.nan)),("leads",["T4","A"])]:
            with self.assertRaises(ValueError):validate(sample,dict(v,**{key:bad}),old)
        with self.assertRaises(ValueError):
            validate(sample,dict(v,qc=dict(v["qc"],system_relative_residual=1.e-7)),old)
        with self.assertRaises(AssertionError):validate(q,v,old)

    def test_full_dry_matrix(self):
        plan=dict(tasks=tasks("factors"),kind="test")
        old=frozen_controls()
        def dummy(q,tmp,beat):
            n=len(q["leads"])
            t=np.eye(2*n)
            j=np.zeros((n,9))
            if q["control"]:
                for i,col in enumerate(("arm","tepc")):
                    row=old[q["subject"],q["leads"][1][1:],0,col]
                    for k,name in [(2*i,"Z"),(2-2*i,"Z_cross")]:
                        t[2*i+1,k]=t[k,2*i+1]=float(row[name])
                    j[i]=[float(row[k]) for k in PARTS]
            self.n+=1
            return dict(subject=q["subject"],leads=q["leads"],level=0,mode=q["mode"],rho=properties(q["mode"]),
                        T=t.tolist(),J=j.tolist(),qc=dict(system_relative_residual=0,reciprocity_ohm=0,
                        factorizations=1,right_hand_sides=2*n))
        for stage in ("pilot","base","factors","factors"):
            out,state=execute(self.root,plan,dummy,lambda q,v:validate(q,v,old),
                              select={r["id"] for r in tasks(stage)})
            self.assertEqual(report(out,state,plan,stage),0)
        self.assertEqual(self.n,151)
        self.assertEqual(read(out/"factors_summary.json")["counts"],dict(ok=151,excluded=33))


if __name__=="__main__":unittest.main()
