"""Queue and failure tests with two simulated calculations, no MATLAB."""
import tempfile
import threading
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import dual4 as d
from solve4 import q


def tasks():
    a,b = [dict(id="pair_b07_L"+str(i),level=i,names=["v"+str(j) for j in range(80)],
                case="pair", after=[] if i==1 else ["pair_b07_L1"]) for i in [1,2]]
    return a,b


class TestPair(unittest.TestCase):
    def test_select(self):
        a,b = tasks()
        self.assertTrue(d.match(a,b))
        for bad in [dict(case="other"),dict(after=[]),dict(level=1),dict(names=b["names"][:-1]),
                    dict(id="other_b07_L2")]:
            self.assertFalse(d.match(a,{**b,**bad}))
        a["names"][0]=b["names"][0]=d.STATES[0]
        self.assertFalse(d.match(a,b))

    def test_gain(self):
        self.assertTrue(d.faster([.9],23))
        for history,gb in [([],26),([1],24),([.8],18),([.8,1.1,1.2],23)]:
            self.assertFalse(d.faster(history,gb))

    def simulate(self,free=32,fail=None):
        a,b=tasks()
        study=object.__new__(d.Dual)
        study.plan=dict(tasks=[a,b])
        study.version=q.validate_plan(study.plan)
        study.controls={"pair":[200]*6}
        study.pairs={a["id"]:b}
        study.ratios=[]
        study.enabled=True
        study.sample=study.pending=None
        study.driver="test"
        study.request=lambda j:j
        study.event=lambda *args,**kw:None
        barrier=threading.Barrier(2,timeout=4)
        checks=[]
        starts=[]
        def fake(_,j,tmp,tick):
            starts.append(j["id"])
            if free>30:
                barrier.wait()
            if j["level"]==2 and fail:
                raise fail("bad")
            q.write(tmp/"input.json",q.encode(j))
            q.write(tmp/"response.json",q.encode([j["level"]]))
            tick()
            return dict(sha=d.sha(tmp/"response.json"),elapsed=42,files={},attempt=tmp.name)
        def accept(j,p):
            if j["level"]==2:
                self.assertTrue((study.out/a["id"]/"accepted.json").exists())
            folder=study.out/j["id"]/p["attempt"]
            self.assertEqual(d.read(folder/"input.json"),j)
            self.assertEqual(d.sha(folder/"response.json"),p["sha"])
            checks.append(j["level"])
        with tempfile.TemporaryDirectory() as td, patch.object(d.Study,"work",fake), \
                patch.object(d,"resources",lambda root:""), patch.object(d,"ROOT",Path(td)), \
                patch.object(d.psutil,"virtual_memory",lambda:SimpleNamespace(available=free*d.GIB)):
            study.out=Path(td)/study.version
            study.folder=Path(td)/"test"
            _,state=q.execute(Path(td),study.plan,study.work,accept)
            study.finish_pair()
            return study,checks,starts,state[b["id"]]

    def test_order(self):
        s,checks,starts,state=self.simulate()
        self.assertEqual((checks,len(starts),state),([1,1,2,2],2,"ok"))
        self.assertTrue(s.enabled and len(s.ratios)==1)

    def test_serial(self):
        s,checks,starts,state=self.simulate(free=28)
        self.assertEqual((checks,starts,state),([1,1,2,2],[j["id"] for j in tasks()],"ok"))
        self.assertFalse(s.ratios)

    def test_reject(self):
        s,checks,starts,state=self.simulate(fail=ValueError)
        self.assertEqual((checks,len(starts),state),([1,1],2,"rejected"))
        self.assertFalse(s.enabled or s.ratios)


if __name__=="__main__":
    unittest.main()
