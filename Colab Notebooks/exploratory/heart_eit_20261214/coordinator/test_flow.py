"""Run with python -B -m unittest -v test_flow. Only temporary fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from flow import Queue, JOBS, MF, sha, manifest


class TestQueue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.args = (home/"new", home/"private", home/"archive")
        self.q = Queue(*self.args)

    def start(self,k):
        self.q.record("claim",k)
        self.q.record("active",k,turn=str(uuid4()))

    def packet(self,k,verdict="indeterminate",pins=None):
        data = {"task":k,"inputs":self.q.upstream(k) if pins is None else pins,"verdict":verdict,
                "finding":"x","limits":"y","next":"z","checks":["test"],
                "series":{"EIT_JUL_L":"1","EIT_SEP1_M":"2"}}
        files = {"PLAN.md":"p","README.md":"result","JOURNAL.md":"date",
                 "RESULT.json":json.dumps(data),JOBS[k]["deliver"]:"key,val\nj,2\n"}
        if k=="H2":
            files["crosswalk.csv"]="file,key\n01,s\n"
        for folder in (self.q.base/k,self.q.archive/k):
            folder.mkdir(parents=True,exist_ok=True)
            for name,text in files.items():
                (folder/name).write_text(text,encoding="utf-8")
            (folder/MF).write_text("".join(f"{sha(folder/name)}  {name}\n" for name in files),
                                   encoding="utf-8")

    def complete(self,k,verdict="indeterminate"):
        self.start(k)
        self.packet(k,verdict)
        self.q.record("accept",k,"checked")

    def test_scientific_decision_unlocks_dependencies(self):
        self.assertEqual({k for k,s in self.q.status().items() if s=="ready"},{"H2","H3"})
        self.start("H2")
        self.packet("H2","refuted")
        self.assertEqual(self.q.status()["H5"],"waiting")
        with self.assertRaises(ValueError):
            self.q.record("claim","H4")
        self.q.record("accept","H2","reviewed")
        self.assertEqual(Queue(*self.args).status()["H5"],"ready")
        self.assertEqual(self.q.status()["H6"],"waiting")

    def test_stale_coordinator_and_repeated_message(self):
        older = Queue(*self.args)
        self.q.record("claim","H2")
        with self.assertRaises(FileExistsError):
            older.record("claim","H2")
        with self.assertRaises(ValueError):
            self.q.record("claim","H2")

    def test_missing_and_changed_archive(self):
        self.start("H3")
        with self.assertRaises(OSError):
            self.q.record("accept","H3","checked")
        self.packet("H3")
        (self.q.archive/"H3"/"README.md").write_text("changed")
        with self.assertRaises(ValueError):
            self.q.record("accept","H3","checked")
        self.assertEqual(self.q.status()["H6"],"waiting")

    def test_wrong_version_and_invalidated_chain(self):
        self.complete("H2")
        self.start("H7")
        self.packet("H7",pins={})
        with self.assertRaises(ValueError):
            self.q.record("accept","H7","checked")
        self.packet("H7")
        self.q.record("accept","H7","checked")
        (self.q.base/"H2"/"windows.csv").write_text("different")
        self.assertEqual(self.q.status()["H2"],"stale")
        self.assertEqual(self.q.status()["H7"],"stale")
        self.assertEqual(self.q.status()["H3"],"ready")

    def test_hold_alert_and_recovery(self):
        self.start("H3")
        self.packet("H3")
        (self.q.base/"H3"/"CRITICAL.md").write_text("issue")
        self.assertEqual(self.q.status()["H3"],"hold")
        with self.assertRaises(ValueError):
            self.q.record("retry","H3","early")
        self.q.record("hold","H2","manual")
        self.q.record("retry","H2","safe")
        self.assertEqual(self.q.status()["H2"],"ready")

    def test_manifest_paths(self):
        dir_ = self.q.base/"H2"
        dir_.mkdir(parents=True)
        for bad in ["../other","C:/other",r"..\other","/x",MF]:
            (dir_/MF).write_text("0"*64+"  "+bad+"\n")
            with self.assertRaises(ValueError):
                manifest(dir_)

    def test_bounded_parallelism(self):
        self.complete("H2")
        self.start("H3")
        self.start("H7")
        self.start("H5")
        with self.assertRaises(ValueError):
            self.q.record("claim","H4")
        self.assertEqual(sum(r.get("mode")=="active" for r in self.q.data.values()),3)

    def test_complete_even_with_negative_findings(self):
        for k in JOBS:
            self.complete(k,"refuted" if k=="H4" else "indeterminate")
        self.assertEqual(set(Queue(*self.args).status().values()),{"accepted"})
        with self.assertRaises(ValueError):
            self.q.record("claim","H1")


if __name__ == "__main__":
    unittest.main()
