"""Перенумерация, отказы и проверка интерфейса. Только Python."""
from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from motion7.api7 import prepare7
from . import adapter7 as a
from .verify import inputs


class Mapping(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[4,4,4],[0,0,0],[1,0,0],[0,1,0],[0,0,1],[2,0,0]],float)
        self.old=dict(elem=np.array([[2,3,4,5],[3,6,4,5]]),
                      parent=np.array([9,9]),volume=np.array([1.,1.])/6000,
                      original=np.array([[0,0,0,1,0],[1,0,0,0,0]],float))
        self.new={k:v[::-1].copy() for k,v in self.old.items()}
        self.y=self.x[[0,2,1,3,4,5]]
        self.new["elem"]=np.array([[2,6,4,5],[3,2,4,5]])

    def test_cells(self):
        order=a._mapping(self.old,self.new,self.x,self.y)
        np.testing.assert_array_equal(order,[1,0])
        arr=np.zeros((2,2,5),np.uint16)
        arr[:,:,0]=1024
        arr[0,:,0]=0
        arr[0,:,3]=1024
        (a.HERE/"private").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=a.HERE/"private") as folder, patch.object(a,"PRIVATE",Path(folder)):
            src=a._store(arr)
            dst=a._store(arr[order])
            self.assertEqual(dst,a._store(arr[order]))
            np.testing.assert_array_equal(a._counts(dst)[order],arr)
            def refs(info):
                return {"files":{f"step{i}":info for i in range(9)}}
            self.assertFalse(a._state_files_match(refs(src),refs(dst),order))
            with self.assertRaisesRegex(ValueError,"changed_VI_counts"):
                a._state_files_match(refs(src),refs(src),order)

    def test_mismatch(self):
        for key in ("parent","volume","original","elem"):
            broken=deepcopy(self.new)
            broken[key].flat[0]+=1
            with self.assertRaises(ValueError):
                a._mapping(self.old,broken,self.x,self.y)
        with self.assertRaisesRegex(ValueError,"changed_cells"):
            a._mapping(self.old,self.new,self.x,self.y+.001)

    def test_split(self):
        bad=dict(self.new,elem=self.new["elem"][:1])
        with self.assertRaisesRegex(ValueError,"split_region"):
            a._mapping(self.old,bad,self.x,self.y)


class Connection(unittest.TestCase):
    def test_connections(self):
        src={"subject":"U3","leads":["B60","A22"],"ports":[0]*8}
        self.assertEqual(a._pad_manifest(src),"connected.json")
        src["leads"]=["B60","A"]
        self.assertEqual(a._pad_manifest(src),"report.json")
        src["ports"] += [0]*4
        self.assertEqual(a._pad_manifest(src),"passive.json")

    def test_receipt(self):
        (a.HERE/"private").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=a.HERE/"private") as folder:
            root=Path(folder)
            (root/"pads").mkdir()
            f=root/"pads/connected.mat"
            f.write_bytes(b"synthetic only")
            (root/"ready.json").write_bytes(a.p.encode(dict(sha="test")))
            src=dict(subject="U3",leads=["B60","A22"],record_id="synthetic/006",
                     ports=[[0]],device="Scorpion",frequency=100000,level=1)
            proposals=dict(B60=["a"],A22=["b"])
            pad=dict(src,program=a.CONNECTED,verified=True,mesh_sha="test",
                     contacts=a.p.digest(proposals),path=str(f),sha=a.p.sha(f))
            receipt=root/"pads/connected.json"
            receipt.write_bytes(a.p.encode(pad))
            self.assertEqual(a._connected_pad(src,root,proposals),pad)
            for change in (dict(verified=False),dict(record_id="synthetic/007"),
                           dict(ports=[[1]]),dict(sha="changed"),dict(contacts="changed")):
                receipt.write_bytes(a.p.encode(dict(pad,**change)))
                with self.assertRaises(ValueError):
                    a._connected_pad(src,root,proposals)


class Back100(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src,cls.dst,cls.ans=next(inputs())
        cls.geo=prepare7(cls.src["anchor"],1,"all",4096,"z6")
        cls.r=a.make7(cls.src,cls.dst,cls.geo)

    def example(self):
        # Подстановка уже сохранённой матрицы VI только для теста декодера.
        # Для не общих с VI проб это искусственные значения. Ответ не сохраняется.
        rows=[]
        for s in self.r["steps"]:
            prior=self.ans["rows"][a.p.STEPS.index(s["dh_ml"])]
            rows.append(dict(key=s["key"],volume_ml=s["volume_ml"],
                             T=deepcopy(prior["T"]),qc=deepcopy(prior["qc"])))
        return dict(id=self.r["id"],input_sha=a.p.digest(self.r),rows=rows)

    def test_answer(self):
        ans=self.example()
        self.assertEqual(len(a.decode7(self.r,ans)),30)
        common=a.compare6(self.dst,self.ans,self.r,ans)
        self.assertEqual(len(common),3)
        self.assertEqual(max(v["max_error_ohm"] for v in common),0.)
        with self.assertRaisesRegex(ValueError,"not_corrected_parent"):
            a.compare6(self.src,self.ans,self.r,ans)
        ans["rows"][1]["T"][0][0]+=.001
        with self.assertRaisesRegex(ValueError,"transfer6_mismatch"):
            a.compare6(self.dst,self.ans,self.r,ans)

    def test_invalid_requests(self):
        for change in (dict(level=2),dict(anchor="U1_R2"),dict(policy="soft",column=1),
                       dict(device="other"),dict(leads=["R100","T4"])):
            bad=dict(self.dst,**change)
            bad.pop("id")
            bad["id"]=a.p.digest(bad)
            with self.assertRaises(ValueError):
                a.make7(self.src,bad,self.geo)
        with self.assertRaises(ValueError):
            a.make7(self.src,self.src,self.geo)
        with self.assertRaises(ValueError):
            a.make7(self.src,self.dst,None)

    def test_geometry(self):
        bad=deepcopy(self.geo)
        bad["steps"][4]["z_mm"]+=.01
        with self.assertRaisesRegex(ValueError,"motion_origin"):
            a.make7(self.src,self.dst,bad)
        self.assertEqual(self.r,a.make7(self.src,self.dst,self.geo))

    def test_missing_receipt(self):
        bad=deepcopy(self.r)
        bad.pop("remesh7")
        with self.assertRaisesRegex(ValueError,"remesh_origin"):
            a.decode7(bad,self.example())
