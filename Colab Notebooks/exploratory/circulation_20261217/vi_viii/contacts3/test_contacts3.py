"""Контракт У3, контроль воспроизводимости и проверки отказа. Только чтение."""
import unittest
from copy import deepcopy
from collections import Counter
from PIL import Image
from source3 import (np, nib, LPS, OUT, HERE, PROJECT, ROLES, read, sha, rows, close, PRIOR)
from handoff3 import check_group, support
from sheets3 import BOARDS


class Contacts3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read(OUT/"pads.json")
        cls.report = read(OUT/"inputs.json")
        cls.groups = read(OUT/"patches.json")["U3"]
        cls.contacts = rows(OUT/"contacts.csv")
        cls.states = rows(HERE/"status.csv")

    def test_ct_heart(self):
        r=self.report
        self.assertEqual((r["anchor"],r["version"],r["frame"],r["units"]),("U3_static","v4","LPS","mm"))
        self.assertEqual(r["mesh_sha"],self.data["mesh_sha"])
        self.assertEqual(r["heart_components"]["6"],[624438,4])
        self.assertEqual(r["heart_components"]["18"],[624442])
        with np.load(OUT/"static.npz",allow_pickle=False) as m:
            h=nib.load(r["paths"]["heart"])
            close(LPS@h.affine,m["affine"])
            np.testing.assert_array_equal(m["labels"]==3,np.asanyarray(h.dataobj))
            self.assertTrue(set(np.unique(m["nearest"]))=={0,1,2,4,5})
            close(float(np.sum(np.asanyarray(h.dataobj)))*r["voxel_ml"],r["heart_ml"])
            close(m["center"],r["heart_center_lps_mm"])
            self.assertEqual(m["labels"].shape,(512,512,265))

    def test_status(self):
        self.assertEqual(list(self.states[0]),"person lead status reason origin".split())
        self.assertEqual([r["lead"] for r in self.states],
                         [r["lead"] for r in rows(PROJECT/"coverage.csv") if r["person"]=="U3"])
        self.assertEqual({r["lead"] for r in self.states if r["status"]=="prior"},PRIOR)
        self.assertEqual(Counter(r["status"] for r in self.states),{"prior":5,"proposal":20,"missing":1})
        self.assertEqual(set(self.groups),{r["lead"] for r in self.states if r["status"]!="missing"})
        self.assertEqual(list(self.contacts[0]),"person lead pole x_mm y_mm z_mm source status".split())
        self.assertEqual(len(self.contacts),110)
        self.assertTrue(all(r["person"]=="U3" for r in self.contacts+self.states))
        self.assertFalse(any(self.data[k] for k in ("verified","shown","approved")))

    def test_sources(self):
        a=read(OUT/"handoff.json")
        self.assertEqual((a["positions"],a["total"],a["saved"],a["pairs"]),(86,110,34,4))
        for k,digest in a["filenames"].items():
            self.assertEqual(sha(OUT/k),digest)
        self.assertLess(a["max_ray_mm"],1e-5)
        self.assertLess(a["max_xyz_error_mm"],1e-8)
        self.assertLess(a["max_abs_area_mm2"],1e-8)

    def test_poles(self):
        for k,seq in self.groups.items():
            check_group(k,seq,self.data["groups"][k]["status"])
        self.assertEqual([p["xyz"] for p in self.groups["A_rev"]],
                         [self.groups["A"][i]["xyz"] for i in [1,0,3,2]])
        self.assertEqual(self.groups["A22"][::2],self.groups["A"])
        self.assertEqual([q for q in self.groups["A14"] if "faces" in q],
                         [self.groups["A22"][i] for i in (0,2,3,4,5,6)])
        for k in ("A","A22","A14"):
            for pole in ROLES:
                q=[p for p in self.groups[k] if p["pole"]==pole]
                port,=[r for r in rows(HERE/"ports.csv") if r["lead"]==k and r["pole"]==pole]
                self.assertEqual(len(q),int(port["physical_count"]))
                close(sum(p["area"] for p in q),float(port["area_mm2"]),1e-6)

    def test_anatomy(self):
        for name,group in self.data["groups"].items():
            if name=="AE5":
                continue
            ids=sum(group["groups"].values(),[])
            support(ids,self.data["pads"])
            for p in ids:
                pad=self.data["pads"][p]
                self.assertFalse(pad["cut"])
                if name.startswith("A"):
                    self.assertLess(pad["margin_mm"],0)
                else:
                    self.assertGreater(pad["margin_mm"],5)
                    self.assertLess(pad["ds_mm"],.01)
            if name[0] in "BRL":
                n=int(name.lstrip("BRLV"))
                close(group["measures"]["arc_mm"],n*np.array([-.5,-.25,.25,.5]))
        self.assertEqual({tuple(v["xyz"]) for v in self.groups["T6"]},
                         {tuple(v["xyz"]) for v in self.groups["T7"]})

    def test_sessions(self):
        t=self.data["trials"]
        self.assertEqual([r["record"] for r in t if r["simultaneous_pair"]],["001","005","006","007"])
        self.assertTrue(t[3]["switching"])
        self.assertEqual(len(t[6]["active"]),8)
        self.assertEqual(len(t[6]["passive_v4_assumption"]),4)
        self.assertTrue(all(r["roles"]=="inferred" for r in t))
        for r in t:
            support(r["active"]+r["passive_v4_assumption"],self.data["pads"])

    def test_refusals(self):
        for key,new in [("pole","I-"),("xyz",[np.nan,1,2]),("faces",[0]),("qc","review"),("radius",2.5)]:
            bad=deepcopy(self.groups["A22"])
            bad[0][key]=new
            with self.assertRaises(ValueError):
                check_group("A22",bad,"prior")
        with self.assertRaises(ValueError):
            check_group("A14",self.groups["A14"][:-1],"proposal")
        with self.assertRaises(ValueError):
            check_group("R140",self.groups["L140"],"proposal")
        with self.assertRaises(ValueError):
            check_group("T4",self.groups["T4"],"prior")
        with self.assertRaises(ValueError):
            support(["armAE_N","arm0_I_top"],self.data["pads"])
        self.assertNotIn("AE5",self.groups)
        self.assertEqual(read(OUT/"sketch.json")["shared_nodes"],53)

    def test_atlas(self):
        self.assertEqual({code for _,codes,_ in BOARDS.values() for code in codes},set(self.groups)|{"AE5"})
        files=[OUT/(n+".png") for n in list(BOARDS)+["pairs","rings","passive","model_pairs"]]
        for k in self.data["groups"]:
            files.extend([OUT/"view"/(k+s+".png") for s in ("","_L0")])
            files.append(OUT/"details"/(k+".png"))
        self.assertEqual(len(files),89)
        for f in files:
            with Image.open(f) as im:
                im.verify()


if __name__=="__main__":
    unittest.main()
