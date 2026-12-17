"""Синтетические MAT и ответы, в том числе отказы. Новых решений поля нет."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

from motion7.api7 import states
from . import adapter7 as a, contrast7 as c, demo7, plan7
from .adapter7 import p, k


def stamp(r):
    r.pop("id", None)
    r["id"] = p.digest(r)
    return r


def write(folder, name, **data):
    file = folder / (name+".mat")
    savemat(file, data)
    return dict(path=str(file), sha=p.sha(file))


def fixture(folder, block="z6", points=4096):
    # Один условный тетраэдр 64 мл, 32 мл заняты исходной маской.
    share = np.array([[.25, .125, .125, .5, 0.]])
    files = dict(region=write(folder, "region", original=share,
                             elem=[[1,2,3,4]], volume=[64.]))
    grid, = [g for g in plan7.table("mesh_checks.csv") if g["anchor"] == "U1_R1"
             and g["level"] == "2" and int(g["points"]) == points]
    for name in ("parts", "mesh"):
        # Эти файлы нужны только MATLAB. Запрос теста заведомо непригоден для запуска.
        files[name] = dict(path=str(folder / (name+".mat")), sha=grid.get(name+"_sha", "0"*64))
    files["pads"] = write(folder, "pads", synthetic=[0])
    for j,h in enumerate(p.STEPS):
        x = np.tile(share, (1,2,1))
        x[:,:,3] += h/64
        x[:,:,0] -= h/64
        if h > 16:
            x[:,:,0] += .125
            x[:,:,1] -= .125
        files[f"step{j}"] = write(folder, f"s{j}", counts=(points*x).astype("uint16"))
    req = stamp(dict(anchor="U1_R1", subject="U1", level=2, points=points, policy="nearest",
        column=2, device="Scorpion", frequency=100000, study="VI", status=p.STATUS,
        record_id=None, nodes=int(grid["nodes"]), leads=["T4","R100"],
        ports=np.kron(np.eye(2,dtype=int),[[1,0],[0,1],[0,-1],[-1,0]]).tolist(),
        rho=k.RHO.copy(), files=files, steps=list(p.STEPS), geometry="synthetic",
        root=str(p.ROOT), confirmed=True, kernel=p.CORE_SHA, driver=p.sha(k.DRIVER),
        adapter=p.sha(k.__file__)))
    g = dict(region=files["region"].copy(), steps=[])
    for spec in states(block):
        h = spec["dh_ml"]
        g["steps"].append(dict(spec, **files[f"step{p.STEPS.index(h)}"], actual_ml=h))
    return req,g


def response(req):
    # Числа заданы аналитически, решатель здесь не вызывается.
    rows = []
    for spec in req["steps"]:
        if req["study"] == "VI":
            h,z = spec,0.
            fields = dict(step_ml=h)
        else:
            h,z = spec["dh_ml"], spec["z_mm"]
            fields = dict(key=spec["key"], volume_ml=spec["volume_ml"])
        f = h/4 + z + h*h/72 + 2*z*z - h*z/2
        t = np.eye(4)
        t[0,1] = t[1,0] = .125 + f/1000
        t[2,3] = t[3,2] = -.125 + (-h/8+z/2)/1000
        rows.append(dict(fields, T=t.tolist(), qc=dict(system_relative_residual=0.,
                         reciprocity_ohm=0., right_hand_sides=4, factorizations=1)))
    return dict(id=req["id"], input_sha=p.digest(req), rows=rows)


class Adapter(unittest.TestCase):
    def setUp(self):
        private = a.HERE / "private"
        private.mkdir(exist_ok=True)
        tmp = TemporaryDirectory(dir=private)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.r,self.g = fixture(self.folder)
        # Подменяем паспорта искусственной области и условных площадок.
        original = plan7.table

        def test_table(name):
            rows = original(name)
            if name == "mesh_checks.csv":
                for r in rows:
                    if r["anchor"] == "U1_R1":
                        r["region_sha"] = self.r["files"]["region"]["sha"]
            return rows

        fake = patch.object(plan7, "table", side_effect=test_table)
        fake.start()
        self.addCleanup(fake.stop)
        fake_pads = patch.object(a, "_pad_receipt", side_effect=lambda r,b: dict(
            self.r, **self.r["files"]["pads"], verified=True,
            mesh_sha=self.r["files"]["mesh"]["sha"]))
        fake_pads.start()
        self.addCleanup(fake_pads.stop)

    def test_roundtrip(self):
        original = p.encode(self.r)
        r7 = a.make7(self.r,self.g)
        self.assertEqual(p.encode(self.r), original)
        self.assertEqual(r7["id"], a.make7(self.r,self.g)["id"])
        self.assertEqual(r7["files"]["pads"], self.r["files"]["pads"])
        raw = p.encode(r7)
        self.assertTrue(raw.endswith(b"\n"))
        ans = response(r7)
        rows = a.decode7(json.loads(raw), ans)
        self.assertEqual(len(rows),30)
        self.assertTrue(all(not isinstance(v,(list,dict)) for r in rows for v in r.values()))
        checks = a.compare6(self.r,response(self.r),r7,ans)
        self.assertEqual([x["dh_ml"] for x in checks], [0,-6,6])
        self.assertEqual(max(x["max_error_ohm"] for x in checks), 0.)
        direct, _ = c.contrast7(rows)
        rec, = [v for v in direct if v["lead"] == "T4" and v["dh_ml"]==6 and v["z_mm"]==-.5]
        self.assertAlmostEqual(rec["interaction_mohm"],1.5)
        self.assertAlmostEqual(rec["error_mohm"],2.5)

    def test_variable_blocks(self):
        for block,n in (("xy",9),("rot",13),("deform",5)):
            r,g = fixture(self.folder, block, 1024)
            self.r = r
            r7 = a.make7(r,g)
            rows = a.decode7(r7,response(r7))
            self.assertEqual((r7["block"],len(rows)),(block,2*n))
            self.assertEqual(len(c.curvature7(rows)),n-1)
            self.assertEqual(len(a.compare6(r,response(r),r7,response(r7))),1)

    def test_single_zero(self):
        self.g["steps"] = self.g["steps"][:1]
        r = a.make7(self.r,self.g)
        self.assertEqual(len(a.decode7(r,response(r))),2)

    def test_refusals(self):
        for g in (None, {}, dict(self.g,steps=[]), dict(self.g,status="blocked"),
                  dict(self.g,group="lateral"), dict(self.g,points=1024),
                  dict(self.g,anchor="U1_R2"), dict(self.g,mesh_sha="bad")):
            with self.assertRaises(ValueError):
                a.make7(self.r,g)
        for change in (dict(confirmed=False),dict(study="VII"),dict(frequency=50_000),
                       dict(device="other"),dict(policy="soft"),dict(level=1),
                       dict(leads=["T4","R200"]),dict(leads=["T3","R100"]),
                       dict(record_id="U1/other"),dict(nodes=1),dict(driver="bad"),
                       dict(adapter="bad"),dict(rho=k.RHO[::-1])):
            with self.assertRaises(ValueError):
                a.make7(stamp(dict(self.r,**change)),self.g)
        r = deepcopy(self.r)
        r["ports"][:4] = r["ports"][:4][::-1]
        with self.assertRaisesRegex(ValueError,"pole_order"):
            a.make7(stamp(r),self.g)
        with self.assertRaisesRegex(ValueError,"request_id"):
            a.make7(dict(self.r,id="bad"),self.g)

    def test_geometry(self):
        for i,changes in ((0,dict(dh_ml=1)), (1,dict(key="zero")), (1,dict(actual_ml=0.)),
                          (1,dict(sha="bad")), (1,dict(z_mm=float("nan"))),
                          (1,dict(reasons=["outside"])), (2,dict(x_mm=1)),
                          (2,dict(path=str(self.folder/"missing.mat")))):
            g = deepcopy(self.g)
            g["steps"][i].update(changes)
            with self.assertRaises(ValueError):
                a.make7(self.r,g)
        other = write(self.folder,"other",original=[[1.,0.,0.,0.,0.]],
                      elem=[[1,2,3,4]],volume=[64.])
        with self.assertRaisesRegex(ValueError,"region6_mismatch"):
            a.make7(self.r,dict(self.g,region=other))

    def test_counts(self):
        ref = a.loadmat(self.g["steps"][1]["path"])["counts"]
        for index,changes,reason in ((1,[0,-1,0,0,1],"state6_mismatch"),
                                     (1,[-1,0,1,0,0],"bone_change"),
                                     (1,[1,0,0,0,0],"counts"),
                                     (1,[1,0,0,-1,0],"counts")):
            bad = ref.copy()
            bad[0,index] = ref[0,index]+changes
            g = deepcopy(self.g)
            g["steps"][1].update(write(self.folder,"bad",counts=bad))
            with self.assertRaisesRegex(ValueError,reason):
                a.make7(self.r,g)
        for data in (ref.astype(float),ref[:,0],np.vstack([ref,ref])):
            g["steps"][1].update(write(self.folder,"bad",counts=data))
            with self.assertRaisesRegex(ValueError,"counts"):
                a.make7(self.r,g)

    def test_response_failures(self):
        r = a.make7(self.r,self.g)
        for name,value in (("reciprocity_ohm",1.e-7),("system_relative_residual",1.e-7),
                           ("system_relative_residual",-1.),("factorizations",2),
                           ("right_hand_sides",2)):
            ans = response(r)
            ans["rows"][-1]["qc"][name] = value
            with self.assertRaisesRegex(ValueError,"transfer_qc"):
                a.decode7(r,ans)
        for field,val in (("key","wrong"),("volume_ml",1),("T",[[1]])):
            ans = response(r)
            ans["rows"][2][field] = val
            with self.assertRaises(ValueError):
                a.decode7(r,ans)
        for i,j,value in ((0,0,0.),(0,1,.5),(0,1,float("nan"))):
            ans = response(r)
            ans["rows"][1]["T"][i][j] = value
            with self.assertRaises(ValueError):
                a.decode7(r,ans)
        ans = response(r)
        for broken in (dict(ans,id="bad"),dict(ans,input_sha="bad"),dict(ans,rows=ans["rows"][:-1]),
                       dict(ans,rows=ans["rows"][::-1])):
            with self.assertRaises(ValueError):
                a.decode7(r,broken)

    def test_mismatch_vi(self):
        r = a.make7(self.r,self.g)
        for i in (0,1,2):
            ans = response(r)
            ans["rows"][i]["T"][3][3] += .00001
            with self.assertRaisesRegex(ValueError,"transfer6_mismatch"):
                a.compare6(self.r,response(self.r),r,ans)
        other = stamp(dict(self.r,geometry="another"))
        with self.assertRaisesRegex(ValueError,"different_parent"):
            a.compare6(other,response(other),r,response(r))


class Review(unittest.TestCase):
    def test_pins(self):
        manifest = (a.HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        hashes = {name: key for key, name in (line.split() for line in manifest)}
        self.assertEqual(set(hashes), {"adapter7.py","plan7.py","contrast7.py","driver7.m"})
        for name, key in hashes.items():
            self.assertEqual(p.sha(a.HERE / name), key)

    def test_saved_tables(self):
        import csv
        for name, rows in (("plan.csv",plan7.summary()),("demo.csv",demo7.example()),
                           ("linear_V.csv",demo7.prior())):
            with (a.HERE/name).open(encoding="utf-8",newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)),
                                 [{k:str(v) for k,v in row.items()} for row in rows])

    def test_matlab_reuse(self):
        old = k.DRIVER.read_text(encoding="utf-8")
        new = a.DRIVER.read_text(encoding="utf-8")
        for start,end in (("rho=p.rho","    volume_ml="),("    change=","    rows{j}="),
                          ("function [G,id]",None)):
            piece = new[new.index(start):new.index(end) if end else None]
            self.assertIn(piece,old)
        self.assertEqual(new.count("trkg4_lateral_cem_response(Q"),1)
        self.assertNotIn("system(",new)

    def test_design(self):
        plan = plan7.plan7()
        ready = [r for r in plan if r["geometry6"] == "checked"]
        self.assertEqual((len(plan),len(ready)),(2040,1728))
        self.assertEqual(len({r["set_id"] for r in ready}),124)
        self.assertEqual(plan[0]["batch_id"],"U1_M_T4_R100_R1_L2_nearest_Q4096")
        self.assertEqual({r["group"] for r in ready if r["role"]=="overlap"},{"lateral"})
        self.assertEqual(len([r for r in ready if r["role"]=="passive"]),8)
        prior = {r["prior_leads"] for r in ready if r["person"]=="U1"}
        self.assertEqual(set(plan7.priorities().values())-prior,{"U1_A_T4"})
        self.assertFalse(any("R100" in r["leads"] for r in ready if r["person"]=="U2"))

    def test_prior(self):
        f = {r["lead"]:r["estimate_mohm"] for r in demo7.prior()
             if r["dh_ml"] == 6 and r["z_mm"] == -.5}
        self.assertAlmostEqual(f["T4"],.368144034)
        self.assertAlmostEqual(f["R100"],.167555811)

    def test_nonlinear(self):
        ch, gaps = c.contrast7(demo7.polynomial())
        for r in ch:
            h,z = r["dh_ml"],r["z_mm"]
            self.assertEqual(r["interaction_mohm"], -h*z/2 if r["lead"]=="a" else 0.)
            self.assertEqual(r["error_mohm"], r["h_error_mohm"]+r["z_error_mohm"]+r["interaction_mohm"])
        self.assertEqual(sum(r["changed_overlap"] for r in gaps),3)
        self.assertEqual(sum(r["changed_additive"] for r in gaps),5)
        for r in gaps:
            self.assertEqual(r["direct_fits_exact"],int(r["direct_max_mohm"]<=1))
            self.assertEqual(r["direct_overlap"],int(r["direct_max_mohm"]<=2))

    def test_incomplete_or_mixed(self):
        r = demo7.polynomial()
        for bad in (r[:-1],r+r[:1],r[:-1]+[dict(r[-1],request_id="bad")],
                    r[:-1]+[dict(r[-1],actual_ml=0)]):
            with self.assertRaises(ValueError):
                c.contrast7(bad)

    def test_spread(self):
        rows = []
        for level,q in product((1,2),(1024,4096)):
            data = [dict(r,level=level,points=q,request_id=f"{level}/{q}",
                         dz_mohm=r["dz_mohm"]+(level-2)*r["dh_ml"]*.01)
                    for r in demo7.polynomial()]
            rows.extend(c.contrast7(data)[0])
        spread = c.spread7(rows)
        found, = [r for r in spread if r["dh_ml"]==6 and r["z_mm"]==-.5 and r["lead"]=="a"]
        self.assertAlmostEqual(found["direct_mesh_mohm"],.06)
        self.assertEqual(found["interaction_above_spread"],1)
        for bad in (rows[1:],rows[:-1]+[dict(rows[-1],anchor="bad")]):
            with self.assertRaises(ValueError):
                c.spread7(bad)
