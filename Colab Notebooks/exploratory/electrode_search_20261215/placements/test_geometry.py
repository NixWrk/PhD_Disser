"""Geometry and rejection tests. The private checks need a local build."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from sheets import (CENTRES, HERE, LABELS, OUT, PEOPLE, SHOWN, STATUS, back_points,
                    freeze, read, sha)
from contacts import area_centre, check_sessions, cut_contacts, rows, summary
from arm_transfer import compare
from surface_check import upper
from landmarks import REFERENCE, check_reference


class GeometryTests(unittest.TestCase):
    def setUp(self):
        arc = [-50,-25,0,25,50]
        trace = [[-30.,40.,z] for z in arc]
        self.example = dict(contacts=[dict(id="right_L100", side="right", size_mm=100,
            roles=["I+","U+","U-","I-"], arc_offsets_mm=[-50,-25,25,50],
            native_centres_lps_mm=trace[:2]+trace[3:])],
            traces=dict(right=dict(xyz_lps_mm=trace, arc_offset_mm=arc)))

    def test_arc_and_negative_cases(self):
        xyz = back_points(self.example, "right", 100)
        np.testing.assert_array_equal(xyz[:, 2], [-50,-25,25,50])
        for key, value in [("side","left"), ("roles",["I-","U+","U-","I+"]),
                           ("size_mm",60), ("arc_offsets_mm",[-50,-25,25,51])]:
            case = copy.deepcopy(self.example)
            case["contacts"][0][key] = value
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                back_points(case, "right", 100)
        self.example["traces"]["right"]["xyz_lps_mm"].reverse()
        with self.assertRaises(ValueError):
            back_points(self.example, "right", 100)

    def test_polygon_area_and_first_moment(self):
        square = np.asarray([[1.,-2.,4.],[1.,2.,4.],[1.,2.,7.],[1.,-2.,7.]])
        for polygons in ([square], [square[[2,1,0]],square[[2,3,0]]]):
            area, centre = area_centre(polygons)
            self.assertAlmostEqual(area, 12.)
            np.testing.assert_allclose(centre,[1.,0.,5.5])

    def test_edge_warning_is_not_automatic_exclusion(self):
        p = np.array([[10.,10.,19.],[10.,10.,19.],[10.,10.,22.]])
        skin = p.copy()
        skin[0,2] = 20.
        margin, cut = cut_contacts(p, skin, skin, np.zeros(3), np.full(3,20.))
        np.testing.assert_array_equal(margin,[1.,1.,-2.])
        np.testing.assert_array_equal(cut,[True,False,False])

    def test_multiple_hits_keep_first_from_back(self):
        triangles = np.array([[[0.,0.,0.],[1.,0.,0.],[0.,0.,1.]],
                              [[0.,2.,0.],[1.,2.,0.],[0.,2.,1.]]])
        points = [[.2,0.,.3],[.2,2.,.3]]
        np.testing.assert_allclose(list(upper(triangles,points,1)),[2.,0.])

    def test_refuse_overwrite(self):
        OUT.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT) as work:
            target = Path(work)/"sheet"
            freeze(target,b"original")
            freeze(target,b"original")
            with self.assertRaises(ValueError):
                freeze(target,b"updated")
            self.assertEqual(target.read_bytes(),b"original")

    def test_wrong_role_in_bilateral_pair(self):
        sample = rows(HERE.parent/"sessions/pairs.csv")
        self.assertEqual(sum(r["bei2"].startswith("left") for r in sample),9)
        next(r for r in sample if r["bei2"]=="left100")["bei2"]="arms"
        with patch("contacts.rows",return_value=sample), self.assertRaises(ValueError):
            check_sessions()


@unittest.skipUnless((OUT/"U2_contacts.json").is_file(), "local build required")
class PlacementChecks(unittest.TestCase):
    def setUp(self):
        self.data = {who:read(OUT/(who+"_contacts.json")) for who in PEOPLE}

    def test_shown_bytes_and_roles(self):
        for who, obj in self.data.items():
            path = OUT/(who+"_shown.json")
            self.assertEqual(sha(path),CENTRES[who])
            self.assertEqual(sha(OUT/(who+".png")),SHOWN[who])
            shown = read(path)
            self.assertEqual(shown["roles"],LABELS)
            self.assertEqual(shown["variants"],[["T4","R100"],["T4","R200"]])
            for lead, xyz in shown["source_lps_mm"].items():
                np.testing.assert_array_equal(xyz,[q["raw"] for q in obj["leads"][lead]])
            for target in OUT.glob(who+"*.png"):
                with Image.open(target) as img:
                    self.assertEqual(img.info["Status"],STATUS)
                    img.verify()

    def test_person_or_role_swap_rejected(self):
        who1, who2 = [self.data[who]["contacts_source"] for who in PEOPLE]
        names = list(REFERENCE)
        for obj in (who1, who2):
            raw,arm,roles = [obj[t] for t in ("source_lps_mm","arm_lps_mm","roles")]
            name, = [name for name in names if REFERENCE[name]==obj["placement_sha256"]]
            other, = [n for n in names if n != name]
            with self.assertRaises(ValueError):
                check_reference(other,raw,arm,roles)
            with self.assertRaises(ValueError):
                check_reference(name,raw,arm,list(reversed(roles)))

    def test_reference_signal_free_controls(self):
        current = check_sessions()
        self.assertEqual(len(rows(HERE/"geometry.csv")),30)
        for who, meta in self.data.items():
            self.assertEqual(meta["sessions_sha256"],current)
            entries = [r for r in rows(HERE/"geometry.csv") if r["participant"]==who]
            self.assertEqual(entries,[{k:str(v) for k,v in row.items()} for row in summary(meta)])
            total = [q for lead in meta["leads"].values() for q in lead]
            self.assertEqual(len(total),60)
            self.assertEqual(sum(q["status"]=="geometry_ok" for q in total),56 if who=="U1" else 60)
            self.assertEqual([q["role"] for q in total if q["cut"]], ["I+", "I−"] if who=="U1" else [])
            self.assertTrue(all(n==0 for _,_,n in meta["joint_support_checks"]))
            self.assertEqual(len(meta["joint_support_checks"]),57 if who=="U1" else 66)
            self.assertEqual(compare(who,meta), read(OUT/(who+"_arm_transfer.json")))

    def test_marker_order_and_transfer(self):
        for who, meta in self.data.items():
            for lead, points in meta["leads"].items():
                self.assertEqual([q["role"] for q in points],LABELS)
                for q in points:
                    if "area" not in q:
                        self.assertEqual((who, lead),("U1","T3"))
                        continue
                    area, centre = area_centre(q["polygons"])
                    self.assertAlmostEqual(area,q["area"])
                    self.assertAlmostEqual(np.linalg.norm(centre-q["raw"]),q["transfer"])
                    self.assertAlmostEqual(np.linalg.norm(centre-q["model"]),q["offset"])
                    if lead[0] in "LR":
                        self.assertTrue((centre[0]<0)==(lead[0]=="R"))
                        self.assertGreater(centre[1],0)
            for s in ("R","L"):
                a,b = [meta["leads"][s+size] for size in ("100","200")]
                # Locations coincide, but I and V roles differ across these alternatives.
                np.testing.assert_allclose([a[0]["raw"],a[3]["raw"]],[b[1]["raw"],b[2]["raw"]],
                                           atol=1e-8,rtol=0)
            refs = meta["leads"]["A"]
            for i,j in ((0,1),(2,3)):
                self.assertAlmostEqual(np.linalg.norm(np.array(refs[i]["raw"])-refs[j]["raw"]),100.)
            self.assertLess(refs[0]["raw"][0],0)
            self.assertGreater(refs[3]["raw"][0],0)

    def test_directional_review(self):
        result = rows(HERE/"surface.csv")
        self.assertEqual(len(result),64)
        for key in ("first_CT","first_L0"):
            self.assertEqual([(r["participant"],r["lead"],r["role"]) for r in result if r[key]=="0"],
                             [("U2","R100","I−"),("U2","R200","V−")])
        for who in PEOPLE:
            res=read(OUT/(who+"_surface.json"))["controls"]["A"]
            self.assertEqual(res["count"],4)
            self.assertLess(res["max_abs_mm"],1e-5)


if __name__ == "__main__":
    unittest.main()
