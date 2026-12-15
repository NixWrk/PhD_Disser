"""Independent read-back of fixed-line and slice tests, no electrical model."""
import unittest

import numpy as np
from PIL import Image, ImageColor

from review import inputs, level, measurement, original_release
from sheets import AMBER, BLUE, HERE, OUT, PINK, STATUS, read, sha
from contacts import rows


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inputs()
        cls.report = read(OUT/"U2_posterior_CT.json")

    def test_multiple_hits_and_no_crossing(self):
        self.assertAlmostEqual(level(np.array([1.,0.,1.,0.])),2.5)
        self.assertAlmostEqual(level(np.array([1.,.5,.5,0.])),2.)
        for values in ([0.,0.],[0.,1.]):
            with self.assertRaises(ValueError):
                level(np.array(values))

    def test_local_binary_mask_and_projection(self):
        d = self.data
        q = d["points"]["raw"]
        loc = (q-d["origin"])/d["step"]
        i,j,k = np.rint(loc).astype(int)
        self.assertAlmostEqual(loc[0],i,places=9)
        np.testing.assert_array_equal(self.report["mask"],d["body"][i,j-3:j+3,k-1:k+2])
        np.testing.assert_array_equal(self.report["hu"],d["ct"][i,j-3:j+3,k-1:k+2])
        # Exact slice boundaries in this column are half a Y voxel beyond
        # the posterior-most occupied voxel. Independent of 3D contour code.
        for key,z in zip(("below","nearest","above"),(k-1,k,k+1)):
            last = np.flatnonzero(d["body"][i,:,z])[-1]
            edge = d["origin"][1]+(last+.5)*d["step"][1]
            self.assertAlmostEqual(edge,self.report["profiles"][key]["mask_y_mm"],places=9)
        # One column of this volume changes by two Y voxels between slices.
        np.testing.assert_array_equal(np.array(self.report["mask"])[1:5,:2],
                                      [[1,1],[1,0],[1,0],[0,0]])
        f = loc[2]-(k-1)
        self.assertGreater(f,.5)
        manual = d["origin"][1]+(j-2+.5/f)*d["step"][1]
        hit = self.report["profiles"]["raw"]
        self.assertAlmostEqual(manual,hit["mask_y_mm"],places=9)
        self.assertAlmostEqual(hit["L0_y_mm"]-manual,1.01401889,places=7)

    def test_surfaces_and_frozen_point(self):
        expected = read(OUT/"U2_shown.json")["source_lps_mm"]
        points = self.report["profiles"]
        np.testing.assert_array_equal(points["raw"]["point"],expected["R100"][3])
        np.testing.assert_allclose(points["raw"]["point"],expected["R200"][2],rtol=0,atol=1.e-10)
        values = rows(HERE/"mask_review.csv")
        self.assertEqual(len(values),6)
        for v in values:
            p = points[v["line"]]
            direct = measurement(self.data, np.array(p["point"]))
            for key in ("mask_minus_point_mm","native_minus_point_mm","L0_minus_point_mm","L0_minus_mask_mm"):
                self.assertAlmostEqual(float(v[key]), direct[key], places=7)
            if v["line"] in ("model","skin"):
                fld = "L0" if v["line"]=="model" else "native"
                for row in rows(HERE/"surface.csv"):
                    if row["first_L0"]=="0":
                        gap = row["gap_L0_mm" if fld=="L0" else "gap_CT_mm"]
                        self.assertAlmostEqual(float(gap),direct[fld+"_minus_point_mm"],places=7)

    def test_image_and_manifest(self):
        orig = original_release()
        release = read(OUT/"manifest_CT.json")
        self.assertEqual(len(release["products"]),31)
        self.assertTrue(orig["products"].items() <= release["products"].items())
        for name,value in release["products"].items():
            self.assertEqual(sha(OUT/name),value)
        for name,value in release["source"].items():
            self.assertEqual(sha(HERE.parent/name),value)
        for name,key in [("geometry","summary"),("surface","surface"),("mask_review","mask_review")]:
            self.assertEqual(sha(HERE/(name+".csv")),release[key+"_sha256"])
        with Image.open(OUT/"U2_posterior_CT.png") as img:
            self.assertEqual(img.info["Status"],STATUS)
            self.assertEqual(img.size,(2190,2100))
            for col in range(3):
                self.assertEqual(img.getpixel((26+716*col+350,921+205)),ImageColor.getrgb(AMBER))
            for col,key in enumerate(("skin","model")):
                point = self.report["profiles"][key]
                x,y = np.array(point["point"])[:2]
                y_hit = point["native_y_mm" if key=="skin" else "L0_y_mm"]
                for tone,yy in ((PINK,y),(BLUE,y_hit)):
                    offset = (np.array([x,yy])-self.data["points"]["raw"][:2])/self.data["step"][:2]
                    u,v = np.rint([350,186]+230*(offset-[0,.21])).astype(int)
                    self.assertEqual(img.getpixel((26+716*col+u,1577+v)),ImageColor.getrgb(tone))


if __name__ == "__main__":
    unittest.main()
