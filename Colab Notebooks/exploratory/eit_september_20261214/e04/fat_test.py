"""Независимая сверка fat.mat по явным формулам осей КТ. Запуск: python -B fat_test.py"""
import csv
import json
from pathlib import Path
import unittest

import nibabel as nib
import numpy as np
from scipy.io import loadmat, whosmat


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / ".notebook-runs" / HERE.parent.name
ARC = RUN / "arc"
PRIVATE = RUN / "e04fat"


class MaskTest(unittest.TestCase):
    def test_explicit_coordinates(self):
        target = PRIVATE/"fat.mat"
        self.assertEqual(whosmat(target), [("fat", (442470, 1), "logical")])
        fat = loadmat(target, mat_dtype=True)["fat"][:, 0]
        self.assertEqual(fat.dtype, np.bool_)
        root = Path(json.loads((PRIVATE/"source.local.json").read_text(encoding="utf-8"))["ct_root"])
        image = nib.load(root/"anatomy/products/fat_in_scan_fov.nii.gz")
        data = np.asanyarray(image.dataobj)
        h = 0.8789060115814209
        expected = [[0, -h, 0, 225], [-h, 0, 0, 225], [0, 0, 1.25, -345], [0, 0, 0, 1]]
        np.testing.assert_array_equal(image.affine, expected)
        for tag in ("06", "08"):
            fm = loadmat(ARC/("model"+tag+".mat"), simplify_cells=True)["fmdl"]
            cm = loadmat(ARC/("bench"+tag+".mat"), simplify_cells=True)["op"]["cm"]
            tissue = cm["C"].toarray()
            self.assertTrue(np.all(tissue[fat, 0] == 1))
            self.assertFalse(tissue[fat, 1:].any())
            c = fm["nodes"][fm["elems"].astype(int)-1].mean(axis=1)
            x, y, z = (1000*c).T
            # В NIfTI первый индекс растёт кзади, второй влево, третий к голове.
            ijk = np.column_stack(((y+225)/h, (x+225)/h, (z+345)/1.25))
            idx = np.floor(ijk+.5).astype(int)
            self.assertTrue(np.all((idx >= 0) & (idx < data.shape)))
            raw = data[tuple(idx.T)] == 1
            np.testing.assert_array_equal(fat, raw & (tissue[:, 0] == 1))
            self.assertEqual(int(fat.sum()), 88442)
            self.assertEqual(int((raw & ~fat).sum()), 13)

    def test_volume_and_controls(self):
        def rows(name):
            with (HERE/name).open(encoding="utf-8", newline="") as stream:
                return list(csv.DictReader(stream))
        summary = {r["region"]: float(r["volume_ml"]) for r in rows("fat_summary.csv")}
        self.assertAlmostEqual(summary["fat"] + summary["soft_remaining"], summary["soft_initial"])
        self.assertAlmostEqual(summary["fat"], summary["subcutaneous"] + summary["torso"])
        self.assertAlmostEqual(summary["fat_before_exclusions"], summary["fat"] +
                               sum(summary["excluded_"+k] for k in ("bones", "lungs", "blood")))
        alignment = rows("fat_alignment.csv")
        self.assertEqual(len(alignment), 6)
        for organ in ("lungs", "bones", "blood"):
            self.assertEqual(max(alignment, key=lambda x: float(x[organ+"_dice_volume"]))["case"], "LPS")
        shifts = rows("fat_shift.csv")
        self.assertEqual(len(shifts), 7)
        for row in shifts:
            dice = 1-float(row["changed_ml"])/(float(row["volume_ml"])+summary["fat"])
            self.assertAlmostEqual(dice, float(row["dice_volume"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
