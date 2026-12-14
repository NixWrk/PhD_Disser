"""Проверки сохранённых результатов без изменения файлов."""
import math
import unittest

import numpy as np

import sensitivity as s


class Results(unittest.TestCase):
    def test_files(self):
        for file, rows in s.build().items():
            saved = s.read(s.HERE / file)
            self.assertEqual(len(saved), len(rows))
            for actual, expected in zip(saved, rows):
                self.assertEqual(actual.keys(), expected.keys())
                for k, v in expected.items():
                    if v is None:
                        self.assertEqual(actual[k], "")
                    elif isinstance(v, (str, bool)):
                        self.assertEqual(actual[k], str(v))
                    else:
                        self.assertTrue(math.isclose(float(actual[k]), v, rel_tol=1e-10, abs_tol=1e-10))

    def test_design(self):
        states, voxel, _ = s.inputs()
        rows = s.read(s.HERE / "design.csv")
        self.assertEqual(len(rows), 2160)
        for row in rows:
            leads = row["leads"].split("+")
            if "R60" in leads:
                self.assertEqual(row["status"], "base_only")
            if len(leads) == 3 and "R60" not in leads:
                self.assertEqual(row["status"], "design_only")
            if row["mode"] == "free" and len(leads) == 2:
                self.assertEqual(float(row["sigma_min"]), 0)
                self.assertEqual(row["kappa"], "")
        for state in states:
            for scale in ("mOhm", "relative"):
                group = [r for r in rows if r["state"] == state and r["scale"] == scale and
                         r["group"] in ("U1_main", "U1_extra") and r["mode"] == "linked"
                         and r["status"] != "base_only" and r["leads"].count("+") == 1]
                self.assertEqual(len(group), 6)
                self.assertEqual(max(group, key=lambda x: float(x["sigma_min"]))["leads"], "R100+R200")
                for row in group:
                    x, y = [voxel[state][k] for k in row["leads"].split("+")]
                    det = abs((x["soft"]+x["fat"])*y["lung"] - (y["soft"]+y["fat"])*x["lung"])
                    det *= 100 if scale == "mOhm" else 1e4/(x["Z"]*y["Z"])
                    self.assertTrue(math.isclose(det, float(row["sigma_min"])*float(row["sigma_max"]),
                                                 rel_tol=1e-10))

    def test_diagnostic(self):
        prior = {(x["set_id"], x["mode"]): x for x in s.read(s.P/"joint_fields.csv")}
        _, _, stl = s.inputs()
        rows = s.read(s.HERE/"arm100.csv")
        self.assertEqual(len(rows), 96)
        checked = 0
        for r in rows:
            key, t = r["state"], r["target"]
            a, b = stl[key]["A"], stl[key]["R100"]
            # Суперпозиция разных возмущений, в том числе независимого изменения жира.
            x = dict(soft=-.006, lung=.004, fat=.003, heart=-.002, bone=.001)
            def dz(field, kv):
                return 1000*sum(field[k]*v for k, v in x.items()) + 3*float(kv)
            lhs = dz(a, r["kv_arm"]) - float(r["gain"])*dz(b, r["kv_rear"])
            rhs = 3*float(r["kv_eff"]) + sum(float(r[k+"_mOhm_per_0p01"])*v/.01 for k,v in x.items())
            self.assertAlmostEqual(lhs, rhs, places=9)
            if r["policy"] == "local":
                self.assertAlmostEqual(float(r[t+"_retained"]), 0, places=10)
                if t in ("wall", "lung"):
                    ref = prior[key, "soft_fat_common" if t == "wall" else "lung"]
                    self.assertAlmostEqual(float(r["kv_eff"]), float(ref["joint_volume_sensitivity_mohm_per_ml"]), places=9)
                    checked += 1
        self.assertEqual(checked, 24)
        for r in s.read(s.HERE/"hypothetical.csv"):
            if r["policy"] == "local":
                for t in s.TARGETS[r["mode"]]:
                    self.assertAlmostEqual(float(r[t+"_retained"]), 0, places=9)

    def test_minimax(self):
        _, _, stl = s.inputs()
        for mode, targets in s.TARGETS.items():
            rows = [r for r in s.read(s.HERE/"minimax.csv") if r["mode"] == mode]
            g = float(rows[0]["gain"])
            ratios = np.array([stl[r["state"]]["R100"][t]/stl[r["state"]]["A"][t]
                               for t in targets for r in rows])
            loss = max(float(r["max_abs_residual"]) for r in rows)
            grid = np.linspace(0, 5, 50001)
            errors = np.max(np.abs(1-grid[:, None]*ratios), axis=1)
            self.assertLessEqual(loss, errors.min()+1e-12)
            self.assertLess(abs(g-grid[errors.argmin()]), .000101)
            self.assertAlmostEqual(min(1-g*ratios), -max(1-g*ratios), places=11)


if __name__ == "__main__":
    unittest.main(verbosity=2)
