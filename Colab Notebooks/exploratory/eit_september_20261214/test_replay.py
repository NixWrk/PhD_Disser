"""Regression checks on the numerical claims; no private data required."""
import csv
from pathlib import Path
import unittest

ROOT = Path(__file__).parent


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Replay(unittest.TestCase):
    def test_summary_is_not_an_extra_fitted_tissue(self):
        import render
        data = render.read_author(ROOT / "reference")
        for model, frames in data.items():
            groups = (r for r in read("reference/lung_groups")
                      if r["model"] == model and r["group"] == "lungs all")
            render.add_whole_lung(frames, groups)
            for f in frames:
                self.assertTrue(f["regions"]["lungs_all"]["derived"])
                self.assertFalse(f["regions"]["lungs_all"]["free"])
        self.assertAlmostEqual(data["base"][-1]["regions"]["lungs_all"]["rho_ohm_m"], 16.45428, places=5)
        html, paired = render.render()
        self.assertTrue(paired)
        self.assertIn("Лёгкие в целом", html)

    def test_reference(self):
        rows = read("standalone")
        self.assertEqual(len({(r["record"], r["step"], r["compartment"]) for r in rows}), 40)
        self.assertEqual(len(rows), 40)
        for r in rows:
            self.assertLess(abs(float(r["rho_diff_ohm_m"])), 1e-8)
            self.assertLess(abs(float(r["volume_ml"])-float(r["ref_volume_ml"])), 1e-6)
            if int(r["free"]):
                self.assertLess(abs(float(r["diff_delta_rho_ohm_m"])), 1e-8)
                delta = float(r["delta_rho_ohm_m"])
                self.assertAlmostEqual(delta, float(r["swing_rho_pct"])*float(r["rho_ohm_m"])/100, places=10)
                self.assertEqual(int(r["positive_pairs"]), int(r["beats"]) if delta>0 else 0)
            else:
                self.assertEqual(r["compartment"], "bones")
                self.assertEqual(r["delta_rho_ohm_m"], "")
                self.assertEqual(float(r["rho_ohm_m"]),50)

    def test_records(self):
        quality = read("standalone_quality")
        self.assertEqual([int(q["frame"]) for q in quality], [204,82,281,462,659,854,1029,1208])
        self.assertEqual([int(q["beats"]) for q in quality], [15,8,7,7,8,8,7,8])
        self.assertEqual([int(q["converged"]) for q in quality], [0]+[1]*7)
        for q in quality:
            for k in ("pulse_res_pct","gn_residual_pct","plain_pct","noise_pct"):
                self.assertLess(abs(float(q[k])-float(q["ref_"+k])),1e-7)
            self.assertLess(max(float(q[x]) for x in ("rel_v","rel_j","max_delta_diff")),1e-8)

    def test_timing(self):
        a,b = read("standalone"),read("comparison")
        for r,t in zip(a,b,strict=True):
            for key in ["record","step","frame","compartment","rho_ohm_m"]:
                self.assertEqual(r[key],t[key])
        self.assertEqual({r["step"] for r in b if r["free"]=="1" and abs(float(r["diff_delta_rho_ohm_m"]))>1e-6},{"1"})
        delta = [r for r in read("timing_check") if r["step"]=="1"]
        self.assertEqual(len(delta),4)
        for r in delta:
            self.assertEqual((r["best_pair_ordinal"],r["best_extremum"],r["best_shift"]),("6","max","-1"))

    def test_lungs(self):
        rows = read("standalone")
        groups = read("standalone_lungs")
        for group in groups:
            lung = [r for r in rows if r["step"]==group["step"] and r["compartment"].startswith("lungs_")]
            def rho(pulse):
                return sum(float(r["volume_ml"]) for r in lung) / sum(
                    float(r["volume_ml"])/(float(r["rho_ohm_m"])+pulse*float(r["delta_rho_ohm_m"])) for r in lung)
            self.assertAlmostEqual(rho(0), float(group["ref_rho_ohm_m"]),places=8)
            self.assertAlmostEqual(rho(1)-rho(0), float(group["delta_rho_ohm_m"]),places=8)

    def test_damping(self):
        rows=read("damping")
        self.assertEqual(len(rows),16)
        for r in rows:
            self.assertEqual(float(r["end_weighted_norm"])<float(r["start_weighted_norm"]),r["derivative"]=="2")


if __name__=="__main__":
    unittest.main()
