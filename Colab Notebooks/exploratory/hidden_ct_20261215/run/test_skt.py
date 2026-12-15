"""Run with python -B test_skt.py -v. Public results and independent LP tests."""

import csv
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from inverse import interval, distance, solve


def read(name):
    with (Path(__file__).parent / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Tests(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(20261215)
        for m in (1, 2):
            for i in range(60):
                a = rng.normal(size=(m, 8))
                b = np.sort(rng.uniform(-1, 1, (8, 2)), axis=1)
                if i % 4 == 0:
                    b[1:] = 0
                if i % 5 == 0:
                    a[0] = 0
                y = a @ b.mean(1) + rng.normal(size=m) * (i % 3)
                t = rng.random(m) if i % 2 else np.zeros(m)
                iv = interval(a, b, y, t)
                outcomes = []
                for sign in [1, -1]:
                    sol = linprog(
                        sign * np.eye(8)[0],
                        A_ub=np.vstack([a, -a]),
                        b_ub=np.r_[y + t, -y + t],
                        bounds=b,
                        method="highs",
                    )
                    self.assertEqual(sol.success, iv is not None)
                    if sol.success:
                        outcomes.append(sol.x[0])
                if outcomes:
                    np.testing.assert_allclose(iv, outcomes, atol=1e-8, rtol=0)
                c = np.r_[np.zeros(8), 1.0]
                sol = linprog(
                    c,
                    A_ub=np.column_stack([np.vstack([a, -a]), -np.ones(2 * m)]),
                    b_ub=np.r_[y, -y],
                    bounds=[*b, (0, None)],
                    method="highs",
                )
                self.assertAlmostEqual(sol.fun, distance(a, b, y), places=7)

    def test_extra_inputs_rejected(self):
        with self.assertRaises(AssertionError):
            solve([dict(A=[[1]], box=[[-1, 1]], tau=0, y=[0], labels=[1])])
        self.assertIsNone(interval([[1]], [[0, 1]], [3], 1))
        self.assertEqual(interval([[1]], [[0, 1]], [1], 0), [1.0, 1.0])

    def test_masks_and_steps(self):
        a = read("coverage")
        self.assertEqual(
            [int(r["pct"]) for r in a], [14, 23, 33, 43, 53, 62, 72, 82, 92, 1, 11, 21]
        )
        self.assertTrue(all(r["H_edge"] == "1" and r["LV_edge"] == "0" for r in a))
        self.assertLess(max(abs(float(r["mesh_minus_mask_ml"])) for r in a), 0.03)
        self.assertEqual(len(read("finite_difference")), 6)
        for x in read("finite_difference"):
            self.assertEqual(int(x["same_sign"]), 1)
            self.assertLess(abs(float(x["difference"]) / float(x["direct"])), 0.1)
        self.assertTrue(all(float(r["residual"]) < 1e-7 for r in read("field_checks")))

    def test_exact_witness(self):
        s = [r for r in read("sensitivity") if r["case"] == "native" and r["step"] == "main"]
        cols = ["V_ml", "x_mm", "y_mm", "z_mm", "lnH", "lnS", "lnL", "lnF"]
        a = np.array([[float(r[k]) for k in cols] for r in s])
        tab = read("witness")
        for r in tab:
            x = np.array([float(r[k]) for k in cols])
            self.assertTrue(
                (abs(x) <= np.array([60, 3, 3, 3, 0, 0.001, 0.001, 0.001]) + 1e-10).all()
            )
            self.assertGreaterEqual(x[6], 0)
            np.testing.assert_allclose(a @ x, [float(r["yT"]), float(r["yB"])], atol=1e-7, rtol=0)
        self.assertEqual([float(r["g_ml"]) for r in tab[:4]], [-30, 30, -30, 30])
        pair = read("nonlinear")
        self.assertLess(max(float(r["max_error"]) for r in pair), 0.01)
        self.assertLess(float(pair[0]["g_ml"]), 0)
        self.assertGreater(float(pair[1]["g_ml"]), 0)

    def test_held_out(self):
        tab = read("errors")
        for r in tab:
            self.assertNotEqual(int(r["start"]), 92)
            if int(r["accepted"]):
                ref = float(r["reference_ml"])
                est = float(r["estimate_ml"])
                self.assertAlmostEqual(est - ref, float(r["error_ml"]), places=7)
                self.assertEqual(int(r["opposite"]), int(est * ref < 0))
            else:
                self.assertEqual(r["estimate_ml"], "")
                self.assertGreater(float(r["min_tau_mohm"]), float(r["tau_mohm"]))
        stats = read("summary")
        for row in stats:
            subset = [
                r for r in tab if all(r[k] == row[k] for k in ["rr", "version", "law", "variant"])
            ]
            err = np.array([float(r["error_ml"]) for r in subset if r["accepted"] == "1"])
            self.assertEqual(len(subset), int(row["attempts"]))
            self.assertEqual(len(subset) - len(err), int(row["rejected"]))
            if len(err):
                self.assertAlmostEqual(np.sqrt(np.mean(err**2)), float(row["RMSE_ml"]), places=7)
                self.assertAlmostEqual(np.mean(abs(err)), float(row["MAE_ml"]), places=7)
        both = {
            r["variant"]: r
            for r in stats
            if r["rr"] == "2" and r["version"] == "v2" and r["law"] == "half"
        }
        self.assertEqual(both["native_move_TB"]["RMSE_ml"], both["zero"]["RMSE_ml"])
        self.assertEqual(int(both["native_onlyV_TB"]["rejected"]), 1)
        self.assertEqual(float(both["exact"]["mean_width_ml"]), 60.0)
        self.assertIn("otherAnchor3", both)

    def test_midpoint(self):
        tab = [
            r
            for r in read("prior")
            if r["shape"] == "sphere" and r["motion"] == "0" and r["limit_ml"] == "90"
        ]
        self.assertEqual(len(tab), 2)
        for r in tab:
            self.assertLess(abs(float(r["err_ml"])), 0.46)
            self.assertGreater(float(r["high_ml"]) - float(r["low_ml"]), 35.0)
        extra = [r for r in read("extra_information") if r["condition"] == "knownXYZ_soft"]
        self.assertGreater(float(extra[0]["low_ml"]), -12.58)
        self.assertLess(float(extra[1]["LV_width_ml"]), 6)

    def test_measurement(self):
        qc = read("signal_qc")
        self.assertEqual(
            [x["status"] for x in qc], ["spread", "single", "holdout", "single", "artifact"]
        )
        self.assertEqual([x["n"] for x in qc if x["n"]], ["9", "7"])
        self.assertGreater(float(qc[-1]["max_span_ohm"]), 2)
        obs = [r for r in read("comparison") if r["rr"] == "2" and r["delay_ms"] == "0"]
        self.assertEqual(len(obs), 2)
        self.assertTrue(all(int(r["match_both"]) == 0 for r in obs))
        self.assertLess(float(obs[1]["hold_T"]) * float(obs[1]["calc_T"]), 0)


if __name__ == "__main__":
    unittest.main()
