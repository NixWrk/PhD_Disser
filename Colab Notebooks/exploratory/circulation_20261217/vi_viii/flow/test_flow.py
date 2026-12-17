"""Проверки модели и передаваемых синтетических примеров."""
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from checks import audit, constant_inflow, delay_interval, ejection, exchange, independent, net, peak_s
from flow import (BRANCHES, EDGES, EXPORT, INCIDENCE, NODES, Parameters,
                  activation, demo_csv, simulate)

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Inputs(unittest.TestCase):
    def test_graph(self):
        self.assertEqual(len(set(EDGES)), 16)
        np.testing.assert_array_equal(INCIDENCE.sum(axis=0), np.zeros(16))
        np.testing.assert_array_equal(net(np.eye(16)), INCIDENCE.T)
        self.assertEqual(np.linalg.matrix_rank(INCIDENCE), len(NODES)-1)

    def test_reject_parameters(self):
        p = Parameters()
        for change in (dict(pr_s=0), dict(rr_s=p.pr_s), dict(lv_delay_s=-0.1),
                       dict(atrial_delay_s=p.pr_s), dict(rv_delay_s=np.nan),
                       dict(lv_delay_s=p.rr_s), dict(rise_s=[0.7]*4), dict(fall_s=[0]*4),
                       dict(active=[1, 1, 1, -1]), dict(passive=[0]*4),
                       dict(initial_excess_ml=[-1]*13), dict(unstressed_ml=[-1]*13),
                       dict(ceiling_ml=[1]*13), dict(resistance=[0]*16),
                       dict(compliance=[np.inf]*9), dict(inertance=(-1, 0)),
                       dict(inertance=(1,)), dict(resistance=np.ones((16, 1)))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(p, **change)

    def test_refuse_numerics(self):
        for bad in (dict(steps=1), dict(steps=80), dict(steps=800.0),
                    dict(max_periods=0), dict(p=Parameters(inertance=(1e-8, 0)))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(**bad)
        with self.assertRaisesRegex(RuntimeError, "Периодичность"):
            simulate(steps=400, max_periods=1)
        p = Parameters()
        # Аорта пересечёт верхний предел уже в первом периоде.
        bound = list(p.ceiling_ml)
        bound[4] = p.unstressed_ml[4] + p.initial_excess_ml[4] + 1
        with self.assertRaisesRegex(ValueError, "Выход запаса"):
            simulate(replace(p, ceiling_ml=bound), steps=400, max_periods=1)

    def test_activation(self):
        p = Parameters()
        t = np.linspace(-p.rr_s, p.rr_s, 1601)
        x = activation(t, p)
        self.assertTrue(np.all((x >= 0) & (x <= 1)))
        np.testing.assert_allclose(x, activation(t + p.rr_s, p), atol=2e-14)
        for i, t0 in enumerate((0.03, 0.02, -0.14, -0.14)):
            a = activation([t0, t0+p.rise_s[i], t0+p.rise_s[i]+p.fall_s[i]], p)
            np.testing.assert_allclose(a[:, i], [0, 1, 0], atol=1e-14)

    def test_rest(self):
        # Одинаковое давление 1 мм рт. ст. при выключенной активации.
        for inertia in ((0, 0), (0.002, 0), (0, 0.001), (0.002, 0.001)):
            p = Parameters(passive=[0.125]*4, active=[0]*4, compliance=[4]*9,
                           initial_excess_ml=[8]*4+[4]*9, inertance=inertia)
            c = simulate(p, steps=200, max_periods=1)
            self.assertEqual(audit(c)["drift_ml"], 0)
            self.assertTrue((c.pressure_mmhg == 1).all())
            self.assertFalse(c.flow_ml_s.any())
            self.assertFalse(c.transfer_ml.any())
            with self.assertRaises(ValueError):
                ejection(c, "AV")
            with self.assertRaises(ValueError):
                peak_s(c, "fat")

    def test_exchange_limits(self):
        # Из желудочков ушло по 40 мл, предсердия получили суммарно 20 мл.
        self.assertAlmostEqual(constant_inflow(-60, 0.16, 0.8, 0.16), -40)
        for t in (0, -0.1, 0.64, 0.8, np.nan):
            with self.assertRaises(ValueError):
                constant_inflow(-60, t, 0.8, 0.16)
        self.assertGreater(abs(constant_inflow(-1, 0.639999, 0.8, 0.16)), 1e5)

    def test_delay_bounds(self):
        np.testing.assert_allclose(delay_interval(0.02, (0.006, 0.006)), [0.014, 0.014])
        np.testing.assert_allclose(delay_interval(0.02, (0.004, 0.008)), [0.012, 0.016])
        self.assertEqual(delay_interval(0.02), (0, 0.02))
        for bad in ((-0.01, 0), (0.03, None), (0.005, 0.001), (0, np.inf)):
            with self.assertRaises(ValueError):
                delay_interval(0.02, bad)


class CycleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = simulate()

    def test_mass_and_flows(self):
        c = self.c
        stats = audit(c)
        self.assertLess(stats["drift_ml"], 1e-7)
        self.assertGreater(stats["chest_range_ml"], 1)
        self.assertLess(stats["trapezoid_ml"], 0.01)
        self.assertTrue((c.flow_ml_s[:, :4] >= 0).all())
        self.assertLess(c.flow("venous").min(), 0)
        v = c.transfer_ml.sum(axis=0)
        self.assertLess(np.ptp(v[:8]), 1e-6)
        np.testing.assert_allclose(v[8:12], v[12:], atol=1e-7, rtol=0)
        self.assertAlmostEqual(v[8:12].sum(), v[1], places=6)
        for k in BRANCHES:
            self.assertGreater(np.ptp(c.stock(k)), 0)

    def test_corruption(self):
        c = self.c
        for field, where, value in (("transfer_ml", (1, 5), 1.0),
                                    ("flow_ml_s", (4, 1), -0.1), ("flow_ml_s", (2, 8), 0),
                                    ("pressure_mmhg", (3, 5), 500),
                                    ("time_s", 5, 0), ("blood_ml", (3, 5), np.nan),
                                    ("blood_ml", (3, 5), -1)):
            data = getattr(c, field).copy()
            data[where] = value
            with self.subTest(field=field), self.assertRaises((ValueError, ArithmeticError)):
                audit(replace(c, **{field: data}))
        crossed = c.transfer_ml.copy()
        crossed[20, 2] = 0.01
        with self.assertRaises(ValueError):
            exchange(replace(c, transfer_ml=crossed))

    def test_independent(self):
        diff = independent(self.c)
        self.assertLess(diff["max_B_ml"], 0.01)
        self.assertLess(diff["max_Q_ml_s"], 1)
        self.assertLess(diff["reference_balance_ml"], 1e-7)

    def test_exchange(self):
        c = self.c
        m = exchange(c)
        self.assertLess(m["gain_balance_ml"], 1e-7)
        self.assertLess(m["four_balance_ml"], 1e-7)
        self.assertAlmostEqual(m["dLV_ml"], m["dRV_ml"], places=6)
        self.assertGreater(abs(m["partial_dLV_ml"]-m["partial_dRV_ml"]), 1)
        self.assertGreater(abs(m["predicted_gain_ml"]-m["gain_ml"]), 1)
        self.assertLess(m["error_dLV_ml"], -1)
        for k, delay in (("AV", c.params.lv_delay_s), ("PV", c.params.rv_delay_s)):
            self.assertGreater(c.time_s[ejection(c, k)[0]], delay)
        self.assertGreater(peak_s(c, "aorta"), c.time_s[ejection(c, "AV")[0]])

    def test_demo(self):
        c = self.c
        rows = read("demo.csv")
        keys = ["time_s"] + ["B_"+k+"_ml" for k in EXPORT]
        self.assertEqual(list(rows[0]), keys)
        self.assertEqual(len(rows), len(c.time_s))
        values = np.array([[float(row[k]) for k in keys] for row in rows])
        self.assertTrue(np.all(np.diff(values[:, 0]) > 0))
        np.testing.assert_allclose(values[:, 0], c.time_s, atol=1e-15, rtol=0)
        np.testing.assert_allclose(values[:, 1], c.stock("pul_art")+c.stock("pul_vein"))
        np.testing.assert_allclose(values[:, 1:].sum(axis=1), 4835, atol=1e-7, rtol=0)
        actual = np.loadtxt(demo_csv(c).splitlines(), skiprows=1, delimiter=",")
        np.testing.assert_allclose(values, actual, rtol=0, atol=1e-8)


class PublishedExamples(unittest.TestCase):
    def test_series(self):
        data = json.loads((HERE/"results.json").read_text(encoding="utf-8"))
        for name, digest in data["sha256_lf"].items():
            self.assertEqual(sha256((HERE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), digest)
        for var, tol in (("max_B_ml", 0.01), ("max_Q_ml_s", 1)):
            self.assertLess(data["base_vs_fine"][var], tol)
            self.assertLess(data["base_vs_fine"][var], data["coarse_vs_base"][var])
        self.assertLess(data["delay_exchange_B_ml"], 1e-5)
        self.assertLess(data["delay_exchange_Q_ml_s"], 1e-4)
        self.assertLess(data["equal_RC_ml"], 1e-7)
        self.assertGreater(data["max_swap_ml"], 1)
        for effect in data["interactions"].values():
            self.assertGreater(effect["LV"]["max_interaction_ml"], 0)
        cases = {r["case"]: r for r in read("scenarios.csv")}
        self.assertEqual(len(cases), 15)
        self.assertNotEqual(cases["fixed_s"]["AV_open_s"], cases["fixed_fraction"]["AV_open_s"])
        self.assertEqual(cases["equal_RC"]["soft_peak_s"], cases["equal_RC"]["fat_peak_s"])
        for case in cases.values():
            self.assertLess(float(case["integral_ml"]), 1e-7)
            self.assertLess(float(case["valve_spread_ml"]), 1e-6)
        self.assertEqual(len(read("stocks.csv")), 13)
        self.assertEqual(len(read("flows.csv")), 16)
        for r in read("exchange.csv"):
            self.assertLess(float(r["error_dLV_ml"]), -1)


if __name__ == "__main__":
    unittest.main()
