"""Численные проверки VIII. Одна команда без записи файлов."""
import os
from dataclasses import replace
import sys
import unittest

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
if __package__:
    from . import model
else:
    import model

flow, prepare, peak = model.flow, model.prepare, model.peak
LAGS = {"soft_in": 10, "fat_in": 20}


class Causality(unittest.TestCase):
    def test_signed_packets(self):
        # Два встречных импульса, ранний приток запрещён.
        q = np.repeat(np.array([0., 0., 4., -3., 0., 0., 0.])[:, None], 4, axis=1)
        f, r, fa, ra, path = model._line(q, 2, .5)
        np.testing.assert_allclose(f-r, [2, -1.5, 0, 0, 0])
        np.testing.assert_allclose(fa-ra, [0, 0, 2, -1.5, 0])
        np.testing.assert_allclose(path, [0, 2, 3.5, 1.5, 0, 0], atol=1e-14)
        # Внутри шага при перемене знака чистый расход нулевой, путь заполнен.
        q[2] = [6, -3, -3, 6]
        self.assertAlmostEqual(model._line(q, 2, .5)[-1][1], 2.)

    def test_partial_prefix(self):
        a = model.simulate(LAGS, startup_steps=15)
        b = model.simulate(LAGS, startup_steps=80)
        np.testing.assert_array_equal(a.nodes_ml, b.nodes_ml[:16])
        np.testing.assert_array_equal(a.transit_ml, b.transit_ml[:16])
        for k, delay in b.lag_steps.items():
            j = flow.FLOWS.index(k)
            self.assertTrue(np.all(b.target_ml[:delay, j] == 0))
            self.assertGreater(b.target_ml[delay, j], 0)
            np.testing.assert_allclose(b.target_ml[delay:, j], b.source_ml[:-delay, j],
                                       rtol=0, atol=1e-15)
        self.assertFalse(a.interval(0, 15)["complete_rr"])
        self.assertGreater(a.transit_ml[-1].sum(), 0)
        with self.assertRaises(ValueError):
            model.pulse(a, b)
        for span in ((-1, 15), (3, 3), (10, 4), (0, 16)):
            with self.assertRaises(ValueError):
                a.interval(*span)

    def test_reverse_and_shared_nodes(self):
        excess = list(flow.Parameters().initial_excess_ml)
        excess[flow.NODES.index("sys_art")] = 10
        p = replace(flow.Parameters(), initial_excess_ml=excess, inertance=(0, 0))
        c = model.simulate(dict.fromkeys(model.OWNER, 5), p, startup_steps=80)
        j = flow.FLOWS.index("soft_in")
        self.assertLess(c.target_ml[0, j], 0)
        self.assertEqual(c.source_ml[0, j], 0)
        self.assertAlmostEqual(c.source_ml[10, j], c.target_ml[0, j])
        np.testing.assert_allclose(c.B_ml.sum(axis=1), c.nodes_ml[0].sum(), atol=1e-9, rtol=0)
        lung = c.nodes_ml[:, [flow.NODES.index(k) for k in ("pul_art", "pul_vein")]].sum(axis=1)
        np.testing.assert_allclose(c.B_ml[:, 0], lung+c.transit_ml[:, list(c.lag_steps).index("pulmonary")])

    def test_refusals(self):
        for bad in ({"soft": 1}, {"AV": 1}, {"fat_in": -1}, {"fat_in": .25},
                    {"fat_in": np.nan}, {"arm_in": 801}, {"soft_out": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                model.simulate(bad)
        with self.assertRaises(RuntimeError):
            model.simulate(LAGS, steps=400, max_periods=1)


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for module, name in ((flow, "flow/flow.py"), (prepare, "pulse8/prepare.py"),
                             (prepare.coupling, "coupling.py"),
                             (prepare.coupling.laws, "../../physiology_20261216/mixing.py"),
                             (prepare.limits, "../../scorpion_20261214/limits.py")):
            if model.Path(module.__file__).resolve() != (model.BASE/name).resolve():
                raise ImportError("Иной источник " + name)
        for path, digest in {
            "flow/flow.py": "6d60745da7af87c23977d378af86015a8ee07c124675de03785ac3e34e9c9b5c",
            "pulse8/prepare.py": "05cd8f083869f8bc7fb489e654540d1ec7d4c9207fc71fb6144b987b7c3e2ca9",
            **{name: prepare.PINS[name] for name in ("flow/demo.csv", "coupling.py",
               "../../physiology_20261216/mixing.py", "../../scorpion_20261214/limits.py")}
        }.items():
            if prepare.digest(model.BASE/path, lf=True) != digest:
                raise ValueError("Изменилась версия " + path)
        cls.zero = model.simulate(dict.fromkeys(LAGS, 0))
        cls.late = model.simulate(LAGS)
        cls.coarse = model.simulate(LAGS, steps=800)

    def test_zero_flow(self):
        data = np.genfromtxt(model.BASE/"flow/demo.csv", delimiter=",", names=True)
        for j, name in enumerate(flow.EXPORT):
            self.assertLess(peak(data[f"B_{name}_ml"]-self.zero.B_ml[:, j]), 1e-9)
        self.assertEqual(self.zero.transit_ml.shape[1], 0)
        self.assertLess(peak(data["time_s"]-self.zero.time_s), 1e-12)

    def test_history_and_grid(self):
        c = self.late
        for name, k in c.lag_steps.items():
            j = flow.FLOWS.index(name)
            np.testing.assert_array_equal(c.arrival_ml_s[k:, j], c.departure_ml_s[:-k, j])
            self.assertGreater(c.arrival_ml_s[0, j], 0)
            np.testing.assert_allclose(c.arrival_ml_s[:k, j], c.departure_ml_s[-k-1:-1, j],
                                       atol=1e-5, rtol=0)
        self.assertLess(peak(c.B_ml[::2]-self.coarse.B_ml), .01)
        self.assertLess(peak(c.Q_ml_s[::2]-self.coarse.Q_ml_s), 1.)
        self.assertLess(peak(c.transit_ml[::2]-self.coarse.transit_ml), .01)
        for j in (1, 2):
            self.assertLess(peak(c.B_ml[::2, j]-self.coarse.B_ml[:, j]),
                            peak(c.B_ml[:, j]-self.zero.B_ml[:, j]))

    def test_window(self):
        c = self.late
        self.assertTrue(c.interval(0, 1600)["complete_rr"])
        w = c.interval(180, 420)
        self.assertFalse(w["complete_rr"])
        self.assertAlmostEqual(sum(w["delta_ml"].values()), 0., places=8)
        self.assertGreater(abs(w["delta_transit_ml"]), 1.e-3)
        self.assertAlmostEqual((c.nodes_ml[420]-c.nodes_ml[180]).sum(), -w["delta_transit_ml"])
        for tissue in ("soft", "fat"):
            v = c.target_ml[180:420, flow.FLOWS.index(tissue+"_in")]
            u = c.source_ml[180:420, flow.FLOWS.index(tissue+"_out")]
            self.assertAlmostEqual(w["delta_ml"][tissue], (v-u).sum(), places=10)

    def test_pulse8(self):
        for law in prepare.LAWS:
            a = model.pulse(self.zero, self.zero, law)
            b = model.pulse(self.late, self.zero, law)
            self.assertEqual(a.info["host_ohm_m"], b.info["host_ohm_m"])
            self.assertEqual(b.info["edges"], [])
            np.testing.assert_allclose(b.f*prepare.W, b.B_ml[:, :4], atol=1e-10, rtol=0)
            for i, key in enumerate(prepare.TISSUES):
                expected = prepare.mixture(a.B_ml[:, i], key, law)[0]
                self.assertLess(peak(expected-a.rho_ohm_m[:, i]), 1e-10)
            self.assertGreater(peak(b.delta_rho_ohm_m-a.delta_rho_ohm_m), 1e-8)
        with self.assertRaises(ValueError):
            model.pulse(self.late, self.late)
        with self.assertRaises(ValueError):
            model.pulse(self.coarse, self.zero)
        broken = self.late.B_ml.copy()
        broken[:, flow.EXPORT.index("sys_art")] += self.late.transit_ml.sum(axis=1)
        with self.assertRaises(ValueError):
            model.pulse(replace(self.late, B_ml=broken), self.zero)


def report():
    a, b, low = Comparison.zero, Comparison.late, Comparison.coarse
    data = np.loadtxt(model.BASE/"flow/demo.csv", delimiter=",", skiprows=1)
    print("Контроль flow, мл", peak(data[:, 1:]-a.B_ml))
    print("Шаг 1 и 0,5 мс, мл и мл/с", peak(low.B_ml-b.B_ml[::2]), peak(low.Q_ml_s-b.Q_ml_s[::2]))
    print("По областям", prepare.TISSUES)
    print("Шаг 1 и 0,5 мс, мл", np.max(abs(low.B_ml[:, :4]-b.B_ml[::2, :4]), axis=0))
    for c in (a, b):
        print("Задержки, мс", {k: v*prepare.DT_MS for k, v in c.lag_steps.items()},
              "Периодов", c.periods, c.errors)
        print(prepare.audit_cycle(c.time_s, c.B_ml, c.Q_ml_s))
        print("Максимум в пути, мл", c.transit_ml.sum(axis=1).max())
        print("Размах, мл", np.ptp(c.B_ml[:-1, :4], axis=0))
        window = c.interval(180, 420)
        print("90–210 мс, ΔB, мл", [window["delta_ml"][k] for k in prepare.TISSUES],
              "В пути, мл", window["delta_transit_ml"])
    print("Максимум |ΔB| между расчётами, мл", np.max(abs(a.B_ml[:, :4]-b.B_ml[:, :4]), axis=0))
    for law in prepare.LAWS:
        d = model.pulse(b, a, law).delta_rho_ohm_m-model.pulse(a, a, law).delta_rho_ohm_m
        print(law, "максимум |Δρ с задержкой − Δρ контроля|, Ом·м", np.max(abs(d), axis=0))


if __name__ == "__main__":
    result = unittest.main(exit=False).result
    if not result.wasSuccessful():
        sys.exit(1)
    if hasattr(Comparison, "coarse"):
        report()
