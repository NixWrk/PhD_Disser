"""КО3.8. Проверки математики и передачи данных без решения поля."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import unittest
from unittest.mock import patch
import numpy as np

if __package__:
    from . import prepare as p
else:
    import prepare as p


CASE = "main_140_70"


class Balance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = p.coupling.pd.read_csv(p.BASE/"dynamics8/curves.csv", nrows=p.N+1)
        cls.t = x.time_s.to_numpy()
        cls.b = x[[f"B_{k}_ml" for k in p.flow.EXPORT]].to_numpy()
        cls.q = x[[f"Q_{k}_ml_s" for k in p.flow.FLOWS]].to_numpy()

    def test_trapezoid(self):
        r = p.audit_cycle(self.t, self.b, self.q)
        self.assertAlmostEqual(r["trap_ml"], .00351676129869, places=9)
        self.assertLess(r["chest_trap_ml"], .0002)

    def test_units_and_endpoint(self):
        for t, b, q in ((1000*self.t, self.b, self.q), (self.t, self.b/1000, self.q),
                        (self.t, self.b, self.q/60), (self.t[:-1], self.b[:-1], self.q[:-1])):
            with self.assertRaises(ValueError):
                p.audit_cycle(t, b, q)

    def test_nonfinite_and_nonperiodic(self):
        for bad in (np.nan, np.inf, -1.):
            q = self.q.copy()
            q[32, 0] = bad
            with self.assertRaises(ValueError):
                p.audit_cycle(self.t, self.b, q)
        b = self.b.copy()
        b[-1, :2] += [1., -1.]
        with self.assertRaisesRegex(ValueError, "периодичность"):
            p.audit_cycle(self.t, b, self.q)

    def test_wrong_flows_same_total(self):
        b = self.b.copy()
        b[123, :2] += [1., -1.]
        np.testing.assert_allclose(b.sum(1), 4835., rtol=0, atol=1e-7)
        with self.assertRaisesRegex(ValueError, "интеграла"):
            p.audit_cycle(self.t, b, self.q)

    def test_invalid_fractions(self):
        for x in (-1., 5000., 5001., np.nan):
            b = self.b[:-1, 0].copy()
            b[123] = x
            with self.assertRaises(ValueError):
                p.mixture(b, "lung", "fricke")

    def test_range_from_inverted_law(self):
        b = self.b[:-1, 0]
        g = (b-b.mean())/np.ptp(b)
        for law in p.LAWS:
            _, row = p.mixture(b, "lung", law)
            for factor in (.999, 1.001):
                trial = b.mean()+factor*row["max_span_ml"]*g
                lo, hi = p.bounds("lung")
                if trial.min() < 0:
                    # При последовательном соединении первой достигается граница B = 0.
                    self.assertEqual((law, factor), ("series", 1.001))
                    self.assertAlmostEqual(row["max_span_ml"], row["capacity_sup_ml"])
                    with self.assertRaises(ValueError):
                        p.mixture(trial, "lung", law)
                    continue
                extreme = [p.coupling.effective(row["host_rho"], p.coupling.BLOOD,
                           x/row["W_ml"], law) for x in (trial.min(), trial.max())]
                self.assertEqual(all(lo <= r <= hi for r in extreme), factor < 1)

    def test_outside_deep_and_trend(self):
        for j, x in ((0, 9.), (0, 17.01), (0, 30.), (0, 100.), (1, 1.99), (2, 42.), (3, 3.1)):
            rho = np.array([[11., 2.5, 23., 2.5]]*3)
            rho[1, j] = x
            with self.assertRaises(ValueError):
                p.validate_rho(rho)
        self.assertEqual(p.validate_rho(np.array([[17., 2., 23., 3.]])), ["arm", "lung", "soft"])

    def test_changed_source(self):
        with patch.dict(p.PINS, {"link8.py": "0"*64}):
            with self.assertRaisesRegex(ValueError, "источник"):
                p.sources()


class Series(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = p.prepare()
        cls.full = p.forward(CASE)
        cls.v = [1000.]*4+[3000., 5000., 1., 1., 2000.]

    def test_coverage(self):
        r = self.report
        self.assertEqual(set(r["cases"]), set(p.CASES))
        self.assertEqual(len(r["cases"]), 8)
        self.assertEqual(len(r["active_sets"]), 16)
        self.assertEqual(r["measured"]["used_recordings"], 0)
        self.assertEqual(r["measured"]["metadata_rows"], 58)
        self.assertLess(r["link_error_1000_dln"], 1e-9)
        self.assertFalse(r["transfer_approved"])

    def test_all_refusals(self):
        for case in self.report["cases"].values():
            rows = case["regions"]
            for law in p.LAWS:
                bad, edge = rows[law+"_low_min"], rows[law+"_low_max"]
                self.assertEqual(bad["outside"], 1599)
                self.assertIsNone(bad["max_span_ml"])
                self.assertEqual(edge["outside"], 0)
                self.assertAlmostEqual(edge["span_B_ml"], edge["max_span_ml"], places=8)

    def test_corrupted_archive(self):
        path = p.folder(p.sources())/(CASE+".npz")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            p._read(path, "0"*64)

    def test_absolute_and_delta(self):
        f = self.full
        self.assertEqual(f.time_s.shape, (1600,))
        self.assertEqual(f.time_s[-1], .7995)
        self.assertFalse(f.info["measured"])
        self.assertEqual(f.B_ml.shape, (1600, 12))
        self.assertEqual(f.rho_ohm_m.shape, (1600, 4))
        np.testing.assert_allclose(f.f*p.W, f.B_ml[:, :4])
        np.testing.assert_allclose(f.delta_f*p.W, f.B_ml[:, :4]-f.B_ml[0, :4], atol=1e-12)
        np.testing.assert_allclose(f.sigma_s_m*f.rho_ohm_m, 1.)
        np.testing.assert_allclose(f.delta_rho_ohm_m, f.rho_ohm_m-f.rho_ohm_m[0])
        np.testing.assert_allclose(np.exp(f.delta_ln_rho), f.rho_ohm_m/f.rho_ohm_m[0])
        self.assertLess(f.rho_ohm_m[0, 0], 11.)
        self.assertTrue((np.diff(f.rho_ohm_m, axis=0)*np.diff(f.f, axis=0) <= 0.).all())

    def test_frozen_single_pair_joint(self):
        zero = p.forward(CASE, active=())
        self.assertFalse(zero.delta_rho_ohm_m.any())
        for active in (("soft",), ("soft", "fat"), ("lung", "fat", "arm")):
            s = p.forward(CASE, active=active)
            np.testing.assert_array_equal(s.B_ml, self.full.B_ml)
            for j, k in enumerate(p.TISSUES):
                expected = self.full.delta_rho_ohm_m[:, j] if k in active else 0.
                np.testing.assert_array_equal(s.delta_rho_ohm_m[:, j], expected)

    def test_common_and_local_lags(self):
        f = self.full
        common = p.forward(CASE, hypothesis="common")
        u, v = common.delta_ln_rho[:, 1:3].T
        np.testing.assert_allclose(u/np.ptp(u), v/np.ptp(v), atol=1e-10)
        self.assertAlmostEqual(np.ptp(v), np.ptp(f.delta_ln_rho[:, 2]))
        for kind, expected in (("fat_10ms", (0, 20)), ("soft_then_fat", (20, 40)),
                              ("fat_then_soft", (40, 20))):
            s = p.forward(CASE, hypothesis=kind)
            np.testing.assert_array_equal(s.B_ml, f.B_ml)
            for j, lag in enumerate(expected, 1):
                np.testing.assert_array_equal(s.rho_ohm_m[:, j], np.roll(f.rho_ohm_m[:, j], lag))

    def test_decimation_after_shift_and_reference(self):
        for dt in (-40, -5, 5, 40):
            s = p.forward(CASE, shift_ms=dt, step_ms=10)
            self.assertEqual(len(s.time_s), 80)
            idx = (np.arange(0, 1600, 20)-2*dt) % 1600
            np.testing.assert_array_equal(s.B_ml, self.full.B_ml[idx])
            np.testing.assert_array_equal(s.rho_ohm_m, self.full.rho_ohm_m[idx])
            self.assertFalse(s.delta_rho_ohm_m[0].any())

    def test_mixed_law(self):
        mixed = p.forward(CASE, "mixed")
        parallel = p.forward(CASE, "parallel")
        np.testing.assert_array_equal(mixed.rho_ohm_m[:, 2], parallel.rho_ohm_m[:, 2])
        for j in (0, 1, 3):
            np.testing.assert_array_equal(mixed.rho_ohm_m[:, j], self.full.rho_ohm_m[:, j])

    def test_refusals(self):
        for kwargs in (dict(active=("arm", "arm")), dict(active=("aorta",)), dict(scenario="low_min"),
                       dict(hypothesis="unknown"), dict(step_ms=5), dict(shift_ms=45),
                       dict(device="other"), dict(frequency_hz=50000), dict(scenario="edge_fricke")):
            with self.assertRaises(ValueError):
                p.forward(CASE, **kwargs)
        with self.assertRaises(ValueError):
            p.forward("other")
        edge = p.forward(CASE, "edge_fricke", allow_boundary=True)
        self.assertEqual(edge.info["edges"], ["lung"])
        self.assertEqual(edge.rho_ohm_m[:, 0].min(), p.limits.anchor[1])

    def test_static_order_and_volume(self):
        probe = p.static_probe(self.full, self.v, assume_uniform_arm=True)
        self.assertTrue(probe["stock_preserved"])
        self.assertFalse(probe["transfer_approved"])
        x = probe["rho9_ohm_m"]
        np.testing.assert_array_equal(x[:, [5, 4, 8, 0]], self.full.rho_ohm_m)
        for j in (1, 2, 3):
            np.testing.assert_array_equal(x[:, j], x[:, 0])
        np.testing.assert_array_equal(x[:, 6], p.limits.anchor[2])
        np.testing.assert_array_equal(x[:, 7], p.limits.anchor[3])
        v = self.v.copy()
        v[5] *= .9
        scaled = p.static_probe(self.full, v, assume_uniform_arm=True)
        self.assertFalse(scaled["stock_preserved"])
        np.testing.assert_allclose(scaled["implied_gap_ml"]["lung"], -.1*self.full.B_ml[:, 0])

    def test_no_arm_or_moving_mask(self):
        with self.assertRaises(ValueError):
            p.static_probe(self.full, self.v)
        absent = [0]*4+self.v[4:]
        for v in (absent, self.v[1:], [self.v]*2, [0]+self.v[1:], [np.nan]+self.v[1:]):
            with self.assertRaises(ValueError):
                p.static_probe(self.full, v, assume_uniform_arm=True)
        probe = p.static_probe(p.forward(CASE, active=("lung",)), absent)
        self.assertNotIn("arm", probe["implied_gap_ml"])
        self.assertFalse(probe["stock_preserved"])


if __name__ == "__main__":
    unittest.main()
