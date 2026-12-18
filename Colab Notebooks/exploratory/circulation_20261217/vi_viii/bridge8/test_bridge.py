"""Численный пример, независимые тождества и отказы. Только синтетика."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge8.bridge import Volumes, _check_transit, cycle, from_counts, p, transfer
from bridge8.example import ASSUMPTIONS, CASE, example, fixture


def apply(x, v, **kw):
    return transfer(x, Volumes(x.time_s, v), **ASSUMPTIONS, **kw)


class Balance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = cycle(CASE)
        cls.m = from_counts(**fixture(cls.x))
        cls.v = cls.m.volume_ml
        cls.out = apply(cls.x, cls.v)

    def test_numeric(self):
        y = self.out
        i = int(np.argmin(y.volume_ml[:, 7]))
        self.assertAlmostEqual(y.time_s[i], .228)
        self.assertEqual(y.volume_ml[i, 7], 319.796875)
        self.assertEqual(y.volume_ml[i, 4], 3096.203125)
        self.assertAlmostEqual(y.B9_ml[i, 4], 68.4967208134)
        self.assertAlmostEqual(y.f9[i, 4], .0221228124, places=10)
        self.assertAlmostEqual(y.rho9_ohm_m[i, 4], 2.7649790748)
        self.assertAlmostEqual(y.copied_f_error_ml[i, 1], 2.1965328648)
        self.assertLessEqual(p.peak(y.residual_heart_ml - y.residual_heart_ml[0]), 32/4096)
        self.assertFalse(y.info["transfer_approved"])

    def test_eight_cycles(self):
        errors, copied = [], []
        for case in p.CASES:
            x = cycle(case)
            y = transfer(x, from_counts(**fixture(x)), **ASSUMPTIONS)
            self.assertEqual((y.info["policy"], y.info["points"]), ("soft", 4096))
            self.assertLessEqual(p.peak(y.residual_heart_ml - y.residual_heart_ml[0]), 32/4096)
            errors.append(y.info["total_error_ml"])
            copied.append(p.peak(y.copied_f_error_ml))
        self.assertEqual(len(errors), 8)
        self.assertLessEqual(max(errors), 1e-7)
        self.assertAlmostEqual(max(copied), 2.19664107076)

    def test_once_only(self):
        b, y = self.x.B_ml, self.out
        z = y.f9 * self.v
        np.testing.assert_allclose(z[:, :4].sum(1), b[:, 3], atol=1e-12, rtol=0)
        np.testing.assert_allclose(z[:, [5, 4, 8]], b[:, :3], atol=1e-12, rtol=0)
        np.testing.assert_allclose(z[:, 7], b[:, 5:9].sum(1), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(z[:, 6], 0.)
        np.testing.assert_array_equal(y.unmapped_ml["aorta"], b[:, 4])
        np.testing.assert_allclose(z.sum(1) + b[:, 4] + b[:, 9:].sum(1),
                                   4835., atol=1e-7, rtol=0)
        self.assertGreater(np.ptp(z.sum(1)), 0.)
        np.testing.assert_array_equal(y.delta_rho9_ohm_m[:, 6:8], 0.)
        # Независимая симметричная формула на каждом соседнем интервале.
        geom = np.diff(self.v, axis=0) * (y.f9[1:] + y.f9[:-1])/2
        mix = np.diff(y.f9, axis=0) * (self.v[1:] + self.v[:-1])/2
        np.testing.assert_allclose(geom + mix, np.diff(y.B9_ml, axis=0), atol=1e-12, rtol=0)

    def test_static_and_unequal_arms(self):
        v = np.tile(self.v[0], (len(self.v), 1))
        v[:, :4] = v[:, :4].sum(1, keepdims=True) * np.arange(1, 5)/10
        result = apply(self.x, v)
        ref = p.static_probe(self.x, v[0], assume_uniform_arm=True)
        np.testing.assert_array_equal(result.rho9_ohm_m, ref["rho9_ohm_m"])
        np.testing.assert_allclose(result.B9_ml[:, :4], self.x.B_ml[:, 3:4]*np.arange(1, 5)/10)
        np.testing.assert_allclose(result.copied_f_error_ml, 0., atol=1e-12)

    def test_fraction_and_host(self):
        v = self.v.copy()
        v[:, 5] *= .9  # Контроль pulse8.controls
        y = apply(self.x, v)
        np.testing.assert_allclose(y.f9[:, 5], self.x.f[:, 0]/.9)
        np.testing.assert_allclose(y.copied_f_error_ml[:, 0], -.1*self.x.B_ml[:, 0])
        # По проводимости, с прежней матрицей, без подбора новой опоры.
        f = y.f9[:, 5]
        _, meta = p.mixture(self.x.B_ml[:, 0], "lung", "fricke")
        sm, sb = 1/meta["host_rho"], 1/p.coupling.BLOOD
        beta = (sb-sm)/(sb+2*sm)
        np.testing.assert_allclose(1/y.rho9_ohm_m[:, 5], sm*(1+2*beta*f)/(1-beta*f),
                                   atol=1e-13, rtol=0)

    def test_laws_shift_and_fat(self):
        for law in (*p.LAWS, "mixed"):
            with self.subTest(law=law):
                x = cycle(CASE, law, shift_ms=-5, step_ms=10)
                v = from_counts(**fixture(x, 1024)).volume_ml
                # Фиксированный перенос приращения объёма с k5 на k9.
                v[:, 8] += v[:, 4] - v[0, 4]
                v[:, 4] = v[0, 4]
                y = apply(x, v)
                np.testing.assert_array_equal(y.rho9_ohm_m[:, 4], x.rho_ohm_m[:, 1])
                np.testing.assert_allclose(y.f9[:, 8], x.B_ml[:, 2]/v[:, 8])
                actual_law = "parallel" if law == "mixed" else law
                h = p.coupling.matrix_rho(x.rho_ohm_m[0, 2], p.coupling.BLOOD, x.f[0, 2],
                                          actual_law)
                expected = [p.coupling.effective(h, p.coupling.BLOOD, f, actual_law)
                            for f in y.f9[:, 8]]
                np.testing.assert_allclose(y.rho9_ohm_m[:, 8], expected, atol=1e-12, rtol=0)

    def test_bad_volume(self):
        for i, qty, why in ((0, 0., "положительных"), (8, np.nan, "положительных"),
                            (7, self.x.B_ml[0, 5:9].sum(), "камеры"),
                            (5, self.x.B_ml[0, 0], "вместимости"),
                            (6, self.v[0, 6]+1, "кость|кости"),
                            (3, self.v[0, 3]+1, "рук")):
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, why):
                v = self.v.copy()
                v[0, 4] += v[0, i] - qty
                v[0, i] = qty
                apply(self.x, v)
        v = self.v.copy()
        v[-1, 7] += 1
        with self.assertRaisesRegex(ValueError, "полный объём"):
            apply(self.x, v)

    def test_admission(self):
        with self.assertRaisesRegex(ValueError, "источник pulse8"):
            apply(replace(self.x, info=dict(self.x.info, case="delay8")), self.v)
        for opt in ({}, {"assume_disjoint": True}, {"assume_uniform_arm": True}):
            with self.assertRaises(ValueError):
                transfer(self.x, self.m, **opt)
        for key, value in (("frequency_hz", 50000), ("device", "other"), ("measured", True),
                           ("stocks", self.x.info["stocks"][::-1]), ("hypothesis", "fat_10ms"),
                           ("source", "record"), ("active", ["soft"])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                apply(replace(self.x, info=dict(self.x.info, **{key: value})), self.v)
        with self.assertRaisesRegex(ValueError, "шкалах"):
            transfer(self.x, Volumes(self.x.time_s[::-1], self.v), **ASSUMPTIONS)
        # Включение аорты в мягкие ткани с сохранением глобальной суммы.
        b = self.x.B_ml.copy()
        b[:, 1] += b[:, 4]
        b[:, 4] = 0
        with self.assertRaisesRegex(ValueError, "B_ml"):
            apply(replace(self.x, B_ml=b, f=b[:, :4]/p.W), self.v)

    def test_deep_boundary_and_outside(self):
        x = cycle(CASE, "edge_fricke", allow_boundary=True)
        with self.assertRaisesRegex(ValueError, "Граничная"):
            apply(x, self.v)
        self.assertEqual(apply(x, self.v, allow_boundary=True).info["target_edges"], ["lung"])
        v = self.v.copy()
        i = x.f[:, 0].argmax()
        v[i, 5] -= 1
        v[i, 4] += 1
        with self.assertRaisesRegex(ValueError, "граница"):
            apply(x, v, allow_boundary=True)

    def test_transit_ownership(self):
        # Алгебраический контроль. Каждая колонка содержит одну условную единицу.
        n = p.N + 1
        owners = {"pulmonary": "lung", "soft_in": "sys_art", "fat_in": "sys_art"}
        b = np.ones((n, len(p.flow.EXPORT)))
        b[:, p.flow.EXPORT.index("lung")] = 3  # Два узла и путь
        b[:, p.flow.EXPORT.index("sys_art")] = 3  # Узел и два пути
        state = SimpleNamespace(B_ml=b, nodes_ml=np.ones((n, len(p.flow.NODES))),
                                transit_ml=np.ones((n, 3)), lag_steps=dict.fromkeys(owners, 1))
        _check_transit(state, owners)
        # Ошибка принадлежности при прежней сумме крови.
        b[:, p.flow.EXPORT.index("lung")] -= 1
        b[:, p.flow.EXPORT.index("sys_art")] += 1
        with self.assertRaisesRegex(ValueError, "однократный"):
            _check_transit(state, owners)
        state.transit_ml[-1, 0] = 0.
        with self.assertRaisesRegex(ValueError, "незамкнутый"):
            _check_transit(state, owners)


class Masks(unittest.TestCase):
    def setUp(self):
        self.x = cycle(CASE, step_ms=10)

    def first(self):
        d = fixture(self.x)
        d["frames"] = [next(d["frames"])]
        return d

    def test_policies(self):
        d = self.first()
        c = d["frames"][0]["counts"]
        c[0, 1, 0] -= 1
        c[0, 1, 4] += 1
        u = from_counts(**d).volume_ml[0]
        np.testing.assert_array_equal(u, d["parts_ml"])
        d["policy"] = "nearest"
        v = from_counts(**d).volume_ml[0]
        self.assertEqual(v[8]-u[8], 64/4096)
        self.assertEqual(v[4]-u[4], -64/4096)
        self.assertEqual(v[7], u[7])

    def test_reject_masks(self):
        for name in ("bone", "outside", "ml", "sum", "heart", "arm", "duplicate", "policy",
                     "static", "bone_change", "units", "empty"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                d = self.first()
                r = d["frames"][0]
                c = r["counts"]
                if name in ("bone", "outside", "ml"):
                    r[name] += 1
                elif name == "sum":
                    c[0, 0, 0] += 1
                elif name == "heart":
                    c[0, 1, 3] -= 1
                    c[0, 1, 0] += 1
                elif name == "arm":
                    d["zones"][0] = 1
                elif name == "policy":
                    c[0, 0, 0] -= 1
                    c[0, 0, 4] += 1
                elif name == "duplicate":
                    d["region"]["elem"][0] = d["region"]["elem"][1, ::-1]
                elif name == "static":
                    d["parts_ml"][7] += 1
                elif name == "bone_change":
                    c[0, :, 2] += 1
                    c[0, :, 0] -= 1
                elif name == "units":
                    d["region"]["volume"] *= 1000
                else:
                    d["frames"] = []
                from_counts(**d)


if __name__ == "__main__":
    if not unittest.main(exit=False).result.wasSuccessful():
        sys.exit(1)
    example()
