"""Проверки VIII на заданных числах. Реальные записи не читаются."""

import csv
import io
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import minimize

if __package__:
    from . import experiment as ex
    from . import pulse_inverse as pi
else:
    import experiment as ex
    import pulse_inverse as pi


def case(name):
    return next((data, choices) for key, data, choices in ex.cases() if key == name)


class Inputs(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(80) / 100
        self.args = dict(period_s=.8, mark_s=0., amplitudes=ex.AMPLITUDES, timing=ex.TRUE)

    def test_scale_phase_and_scalar(self):
        v = pi.wave_inputs(self.t, **self.args)
        assert_allclose(v.mean(axis=0), 0., atol=1e-14)
        assert_allclose(np.ptp(v, axis=0), ex.AMPLITUDES, atol=1e-14)
        assert_allclose(np.argmin(v, axis=0), [10, 20, 40])
        assert_allclose(v, pi.wave_inputs(self.t + .8, **self.args), atol=1e-14)
        assert_allclose(pi.wave_inputs(.105, **self.args), (v[10] + v[11]) / 2, atol=1e-14)
        assert_allclose(pi.wave_inputs(.21, **self.args), v[21], atol=1e-14)

    def test_half_step_and_subsample_shift(self):
        args = {**self.args, "mark_s": .003}
        grid = np.arange(160) / 200
        fine = pi.wave_inputs(grid, **args)
        coarse = pi.wave_inputs(self.t, **args)
        assert_allclose(fine[::2], coarse, atol=1e-14)
        assert_allclose(fine.mean(0), 0., atol=1e-14)
        # Уменьшение шага при той же исходной кусочно-линейной кривой.
        op = ex.OPERATOR[:2]
        beat = pi.Beat("A", "test", 1, pi.Layout(.8, .003, 160, op), op @ fine.T)
        best = pi.fit(beat, [ex.TRUE]).best
        assert_allclose(best.amplitudes, ex.AMPLITUDES, atol=1e-12, rtol=0.)

    def test_flow_contract(self):
        # Оба конца в исходном массиве. Нулевая пульсация допустима.
        stocks = np.array([[8., 4., 1.], [9., 7., 1.], [10., 6., 1.], [8., 4., 1.]])
        columns = {f"B_{k}_ml": stocks[:, i].copy() for i, k in enumerate(pi.SOURCES)}
        columns["time_s"] = np.linspace(0, .8, 4)
        period, p = pi.profiles_from_flow(columns)
        assert_allclose(p, stocks[:-1])
        args = dict(period_s=period, mark_s=0., timing=pi.Timing((0., 0., 0.)),
                    amplitudes=np.ptp(p, axis=0), profiles=p)
        v = pi.wave_inputs(columns["time_s"], **args)
        assert_allclose(v + p.mean(0), stocks, atol=1e-14)
        assert_allclose(p, stocks[:-1])
        for key, index, value in (("time_s", 1, .32), ("B_lung_ml", -1, 8.1),
                                  ("B_soft_ml", 2, -1), ("B_fat_ml", 0, np.nan)):
            bad = {k: v.copy() for k, v in columns.items()}
            bad[key][index] = value
            with self.assertRaises(ValueError):
                pi.profiles_from_flow(bad)

    def test_invalid_input(self):
        for key, value in (("period_s", 0), ("period_s", np.inf), ("mark_s", .8),
                           ("mark_s", np.nan), ("amplitudes", (1., -1., 0.)),
                           ("amplitudes", (1., 2.)), ("amplitudes", (1., 2., np.inf)),
                           ("profiles", np.ones((5, 3))), ("profiles", np.ones((2, 2)))):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                pi.wave_inputs(self.t, **{**self.args, key: value})
        for timing in (pi.Timing((0., -.1, .1)), pi.Timing((0., .1, .8)),
                       pi.Timing((0., 1., 0.), mode="fraction"), pi.Timing((0., 0., np.inf)),
                       replace(ex.TRUE, mode="ms"), replace(ex.TRUE, gamma=0),
                       replace(ex.TRUE, gamma=np.nan), replace(ex.TRUE, gamma=np.inf)):
            with self.assertRaises(ValueError):
                pi.wave_inputs(self.t, **{**self.args, "timing": timing})
        with self.assertRaises(ValueError):
            pi.wave_inputs(np.nan, **self.args)


class Separation(unittest.TestCase):
    def test_hidden_values_do_not_affect_training_or_predictions(self):
        first, repeat, other = ex.generate()
        a = pi.split(first, repeat, other, hidden=2)
        changed = first.signal.copy()
        changed[2] *= -33.
        b = pi.split(replace(first, signal=changed), replace(repeat, signal=-repeat.signal),
                     replace(other, signal=other.signal * 17.), hidden=2)
        choices = case("free")[1]
        left, right = (pi.fit(z.visible, choices) for z in (a, b))
        self.assertFalse(np.shares_memory(first.signal, a.visible.signal))
        self.assertFalse(np.shares_memory(first.signal, a.hidden.signal))
        self.assertEqual(left.best.timing, right.best.timing)
        assert_allclose([r.error for r in left.candidates], [r.error for r in right.candidates],
                        atol=0., rtol=0.)
        for x, y in ((a.hidden, b.hidden), (a.repeat, b.repeat), (a.external, b.external)):
            assert_allclose(left.best.predict(x.layout), right.best.predict(y.layout), atol=0., rtol=0.)
            self.assertNotAlmostEqual(left.best.error_on(x), right.best.error_on(y))

    def test_bad_split(self):
        first, repeat, other = ex.generate()
        for bad in (replace(repeat, number=1), replace(repeat, number=3),
                    replace(repeat, session="other"), replace(repeat, subject="B")):
            with self.assertRaises(ValueError):
                pi.split(first, bad, other, hidden=2)
        with self.assertRaises(ValueError):
            pi.split(first, repeat, first, hidden=2)
        with self.assertRaises(ValueError):
            pi.split(first, repeat, other, hidden=-1)
        with self.assertRaises(ValueError):
            replace(first, signal=first.signal[:, :-1])

    def test_exact_and_order_of_channels(self):
        for hidden in range(3):
            data = pi.split(*ex.generate(), hidden=hidden)
            for visible in (data.visible, data.visible.channels([1, 0])):
                row = pi.fit(visible, [ex.TRUE]).best
                self.assertEqual(row.rank, 3)
                assert_allclose(row.amplitudes, ex.AMPLITUDES, atol=1e-12, rtol=0.)
                self.assertLess(max(row.error, row.error_on(data.hidden),
                                    row.error_on(data.repeat)), 1e-12)
                self.assertGreater(row.error_on(data.external), .01)

    def test_offset_removed_per_channel(self):
        data, choices = case("known")
        altered = replace(data.visible, signal=data.visible.signal + np.array([[8.], [-3.]]))
        assert_allclose(pi.fit(altered, choices).best.amplitudes, ex.AMPLITUDES, atol=1e-12)

    def test_delay_shape_and_tolerance(self):
        for name, count in (("local", 9), ("free", 2), ("shape", 1)):
            data, choices = case(name)
            result = pi.fit(data.visible, choices)
            self.assertEqual(result.best.timing, ex.TRUE)
            self.assertEqual(len(result.accepted(1e-8)), 1)
            self.assertEqual(len(result.accepted(.01)), count)
        data, choices = case("free")
        self.assertEqual({row.timing for row in pi.fit(data.visible, choices).accepted(.001)},
                         {ex.TRUE, ex.SWAPPED})

    def test_reference_with_fixed_fractions(self):
        fixed = pi.Timing((.125, .25, .5), 1.5, "fraction")
        base, repeat, other = ex.generate(timing=fixed)
        assert_allclose(base.signal, repeat.signal, atol=1e-14)
        data = pi.split(base, repeat, other, hidden=2)
        estimate = pi.fit(data.visible, [fixed]).best
        self.assertLess(estimate.error_on(data.repeat), 1e-12)
        self.assertGreater(pi.fit(data.visible, [ex.TRUE]).best.error_on(data.repeat), .01)

    def test_alternatives_and_shift(self):
        for name in ("fraction", "mark_compensated"):
            data, choices = case(name)
            best = pi.fit(data.visible, choices).best
            self.assertLess(max(best.error, best.error_on(data.hidden)), 1e-12)
            self.assertGreater(best.error_on(data.repeat), .01)
        for name in ("gamma_1", "mark_late"):
            data, choices = case(name)
            result = pi.fit(data.visible, choices)
            self.assertEqual(pi.ranges(result, data.hidden.layout, .01), ())

    def test_small_fit_error_large_hidden_error(self):
        for name in ("swapped", "one_tick"):
            data, choices = case(name)
            result = pi.fit(data.visible, choices)
            row = result.best
            self.assertLess(row.error, .01)
            self.assertGreater(row.error_on(data.hidden), .01)
            # Независимая формула при γ = 1,5 на узлах, где нет интерполяции.
            phase = np.arange(80)[:, None] / 80 - np.array(row.timing.delays) / .8
            g = abs(np.sin(np.pi * phase)) ** 3
            x = np.vstack([k * (g - g.mean(0)) for k in ex.OPERATOR])
            y = data.visible.pulse()
            a = np.linalg.solve(x[:160].T @ x[:160], x[:160].T @ y)
            assert_allclose(a, row.amplitudes, atol=1e-12)
            expected = np.sqrt(np.mean((x[160:] @ a - data.hidden.pulse()) ** 2))
            self.assertAlmostEqual(expected, row.error_on(data.hidden), delta=1e-12)
            limits = pi.ranges(result, data.hidden.layout, .01)[0][1]
            z = data.hidden.pulse()
            outside = (z < limits.low[3:]) | (z > limits.high[3:])
            self.assertEqual(np.count_nonzero(outside), 80 if name == "swapped" else 67)


class Ambiguity(unittest.TestCase):
    def test_equal_best_with_full_rank(self):
        data, choices = case("twins")
        result = pi.fit(data.visible, choices)
        reverse = pi.fit(data.visible, choices[::-1])
        self.assertEqual([r.rank for r in result.candidates], [3, 3])
        self.assertEqual(len(result.accepted(1e-8)), 2)
        self.assertLess(max(r.error for r in result.candidates), 1e-12)
        self.assertGreater(result.best.error_on(data.hidden), .6)
        self.assertLess(reverse.best.error_on(data.hidden), 1e-12)
        solutions = pi.ranges(result, data.hidden.layout, 1e-8)
        # Два узких непересекающихся интервала. Общие границы скрывают разрыв.
        self.assertLess(solutions[0][1].high[1], .401)
        self.assertGreater(solutions[1][1].low[1], .699)

    def test_continuum_and_limits(self):
        data, choices = case("common")
        result = pi.fit(data.visible, choices)
        self.assertEqual(result.best.rank, 2)
        limits = pi.ranges(result, data.hidden.layout, 0.)[0][1]
        assert_allclose(limits.low[:3], [.6, .1, .1], atol=1e-12)
        assert_allclose(limits.high[:3], [.6, 1., 1.], atol=1e-12)
        assert_allclose(limits.at_low[1], [.6, .1, 1.], atol=1e-12)
        assert_allclose(limits.at_high[1], [.6, 1., .1], atol=1e-12)

    def test_zero_rank_and_silent_input(self):
        data, choices = case("known")
        silent = replace(data.visible, signal=np.zeros_like(data.visible.signal))
        result = pi.fit(silent, [*choices, ex.SWAPPED])
        self.assertEqual(len(result.accepted(0)), 2)
        self.assertEqual(result.best.boundary, (0, 1, 2))
        assert_allclose(result.best.predict(data.hidden.layout), 0.)
        blind = replace(silent, layout=replace(silent.layout, operator=np.zeros((2, 3))))
        result = pi.fit(blind, choices)
        self.assertEqual(result.best.rank, 0)
        limits = pi.ranges(result, data.hidden.layout, 0.)[0][1]
        assert_allclose(limits.low[:3], 0.)
        assert_allclose(limits.high[:3], 1.)

    def test_boundary_and_refusal(self):
        data, choices = case("known")
        result = pi.fit(data.visible, choices, upper=(1., .65, 1.))
        self.assertIn(1, result.best.boundary)
        self.assertGreater(result.best.error, .01)
        self.assertEqual(pi.ranges(result, data.hidden.layout, .01), ())
        limits = pi.ranges(result, data.hidden.layout, .03)[0][1]
        self.assertAlmostEqual(limits.high[1], .65)

    def test_bad_bounds_and_nonfinite_observations(self):
        data, choices = case("known")
        for value in (np.nan, np.inf, -np.inf, -1., 0.):
            with self.assertRaises(ValueError):
                pi.fit(data.visible, choices, upper=(1., 1., value))
        for value in (np.nan, np.inf, -np.inf, -1.):
            with self.assertRaises(ValueError):
                pi.fit(data.visible, choices).accepted(value)
        with self.assertRaises(ValueError):
            pi.fit(data.visible, [])
        with self.assertRaises(ValueError):
            pi.fit(data.visible, choices, lower=(.1, .2))
        for value in (np.nan, np.inf):
            with self.assertRaises(ValueError):
                replace(data.visible, signal=np.full((2, 80), value))
            with self.assertRaises(ValueError):
                replace(data.visible.layout, operator=np.full((2, 3), value))

    def test_predictions_witnesses_and_nesting(self):
        data, choices = case("local")
        result = pi.fit(data.visible, choices)
        earlier = {}
        for eps in ex.TOLERANCES:
            for timing, limits in pi.ranges(result, data.hidden.layout, eps):
                finite = np.isfinite([limits.low, limits.high]).all()
                self.assertTrue(finite and np.all(limits.high >= limits.low))
                pred = np.vstack((np.eye(3), data.hidden.layout.design(timing)))
                for a, bound in ((limits.at_low, limits.low), (limits.at_high, limits.high)):
                    self.assertTrue(((0 <= a) & (a <= 1)).all())
                    assert_allclose((pred * a).sum(1), bound, atol=1e-12)
                    residual = data.visible.layout.design(timing) @ a.T - data.visible.pulse()[:, None]
                    self.assertLessEqual(np.sqrt(np.mean(residual**2, axis=0)).max(), eps + 1e-12)
                if timing in earlier:
                    self.assertTrue(np.all(limits.low <= earlier[timing].low + 1e-12))
                    self.assertTrue(np.all(limits.high >= earlier[timing].high - 1e-12))
                earlier[timing] = limits

    def test_independent_constrained_optimum(self):
        # Сверка на ограниченной задаче с одной активной гранью.
        data, choices = case("known")
        result = pi.fit(data.visible, choices, upper=(1., .65, 1.))
        eps = .03
        timing, ref = pi.ranges(result, data.hidden.layout, eps)[0]
        x, y = data.visible.layout.design(timing), data.visible.pulse()
        directions = np.vstack((np.eye(3), data.hidden.layout.design(timing)))
        constraint = dict(type="ineq", fun=lambda a: 1 - np.mean((x @ a - y)**2) / eps**2,
                          jac=lambda a: -2 * x.T @ (x @ a - y) / (len(y) * eps**2))
        for i in (0, 1, 2, 3, 23, 43, 63):
            for sign, target in ((1, ref.low[i]), (-1, ref.high[i])):
                direction = sign * directions[i]
                sol = minimize(lambda a: direction @ a, result.best.amplitudes, jac=lambda a: direction,
                               method="SLSQP", constraints=[constraint],
                               bounds=list(zip(result.lower, result.upper)), tol=1e-10)
                self.assertTrue(sol.success, sol.message)
                self.assertAlmostEqual(sign * sol.fun, target, delta=1e-8)


class Summary(unittest.TestCase):
    def test_reproduces_aggregate(self):
        out = io.StringIO()
        ex.write_summary(out)
        out.seek(0)
        actual = list(csv.DictReader(out))
        with Path(__file__).with_name("summary.csv").open(encoding="utf-8") as f:
            expected = list(csv.DictReader(f))
        self.assertEqual(len(actual), 36)
        for a, e in zip(actual, expected, strict=True):
            self.assertEqual(a.keys(), e.keys())
            for key, value in a.items():
                if key in ("case", "mode", "edge", "state", "status") or not value:
                    self.assertEqual(value, e[key])
                else:
                    self.assertAlmostEqual(float(value), float(e[key]), delta=1e-8)


if __name__ == "__main__":
    unittest.main()
