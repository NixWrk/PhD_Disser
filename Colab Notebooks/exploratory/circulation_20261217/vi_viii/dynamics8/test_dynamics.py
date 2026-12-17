"""Самопроверки КО3.1–2. Без исходных записей и без временных файлов."""
import csv
from dataclasses import replace
import json
import unittest

from dynamics import (HERE, STEPS, TARGETS, TOTAL, PROFILES, BASE, VEIN, TOL,
                      solve, parameters, ventricle, checks, flow, np, digest)
from build import label


def rows(name):
    with (HERE/name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = rows("states.csv")
        cls.pairs = rows("pairs.csv")
        data = rows("curves.csv")
        cls.blocks = {}
        for start in range(0, len(data), STEPS+1):
            block = data[start:start+STEPS+1]
            key = block[0]["case"]
            if key in cls.blocks or any(r["case"] != key for r in block):
                raise ValueError("Повтор или смешение режимов")
            cls.blocks[key] = {k: np.array([float(r[k]) for r in block])
                               for k in block[0] if k != "case"}

    def test_hashes_and_inputs(self):
        meta = json.loads((HERE/"checks.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], flow.STATUS)
        for k, expected in meta["sha256_lf"].items():
            self.assertEqual(digest(HERE/k), expected, k)
        self.assertEqual(len(meta["trials"]), 8)
        for state in self.states:
            trials = meta["trials"][state["case"]]
            self.assertLessEqual(len(trials), 7)
            self.assertEqual(trials[-1]["steps"], STEPS)
            self.assertTrue(all(0 < trial["periods"] <= 100 for trial in trials))
            p = parameters(state["profile"], trials[-1]["active"], trials[-1]["scale"])
            self.assertAlmostEqual(sum(p.unstressed_ml)+sum(p.initial_excess_ml), TOTAL)
            self.assertAlmostEqual(p.unstressed_ml[VEIN], float(state["sys_vein_unstressed_ml"]))
            self.assertEqual(p.unstressed_ml[0], BASE.unstressed_ml[0])

    def test_time_and_total(self):
        expected = [label(p, t) for p in PROFILES for t in TARGETS]
        self.assertEqual([r["case"] for r in self.states], expected)
        self.assertEqual(list(self.blocks), expected)
        for c in self.blocks.values():
            self.assertTrue(np.isfinite(list(c.values())).all())
            np.testing.assert_allclose(c["time_s"], np.arange(STEPS+1)/2000, atol=1e-14, rtol=0)
            b = np.column_stack([c[f"B_{k}_ml"] for k in flow.EXPORT])
            self.assertTrue((b > 0).all())
            self.assertLess(checks.magnitude(b.sum(axis=1)-4835.), 1e-7)
            self.assertLess(checks.magnitude(b[-1]-b[0]), 1e-7)

    def test_flows_and_chambers_from_csv(self):
        for r in self.states:
            c = self.blocks[r["case"]]
            q = np.column_stack([c[f"Q_{k}_ml_s"] for k in flow.FLOWS])
            self.assertTrue((q[:, :4] >= 0).all())
            self.assertLess(checks.magnitude(q[-1]-q[0]), 1e-5)
            v = np.cumsum((q[:-1]+q[1:])*np.diff(c["time_s"])[:, None]/2, axis=0)
            self.assertLess(checks.magnitude(v[-1, :4]-float(r["SV_ml"])), 0.01)
            self.assertAlmostEqual(v[-1, 1], float(r["AV_trap_ml"]), places=9)
            delta = checks.net(v)
            for name in flow.EXPORT:
                if name == "lung":
                    predicted = delta[:, 7]+delta[:, 8]
                else:
                    predicted = delta[:, flow.NODES.index(name)]
                blood = c[f"B_{name}_ml"]
                self.assertLess(checks.magnitude(blood[1:]-blood[0]-predicted), 0.01, name)

    def test_volumes_and_events(self):
        for r in self.states:
            c = self.blocks[r["case"]]
            edv, esv, sv = (float(r[k]) for k in ("EDV_ml", "ESV_ml", "SV_ml"))
            lv, t, q = c["B_LV_ml"], c["time_s"], c["Q_AV_ml_s"]
            self.assertAlmostEqual(lv.max(), edv, places=7)
            self.assertAlmostEqual(lv.min(), esv, places=7)
            self.assertAlmostEqual(edv-esv, sv, places=8)
            self.assertAlmostEqual(c["AV_integral_ml"][-1], sv, places=8)
            self.assertTrue((np.diff(c["AV_integral_ml"]) >= 0).all())
            self.assertLess(abs(float(r["RV_SV_ml"])-sv), 1e-6)
            self.assertAlmostEqual(float(r["EF_percent"]), 100*sv/edv, places=9)
            self.assertLessEqual(abs(float(r["target_EDV_ml"])-edv), TOL)
            self.assertLessEqual(abs(float(r["target_SV_ml"])-sv), TOL)
            self.assertLess(checks.magnitude(c["q_LV"]-(edv-lv)/sv), 1e-10)
            i, j = np.flatnonzero(np.diff(q > 0))+1
            self.assertAlmostEqual(t[i], float(r["AV_open_s"]))
            self.assertAlmostEqual(t[j]-t[i], float(r["duration_s"]))
            self.assertAlmostEqual(t[q.argmax()], float(r["AV_peak_s"]))
            self.assertAlmostEqual(q.max(), float(r["AV_peak_ml_s"]))

    def test_repeated_pairs(self):
        by_id = {r["case"]: r for r in self.states}
        self.assertEqual(len(self.pairs), 14)
        for kind, count, k in (("same_SV", 4, "SV_ml"), ("same_EDV", 4, "EDV_ml"),
                               ("same_EF", 2, "EF_percent")):
            pairs = [p for p in self.pairs if p["pair"] == kind]
            self.assertEqual(len(pairs), count)
            for pair in pairs:
                a, b = [by_id[pair[n]] for n in ("first", "second")]
                self.assertEqual(a["profile"], b["profile"])
                self.assertLessEqual(abs(float(a[k])-float(b[k])), 0.01)
                if kind != "same_EDV":
                    self.assertAlmostEqual(float(b["EDV_ml"])-float(a["EDV_ml"]), 35, delta=.01)
                if kind != "same_SV":
                    self.assertAlmostEqual(float(b["SV_ml"])-float(a["SV_ml"]), 14, delta=.01)

    def test_shape_after_time_normalization(self):
        for p in (p for p in self.pairs if p["pair"] == "shape"):
            shapes = []
            for key in ("first", "second"):
                c = self.blocks[p[key]]
                t = c["time_s"]
                pos = np.flatnonzero(c["Q_AV_ml_s"] > 0)
                phase = np.linspace(t[pos[0]-1], t[pos[-1]+1], 101)
                f = c["AV_integral_ml"] / c["AV_integral_ml"][-1]
                self.assertLess(checks.magnitude(c["AV_fraction"]-f), 1e-10)
                shapes.append(np.interp(phase, t, f))
            gap = checks.magnitude(shapes[1]-shapes[0])
            self.assertAlmostEqual(gap, float(p["max_diff_AV_fraction"]), places=10)
            self.assertGreater(gap, .01)
            self.assertGreater(abs(float(p["dDuration_s"])), .001)

    def test_shape_with_uncertain_boundaries(self):
        # Заменяем интеграл RK4 трапециями и берём обе границы каждого события.
        for pair in (p for p in self.pairs if p["pair"] == "shape"):
            curves = []
            for key in ("first", "second"):
                c = self.blocks[pair[key]]
                t, q = c["time_s"], c["Q_AV_ml_s"]
                i, j = np.flatnonzero(np.diff(q > 0))+1
                v = np.r_[0., np.cumsum((q[:-1]+q[1:])*np.diff(t)/2)]
                curves.append([np.interp(np.linspace(t[a], t[b], 101), t, v/v[-1])
                               for a in (i-1, i) for b in (j-1, j)])
            for s in curves[0]:
                for other in curves[1]:
                    self.assertGreater(checks.magnitude(s-other), .01)

    def test_numerical_thresholds(self):
        for s in self.states:
            for field, limit in [("drift_ml", 1e-7), ("step_ml", 1e-7),
                                 ("integral_ml", 1e-7), ("valve_spread_ml", 1e-6),
                                 ("max_Q_ml_s", 1.), ("max_B_ml", .01),
                                 ("max_integral_ml", .01)]:
                self.assertLessEqual(float(s[field]), limit, field)


class Direct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        state = rows("states.csv")[0]
        cls.p = parameters("main", float(state["LV_active_mmhg_ml"]), float(state["excess_scale"]))
        cls.c = flow.simulate(cls.p, steps=STEPS, max_periods=100)

    def test_replay_first_state(self):
        c = self.c
        data = rows("curves.csv")[:STEPS+1]
        for k, arr in {**c.columns(), **{f"Q_{k}_ml_s": c.flow(k) for k in flow.FLOWS}}.items():
            self.assertLess(checks.magnitude(np.array([float(r[k]) for r in data])-arr), 1e-8)
        checks.audit(c)

    def test_offset_control(self):
        # Отдельная симметрия уравнений при свободном B0 левого желудочка.
        zeros = np.array(self.p.unstressed_ml)
        zeros[0] += 35
        zeros[VEIN] -= 35
        other = flow.simulate(replace(self.p, unstressed_ml=zeros), steps=STEPS, max_periods=100)
        checks.audit(other)
        shift = zeros-self.p.unstressed_ml
        self.assertLess(checks.magnitude(other.blood_ml-self.c.blood_ml-shift), 1e-7)
        self.assertLess(checks.magnitude(other.flow_ml_s-self.c.flow_ml_s), 1e-5)
        self.assertLess(checks.magnitude(other.pressure_mmhg-self.c.pressure_mmhg), 1e-7)

    def test_missing_ejection(self):
        q = self.c.flow_ml_s.copy()
        q[:, 1] = 0
        with self.assertRaises(ValueError):
            ventricle(replace(self.c, flow_ml_s=q), "LV")

    def test_simultaneous_inflow(self):
        transfer = self.c.transfer_ml.copy()
        transfer[transfer[:, 1].argmax(), 0] = 1.
        with self.assertRaises(ValueError):
            ventricle(replace(self.c, transfer_ml=transfer), "LV")

    def test_invalid_inputs(self):
        for active, scale in [(0, 1), (2, np.nan), (2, 1.6)]:
            with self.assertRaises(ValueError):
                parameters("main", active, scale)
        with self.assertRaises(ValueError):
            solve("main", 70, 140)


if __name__ == "__main__":
    unittest.main()
