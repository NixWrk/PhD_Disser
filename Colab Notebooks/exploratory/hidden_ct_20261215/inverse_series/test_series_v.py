"""Offline: exact algebra, sealed schemas, recorded controls and queue failure modes."""
import sys
sys.dont_write_bytecode = True
from copy import deepcopy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run
import transfer as iv
from transfer import queue
from catalog import STAGES, designs, setups, trials
from bounds import collapse, fit, predict, score, summary
from audit import references


def sample(rr_id=1):
    """Parser fixture only. No physical forward response or empirical coefficients."""
    proof = {k: queue.digest(k.encode()) for k in iv.PROOFS}
    proof["single_ct"] = iv.anchor_digest(rr_id)
    data = dict(**iv.FIXED, rr=rr_id, proof=proof, rho=dict(zip(iv.limits.MATERIALS, iv.limits.anchor)),
                units={"V": "ml"}, box={"V": [-60, 60]}, setups={}, shape="native",
                composition="fixed", policy="soft")
    for name in ("U1_A_T4_R100", "U1_T4_R100"):
        channels = {}
        for lead in name.split("_")[1:]:
            obs = [dict(rr=rr, start=a, stop=b, y=0, record=name + "_RR" + str(rr),
                        session=proof["state"]) for rr, a, b in iv.times(data)]
            channels[lead] = dict(setup=name, channel=lead, depends=[lead], J={"V": 0},
                                  observations=obs, tau=1, source_sha256=queue.digest((name+lead).encode()))
        data["setups"][name] = dict(caution="posterior_contour", channels=channels,
                                   pads_sha256=queue.digest(name.encode()))
    return data


class Inputs(unittest.TestCase):
    def setUp(self):
        self.data = sample()
        self.setup = self.data["setups"]["U1_A_T4_R100"]
        self.row = self.setup["channels"]["A"]

    def reject(self, obj, **cases):
        for k, v in cases.items():
            with self.subTest(key=k), patch.dict(obj, {k: v}), self.assertRaises(ValueError):
                iv.validate(self.data)

    def test_inventory(self):
        rows = list(designs())
        self.assertEqual(len(setups()), 40)
        self.assertEqual(len(rows), 147)
        self.assertEqual(sum(r["status"] == "CT_cut" for r in rows), 9)
        self.assertEqual(sum(bool(r["physical_control"]) for r in rows), 76)
        self.assertTrue(all(r["caution"] == "posterior_contour" for r in rows if "R" in r["installed"]))
        self.assertTrue(any(r["setup"] == "U2_T3" and r["status"] == "no_phase_reference" for r in rows))
        self.assertEqual(len(list(trials())), 10)

    def test_transfer(self):
        self.assertIn("heart", iv.validate(self.data))
        iv.validate(sample(2))
        self.reject(self.data, rr=2)
        self.assertEqual(list(iv.supported(self.data)), ["volume"])
        self.assertEqual(list(self.data["setups"]), ["U1_A_T4_R100", "U1_T4_R100"])

    def test_provenance(self):
        self.reject(self.data, role="hidden_reference_only", device="unknown", frequency_hz=50000,
                    imported_device_parameters=["other"], fitted_records=["test"], signal_inputs=[1],
                    shift_mm=1, subject="U2", anchor="RR2_1", hidden_phase_predictors=True,
                    qc="pending", series_II_verified=False, true_delta=1, y_unit="Ohm")
        self.reject(self.data["proof"], single_ct="a"*64, mesh="")
        self.reject(self.setup, caution="", pads_sha256=self.data["setups"]["U1_T4_R100"]["pads_sha256"])
        self.reject(self.row, channel="T4", depends=["A", "T4"], tau=-1, center=0,
                    setup="U1_A", observations=self.row["observations"][:-1])
        self.reject(self.row["observations"][0], rr=2, start=92, stop=1, session="other",
                    record="U1_T4_R100_RR1", y=float("nan"), lv=4)
        self.reject(self.row["J"], V=float("inf"), learned=1, V_ml=0)
        self.reject(self.data["units"], V="l")
        self.reject(self.data["rho"], lung=18, heart=1, fat=False)

    def test_ineligible(self):
        for name in ("U1_T3", "U2_T3", "U1_R140"):
            with patch.dict(self.data["setups"], {name: self.setup}), self.assertRaises(ValueError):
                iv.validate(self.data)

    def test_cohort(self):
        lead = self.data["setups"]["U1_T4_R100"]["channels"]["T4"]
        self.reject(lead, tau=2, source_sha256=self.row["source_sha256"])
        with patch("transfer.predict", return_value={}) as safe:
            iv.estimate(self.data, "U1_T4_R100", 0)
            stages, box, coeff, obs, tau = safe.call_args.args
            self.assertEqual(list(stages), ["volume"])
            self.assertEqual(list(box), ["V"])
            self.assertEqual(set(coeff), {"T4","R100"})
            self.assertEqual(obs, {"T4":0, "R100":0})
            self.assertEqual(tau, {"T4":1, "R100":1})

    def test_unjustified_heart(self):
        self.data["units"]["H"] = "dlnrho"
        self.data["box"]["H"] = [-.001, .001]
        for run_data in self.data["setups"].values():
            for row in run_data["channels"].values():
                row["J"]["H"] = 0
        with self.assertRaises(ValueError):
            iv.validate(self.data)  # upper edge
        self.data["box"]["H"][1] = 0
        iv.validate(self.data)
        self.reject(self.data, composition="linked")

    def test_digest(self):
        run.PRIVATE.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=run.PRIVATE) as temp, patch.object(iv, "HERE", run.HERE / temp):
            folder = iv.HERE / "private"
            folder.mkdir()
            raw = queue.encode(self.data)
            (folder / "iv.json").write_bytes(raw)
            self.assertEqual(iv.load(queue.digest(raw)), self.data)
            with self.assertRaises(ValueError):
                iv.load("1"*64)
            with self.assertRaises(ValueError):
                iv.json_object([("key", 1), ("key", 2)])

    def test_pad_control(self):
        common = dict(rr=1, start=14, stop=23, keep="T4+R100", stage="volume", status="ok",
                      width_LV=4, error_v1=1, both=True)
        a = dict(common, setup="U1_A_T4_R100")
        b = dict(common, setup="U1_T4_R100", width_LV=6, error_v1=-2)
        self.assertEqual(list(iv.contrasts([a]))[0]["removed_status"], "missing")
        pair, = iv.contrasts([a, b])
        self.assertEqual((pair["delta_width_ml"], pair["delta_midpoint_ml"]), (2, -3))
        b["status"] = "empty"
        self.assertIsNone(list(iv.contrasts([a,b]))[0]["delta_width_ml"])

    def test_refs(self):
        refs = references()
        self.assertEqual(len(refs), 10)
        self.assertAlmostEqual(refs[2, 1, 11]["v2"] + refs[2, 11, 21]["v2"], -39.300548096, places=6)
        self.assertNotIn((1, 92, 1), refs)


class Algebra(unittest.TestCase):
    def test_all_stages(self):
        # Dimensionless, mutually orthogonal unit rows. No assignment to real electrodes.
        box = {k: [-1, 1] for k in iv.UNITS}
        coeff = {i: {k: int(k == c) for k in box} for i, c in zip("abc", ("V", "S", "F"))}
        raw = predict(STAGES, box, coeff, dict.fromkeys("abc", 0), dict.fromkeys("abc", .5))
        self.assertEqual(len(raw), 14*8)
        self.assertEqual(raw["free_heart", ("a","b","c")]["rank"], 3)
        self.assertEqual(raw["common", ("a","b","c")]["rank"], 2)
        self.assertEqual(raw["fat", ("a","b","c")]["rank"], 3)
        self.assertEqual(raw["join", ()]["width"], 2)
        self.assertEqual(raw["volume", ("a",)]["width"], 1)

    def test_tied_column(self):
        groups = ("V", "S+F")
        box = dict(V=(-2, 2), S=(-2, 1), F=(-1, 2))
        bounds, mat = collapse(groups, box, {"a": dict(V=1, S=1, F=-1)})
        self.assertEqual(bounds[1], [-1, 1])
        self.assertEqual(mat["a"], [1, 0])
        with self.assertRaises(ValueError):
            collapse(groups+("S",), box, {})

    def test_blind(self):
        stages = {"volume": ("V",)}
        coeff = {"a": {"V": 1}, "b": {"V": 1}}
        def check(value):
            return predict(stages, {"V": [-10,10]}, coeff, {"a": 0, "b": value}, {"a": 1, "b": 1})
        r1, r2 = check(0), check(5)
        for k in ("low","high","width"):
            self.assertEqual(r1["volume", ("a",)][k], r2["volume", ("a",)][k])
        self.assertFalse(r2["volume", ("a",)]["hidden"]["b"]["compatible"])
        self.assertEqual(r2["volume", ("a","b")]["status"], "empty")
        copy = deepcopy(r2)
        first = score(r2, dict(H=0, v1=0, v2=0))
        second = score(r2, dict(H=4, v1=0, v2=0))
        self.assertEqual(copy, r2)
        self.assertNotEqual(first, second)
        self.assertNotIn("width_LV", first[-1])
        last = list(summary([dict(first[-1], rr=2, shape="test")]))[-1]
        self.assertEqual(last["refused"], 1)
        self.assertIsNone(last["mae_ml"])

    def test_boundary_and_lost_reference(self):
        d = {"volume": ("V",)}
        for y, h, v2, expected in ((2, 2, 1, False), (0, 0, 1, False), (0, 0, 0, True)):
            raw = predict(d, dict(V=[-2,2]), {"a": dict(V=1)}, dict(a=y), dict(a=1))
            row = score(raw, dict(H=h, v1=h/2, v2=v2))[-1]
            self.assertEqual(row["candidate"], expected)

    def test_numeric(self):
        from projection import NumericalError
        with patch("bounds.Polytope.first", side_effect=NumericalError("test")):
            r, model = fit(["V"], [(-1,1)], [([1],0,1)])
        self.assertIsNone(model)
        self.assertEqual(r["status"], "numerical")

    def test_uninformative_parent(self):
        # Both singles touch search limits. Their pair bounds V strictly inside.
        raw = predict({"test": ("V","S")}, {"V":[-2,2], "S":[-3,3]},
                      {"a":dict(V=1,S=1), "b":dict(V=1,S=-1)},
                      dict(a=0,b=0), dict(a=1,b=1))
        rows = score(raw, dict(H=0, v1=0, v2=0))
        self.assertTrue(rows[1]["edge"] and rows[2]["edge"])
        self.assertTrue(rows[3]["candidate"])
        counts = list(run.ablations([dict(r, rr=1, start=0, stop=1, shape="test") for r in rows]))
        self.assertEqual(len(counts), 4)
        self.assertEqual(sum(r["all_pass"] for r in counts), 2)

    def test_queue(self):
        run.PRIVATE.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=run.PRIVATE) as folder:
            root = run.HERE / folder
            plan, doc = run.plan()
            with patch("run.archive", side_effect=AssertionError("not a replay test")):
                out, state = queue.execute(root, plan, lambda *args: run.arithmetic(),
                    lambda task, p: run.accept(task, p, doc), select={"math"})
                self.assertEqual(state["math"], "ok")
                file = out/"math"/"accepted.json"
                def no_call(*args):
                    self.fail("cache missed")
                def repeat():
                    return queue.execute(root, plan, no_call, lambda task, p: run.accept(task, p, doc),
                                         select={"math"})[1]["math"]
                self.assertEqual(repeat(), "ok")
                row = queue.read(file)
                row["payload"]["rows"] = 0
                row["sha256"] = queue.digest(queue.encode(row["payload"]))
                file.write_bytes(queue.encode(row))
                self.assertEqual(repeat(), "invalid")


if __name__ == "__main__":
    unittest.main(verbosity=2)
