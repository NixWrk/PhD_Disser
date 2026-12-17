"""Тесты на заданных числах и опубликованных данных V. Запуск очереди не требуется."""
import json
import tempfile
import unittest
from pathlib import Path

from evidence import (ARMS, HERE, PAIR, PILOTS, SIDE, STEPS, TRIPLE, digest, expected_ports,
                      inventory, read, sha)
from postcheck import (compare_pair, comparisons, complete, contrasts, convergence, decode, inspect,
                       reference, repeat_manifest, summarize)


def encode(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def synthetic():
    r = dict(leads=["first", "second"], steps=list(STEPS), ports=expected_ports(2))
    r["id"] = digest(r)
    answer = dict(id=r["id"], input_sha=digest(r), rows=[])
    steps = []
    for h in STEPS:
        steps.append(dict(step_ml=h, realized_ml=650+.99*h, target_ml=650+h, reasons=[]))
        z, w = 3 + .001*h, -4 - .002*h
        matrix = [[12, z, .1, .2], [z, 13, .3, .4], [.1, .3, 14, w], [.2, .4, w, 15]]
        qc = dict(system_relative_residual=1e-10, reciprocity_ohm=0, right_hand_sides=4, factorizations=1)
        answer["rows"].append(dict(step_ml=h, T=matrix, qc=qc))
    return r, answer, steps


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.r, self.a, self.steps = synthetic()

    def verify(self):
        return decode(self.r, self.a, self.steps)

    def test_signed_units_and_actual_volume(self):
        data = self.verify()
        self.assertEqual(len(data), 18)
        self.assertEqual([x["dz_mohm"] for x in data[:2]], [0, 0])
        self.assertAlmostEqual(data[-2]["dz_mohm"], 24)
        self.assertAlmostEqual(data[-1]["dz_mohm"], -48)
        self.assertAlmostEqual(data[-1]["z_ohm"], -4.048)
        self.assertAlmostEqual(contrasts(data, [6])[1]["slope_mohm_ml"], -2/.99)

    def test_input_sha(self):
        self.a["input_sha"] = "0"*64
        self.assertRaises(ValueError, self.verify)

    def test_short_repeat_directory(self):
        private = HERE / "private"
        private.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=private) as td:
            root = Path(td)
            copies = root / "ctrl"
            for loc in (root, copies / "one", copies / "two"):
                loc.mkdir(parents=True, exist_ok=True)
                for name in ("request.json", "response.json", "elapsed.json"):
                    (loc / name).write_bytes(encode({"name": name}))
            self.assertRaises(ValueError, repeat_manifest, root, copies)
            manifest = copies / "one/bundle.json"
            manifest.write_bytes(b"{}")
            self.assertEqual(repeat_manifest(root, copies), manifest)
            (copies / "two/bundle.json").write_bytes(b"{}")
            self.assertRaises(ValueError, repeat_manifest, root, copies)
            (copies / "two/response.json").write_bytes(b"{}")
            self.assertEqual(repeat_manifest(root, copies), manifest)

    def test_incomplete(self):
        self.a["rows"].pop()
        self.assertRaises(ValueError, self.verify)

    def test_wrong_order(self):
        self.a["rows"][3], self.a["rows"][4] = self.a["rows"][4], self.a["rows"][3]
        self.assertRaises(ValueError, self.verify)

    def test_nonfinite_and_nonpositive(self):
        for v in (float("nan"), float("inf"), None, -1, 0, True):
            with self.subTest(value=v):
                self.a["rows"][1]["T"][0][0] = v
                self.assertRaises(ValueError, self.verify)

    def test_reciprocity_recomputed(self):
        self.a["rows"][1]["T"][0][1] += 1e-6
        self.assertRaises(ValueError, self.verify)

    def test_passivity(self):
        t = self.a["rows"][1]["T"]
        t[1][0] = t[0][1] = 100
        self.assertRaises(ValueError, self.verify)

    def test_numerical_limits(self):
        for key, value in (("factorizations", 2), ("right_hand_sides", 2),
                           ("system_relative_residual", 1e-7), ("system_relative_residual", -1e-9),
                           ("reciprocity_ohm", 1e-7), ("reciprocity_ohm", 9e-8)):
            with self.subTest(metric=key):
                r, ans, steps = synthetic()
                ans["rows"][-1]["qc"][key] = value
                self.assertRaises(ValueError, decode, r, ans, steps)

    def test_volume_order(self):
        self.steps[3]["realized_ml"] = 649
        self.assertRaises(ValueError, self.verify)

    def test_channel_order(self):
        self.r["leads"].reverse()
        self.assertRaises(ValueError, self.verify)

    def test_pending_rehash_and_altered_receipt(self):
        private = HERE / "private"
        private.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=private) as td:
            folder = Path(td)
            for name, obj in (("request", self.r), ("response", self.a), ("steps", self.steps)):
                (folder / (name + ".json")).write_bytes(encode(obj))
            self.assertFalse(complete(folder))
            receipt = dict(input=digest(self.r), response=sha(folder / "response.json"),
                           steps=digest(self.steps), residual=1e-10, reciprocity=0,
                           rows=[{k: row[k] for k in ("lead", "step_ml", "z_ohm", "dz_mohm")}
                                 for row in self.verify()])
            (folder / "accepted.json").write_bytes(encode(receipt))
            self.assertTrue(complete(folder))
            self.assertEqual(inspect(folder, self.r, self.steps)[0], self.verify())
            pending = folder / "response.json.pending"
            pending.touch()
            self.assertFalse(complete(folder))
            self.assertRaises(ValueError, inspect, folder, self.r, self.steps)
            pending.unlink()
            receipt["rows"][-1]["dz_mohm"] *= -1
            (folder / "accepted.json").write_bytes(encode(receipt))
            self.assertRaises(ValueError, inspect, folder, self.r, self.steps)
            (folder / "response.json").write_bytes(encode(self.a)+b"\n")
            self.assertRaises(ValueError, inspect, folder, self.r, self.steps)

    def test_duplicate_keys(self):
        private = HERE / "private"
        private.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=private) as td:
            f = Path(td) / "bad.json"
            f.write_bytes(b'{"step":0,"step":1}')
            self.assertRaises(ValueError, read, f)


class ScientificTests(unittest.TestCase):
    def test_two_tolerances(self):
        for gap, exact, overlap in ((1, 1, 1), (1.01, 0, 1), (2, 0, 1), (2.01, 0, 0)):
            v = compare_pair(dict(dz_mohm=0, actual_ml=-6), dict(dz_mohm=gap, actual_ml=6))
            self.assertEqual((v["exact_fit"], v["overlap"]), (exact, overlap))

    def test_V_values_and_exclusion(self):
        ref = reference()
        p = ref[PAIR, "U1_R1", "nearest"]
        t = ref[TRIPLE, "U1_R2", "soft"]
        self.assertAlmostEqual(p[0]["set_gap_mohm"], 7.5072936929)
        self.assertEqual(p[0]["set_overlap"], 0)
        self.assertEqual(p[0]["without_lead_overlap"], 1)
        self.assertAlmostEqual(t[0]["set_gap_mohm"], .72043899741)
        self.assertEqual(t[0]["set_overlap"], 1)
        self.assertTrue(all(x["turn"] == 1 for x in t if x["lead"] == "T4"))

    def test_no_dropped_or_duplicate_lead(self):
        data = decode(*synthetic())
        self.assertRaises(ValueError, contrasts, data[:-1], [3, 6, 12, 24])
        self.assertRaises(ValueError, contrasts, data + data[-1:], [3, 6, 12, 24])
        data[-1]["actual_ml"] += .001
        self.assertRaises(ValueError, contrasts, data, [24])

    def test_no_mixed_anchor_or_session(self):
        _, _, _, batches = inventory()
        sample = contrasts(decode(*synthetic()), [6])
        k = PILOTS[2]
        q = k.replace("R1_", "R2_")
        self.assertIn(q, batches)
        self.assertEqual(comparisons({k: sample, q: sample, PILOTS[9]: sample}, batches), [])

    def test_one_factor_only(self):
        _, _, _, batches = inventory()
        sample = contrasts(decode(*synthetic()), [3, 6, 12, 24])
        keys = [k for k in PILOTS if k.startswith((ARMS, SIDE))]
        pairs = comparisons({k: sample for k in keys}, batches)
        self.assertEqual({x["factor"] for x in pairs}, {"U2_L2_group", "U3_passive", "mesh"})
        self.assertEqual(len(pairs), 3*2*4)
        self.assertTrue(all(x["max_abs_mohm"] == 0 for x in summarize(pairs)))

    def test_absolute_Z_vs_delta(self):
        rows = [dict(batch=name, lead="k", step_ml=h, dz_mohm=h, z_ohm=z+h*.001)
                for name, z in (("q1", 10.04), ("q2", 10.)) for h in STEPS]
        def run(factor):
            return convergence(rows, [dict(first="q1", second="q2", lead="k", factor=factor)])
        a = run("quadrature")
        self.assertTrue(all(x["passed"] and x["quad_legacy_ratio"] > 1 for x in a))
        self.assertTrue(all(x["diff_dz_mohm"] == 0 for x in a))
        self.assertTrue(all(x["passed"] is None for x in run("U3_passive")))
        rows[0]["z_ohm"] = 10.1
        self.assertFalse(run("mesh")[0]["passed"])

    def test_ports_and_exclusions(self):
        _, sets, _, b = inventory()
        self.assertEqual(len(b), 1728)
        self.assertEqual([sets[k]["leads"] for k in (PAIR, TRIPLE, ARMS, SIDE)],
                         ["T4+R100", "A+T4+R200", "A", "B60+A"])
        self.assertFalse(any(x["set_id"] in {"U1_S_T3", "U2_S_R100", "U2_S_R200"} for x in b.values()))
        self.assertEqual(expected_ports(1), [[1, 0], [0, 1], [0, -1], [-1, 0]])
        self.assertEqual(expected_ports(2, True)[8:], [[0]*4]*4)


if __name__ == "__main__":
    unittest.main()
