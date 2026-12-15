import unittest

from compare import read, compare, outputs, HERE, ERROR, PHASE


class TestCoverage(unittest.TestCase):
    def setUp(self):
        self.phases = read(PHASE)
        self.errors = read(ERROR)

    def test_reference_choice_and_failures(self):
        rows = list(compare(self.phases, self.errors))
        self.assertEqual(len(rows), 90)
        self.assertEqual(sum(r["refusal"] for r in rows), 10)
        self.assertTrue(all(r["TB_width_ml"] == "" for r in rows if r["refusal"]))
        self.assertTrue(all(r["TB_width_ml"] == 60 for r in rows if r["mode"] == "move"))
        v, = [r for r in rows if r["v1_hit"] != r["v2_hit"]]
        self.assertEqual((v["shape"], v["mode"], v["rr"], v["start"], v["stop"]),
                         ("ellipsoid", "onlyV", 2, 1, 11))

    def test_missing_phase_and_changed_denominator(self):
        for p in (self.phases[1:], self.phases + self.phases[:1]):
            with self.assertRaises(ValueError):
                list(compare(p, self.errors))
        self.phases[0]["H_ml"] = "0"
        with self.assertRaises(ValueError):
            list(compare(self.phases, self.errors))

    def test_mismatched_comparison(self):
        row = next(r for r in self.errors if r["variant"] == "sphere_move_T" and r["law"] == "half")
        for key, value in (("hit", "0"), ("low_ml", "-29"), ("tau_mohm", "2"), ("k", ".3")):
            old = row[key]
            row[key] = value
            with self.assertRaises(ValueError):
                list(compare(self.phases, self.errors))
            row[key] = old

    def test_outputs(self):
        for name, body in outputs().items():
            self.assertEqual(body, (HERE / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
