"""Offline checks for the distributed CSVs. No MAT files or EIT records required."""
import csv
import unittest
from collections import Counter

import convert


def load(name):
    with (convert.HERE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["model"], row["record"], row["step"]


class Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tissues = load("reference")
        cls.groups = load("lung_groups")
        cls.quality = load("quality")
        cls.by_id = {key(t) + (t["compartment"],): t for t in cls.tissues}

    def test_population(self):
        self.assertEqual(len(self.tissues), 312)
        self.assertEqual(len(self.by_id), 312)
        self.assertEqual(len(self.quality), 40)
        self.assertEqual(len(self.groups), 120)
        self.assertEqual(len(load("genfem_swing")), 140)
        self.assertEqual(len(load("other_levels")), 189)
        self.assertEqual(len(load("sources")), 21)
        expect = {"base": 5, "sternum": 6, "sternum-lr": 8, "shell-lr": 10, "shellfree-lr": 10}
        counts = Counter(map(key, self.tissues))
        self.assertEqual({key(t) for t in self.quality}, set(counts))
        for model, n in expect.items():
            for i, frame in enumerate([204, 82, 281, 462, 659, 854, 1029, 1208]):
                k = model, "08" if i else "06", str(i)
                self.assertEqual(counts[k], n)
                self.assertEqual(int(self.by_id[(*k, "blood")]["frame"]), frame)

    def test_absolute_from_conductivity(self):
        # Independent route using the original signed conductivity change in mS/m.
        for t in self.tissues + self.groups:
            sigma = float(t["sigma_S_m"])
            ds = float(t["dsigma_mS_per_m"]) / 1000
            rho = float(t["rho_ohm_m"])
            dr = float(t["delta_rho_ohm_m"])
            self.assertAlmostEqual(rho, 1/sigma, delta=1e-10)
            self.assertAlmostEqual(dr, 1/(sigma+ds)-1/sigma, delta=1e-10)
            self.assertAlmostEqual(100*dr/rho, float(t["swing_rho_pct"]), delta=1e-10)
            if t.get("free") == "0":
                self.assertEqual((dr, ds), (0, 0))

    def test_groups_from_volumes(self):
        self.assertEqual(len({(*key(g), g["group"]) for g in self.groups}), 120)
        for g in self.groups:
            region = g["group"].split()[1]
            parts = [t for t in self.tissues if key(t) == key(g) and t["compartment"].startswith("lungs_")
                     and (region == "all" or region in t["compartment"])]
            for state in (0, 1):
                volume = sum(float(t["volume_ml"]) for t in parts)
                conductance = sum(float(t["volume_ml"]) /
                                  (float(t["rho_ohm_m"]) + state*float(t["delta_rho_ohm_m"])) for t in parts)
                expected = float(g["rho_ohm_m"]) + state*float(g["delta_rho_ohm_m"])
                self.assertAlmostEqual(volume / conductance, expected, delta=1e-10)

    def test_quality(self):
        flags = {key(q): q["conv_free"] for q in self.quality}
        self.assertEqual(Counter(flags.values()), {"": 5, "0": 21, "1": 14})
        self.assertEqual([sum(q["conv_free"] == "1" for q in self.quality if q["model"] == m)
                          for m in convert.MODELS], [7, 1, 0, 5, 1])
        for t in self.tissues + self.groups:
            self.assertEqual(t["conv_free"], flags[key(t)])
            self.assertEqual(t["conv_free"] == "", t["record"] == "06")
        self.assertEqual(sum(t["free"] == "1" and t["conv_free"] == "0" for t in self.tissues), 126)

    def test_separate_estimands(self):
        t = self.by_id["base", "06", "0", "blood"]
        self.assertEqual((t["rho_ohm_m"], t["source_line"]), ("1.37339689659976", "13"))
        self.assertAlmostEqual(float(t["delta_rho_ohm_m"]), .0369128710989829)
        hold = {u["compartment"]: u for u in load("other_levels") if key(u) == key(t)}
        self.assertEqual(hold["blood"]["hold_median_rho_ohm_m"], "1.39574319789167")
        self.assertEqual(hold["background"]["hold_swing_pct"], "")
        t = self.by_id["base", "08", "7", "lungs_ventral"]
        self.assertAlmostEqual(float(t["rho_ohm_m"]), 54.7177318883853)
        self.assertAlmostEqual(float(t["delta_rho_ohm_m"]), -4.735751, delta=1e-6)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            convert.index([{"a": "x"}, {"a": "x"}], "a")
        valid = dict(rho="2", sigma=".5", swing_rho_pct="-20", swing_sigma_pct="25",
                     dsigma_mS_per_m="125", free="1")
        self.assertEqual(float(convert.measures(valid)[1]), -.4)
        for bad in (dict(free="0"), dict(swing_rho_pct="20"), dict(dsigma_mS_per_m=".125"),
                    dict(sigma="nan"), dict(swing_sigma_pct="20")):
            with self.assertRaises(ValueError):
                convert.measures(valid | bad)


if __name__ == "__main__":
    unittest.main()
