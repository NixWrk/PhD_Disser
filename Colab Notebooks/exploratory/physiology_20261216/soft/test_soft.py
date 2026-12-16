import csv
from decimal import Decimal as D
from fractions import Fraction as F
import re
import unittest

from derive import ROOT, derive, fraction, fraction_change, read, validate, net_systolic, verify_inputs


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.rows = read("evidence.csv")
        self.v = read("versions.csv")

    def test_inventory(self):
        verify_inputs()
        validate(self.rows, self.v)
        self.assertEqual(len(self.v), 16)
        self.assertEqual(len({r["sha256"] for r in self.v}), 16)
        self.assertTrue(all(re.fullmatch("[0-9a-f]{64}", r["sha256"]) for r in self.v))
        keys = {r["record"]: r["version"] for r in self.v}
        self.assertEqual([keys[k] for k in ("C4NFFN5B", "WH2L4R2Z", "7BKU8B9U")],
                         ["5TAICDI6", "ZMDMD6XC", "78J7TICA"])

    def test_units_and_values(self):
        table = derive(self.rows)
        self.assertEqual([r[1] for r in table[1:]], ["3.432","0.104","2.496","4.472","85.4","0.047619"])
        self.assertEqual(fraction(D("3.3"), D("1.04")), D("0.03432"))
        self.assertEqual(D("1000")*(D("0.1876")-D("0.1022")), D(table[5][1]))
        with (ROOT/"derived.csv").open(encoding="utf-8", newline="") as f:
            self.assertEqual(table, list(csv.reader(f)))

    def test_no_flow_or_artificial_zero(self):
        for col, value in (("pulse","0"), ("pulse","мл/мин"), ("delay","0 мс"), ("limits","")):
            rows = [dict(r) for r in self.rows]
            next(r for r in rows if r["tissue"].startswith("подкожная"))[col] = value
            with self.assertRaises(ValueError):
                validate(rows, self.v)

    def test_signal_reference(self):
        next(r for r in self.rows if "ITM" in r["observable"])["reference"] = "зубец R ЭКГ"
        with self.assertRaises(ValueError):
            validate(self.rows, self.v)

    def test_reject_different_unit(self):
        self.rows[0]["baseline"] = self.rows[0]["baseline"].replace("мл/100 г","мл/100 мл")
        with self.assertRaises(ValueError):
            derive(self.rows)

    def test_fraction_with_deformation(self):
        for dv in map(F, (-2, 0, 2)):
            b, v, change = F(2), F(10), F(1)
            self.assertEqual(fraction_change(b, v, change, dv), (b+change)/(v+dv)-b/v)
        self.assertEqual(fraction_change(F(2), F(10), F(1), F(5)), 0)

    def test_domain(self):
        for x, density in ((-1, 1), (100, 2), (1, 0)):
            with self.assertRaises(ValueError):
                fraction(x, density)
        for args in ((1, 0, 0, 1), (0, 1, 1, -1), (1, 2, 2, 0), (1, 2, -2, 0)):
            with self.assertRaises(ValueError):
                fraction_change(*args)

    def test_patterson_model_and_counterexample(self):
        self.assertEqual(net_systolic(F(5), 70, 1, F(1,3)), F(1,21))
        self.assertEqual(net_systolic(F(5), 70, 1, 1), 0)
        self.assertEqual(net_systolic(F(5), 70, F(1,3), F(1,3)), 0)
        with self.assertRaises(ValueError):
            net_systolic(5, 70, 1, -1)

    def test_flow_not_volume(self):
        # Four equal duration bins, arbitrary units, same inflow in both cases.
        qin = [3, 3, 1, 1]
        excursions = []
        for qout in (qin, [2, 2, 2, 2]):
            self.assertEqual(sum(qin), sum(qout))
            delta = [0]
            for a, b in zip(qin, qout):
                delta.append(delta[-1] + a - b)
            self.assertEqual(delta[-1], 0)
            excursions.append(max(delta) - min(delta))
        self.assertEqual(excursions, [0, 2])

    def test_dimensionless_identity(self):
        # Exact difference and first-order term of the reciprocal, no tissue parameters.
        for u in (F(-1, 3), F(0), F(1, 5)):
            self.assertEqual(1/(1+u)-1 + u, u*u/(1+u))


if __name__ == "__main__":
    unittest.main()
