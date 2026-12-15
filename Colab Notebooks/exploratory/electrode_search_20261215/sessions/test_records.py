import unittest

from records_check import SOURCES, availability, read, render, HERE


class TestSessions(unittest.TestCase):
    def setUp(self):
        self.rows = [read(p) for p in SOURCES]

    def test_receipt(self):
        for name, body in render().items():
            self.assertEqual(body, (HERE / name).read_text(encoding="utf-8"))

    def test_distinct_pairs(self):
        records = availability(self.rows)
        self.assertEqual(len(records), 31)
        oct5 = [r for r in records if r["date"] == "2026-10-05"]
        self.assertEqual(sum(int(r["samples"]) for r in oct5), 458897)
        self.assertTrue(all(r["bei1"] == "arms" and r["bei2"].startswith("teps") for r in oct5))
        nov = [r for r in records if r["date"] == "2026-11-19"]
        self.assertEqual(sum(int(r["samples"]) for r in nov), 1719833)
        self.assertTrue(all(r["bei1"].startswith("right") for r in nov))
        arms = [r for r in nov if r["bei2"] == "arms"]
        self.assertEqual(len(arms), 16)
        self.assertEqual(sum(r["pulse"] == "candidate" for r in arms), 11)
        self.assertEqual(sum(r["pulse"] == "candidate" for r in nov), 17)
        self.assertEqual(sum(r["cycles"] == "" for r in nov), 2)
        self.assertEqual(sum(r["cycles"] == "0" for r in nov), 3)
        self.assertEqual(sum(int(r["whole_cycles"]) >= 5 for r in nov), 19)
        self.assertEqual(sum(r["pulse"] == "candidate" and r["timing_emg"] == "2"
                             for r in arms), 8)

    def test_invalid_inputs(self):
        for table, field, value in [(0, "lead2", "ТЕПС-7"), (1, "record", "012"),
                                   (3, "n", "0"), (4, "new_ecg", "2"),
                                   (5, "samples", "1"), (6, "start_s", "11"),
                                   (7, "ch1_pulse_ptp_median_mohm", "0"), (8, "z_ohm", "nan")]:
            with self.subTest(field=field):
                old = self.rows[table][0][field]
                self.rows[table][0][field] = value
                with self.assertRaises(ValueError):
                    availability(self.rows)
                self.rows[table][0][field] = old

    def test_overlapping_bins_and_duplicates(self):
        self.rows[5].append(self.rows[5][0])
        with self.assertRaises(ValueError):
            availability(self.rows)
        self.rows[5].pop()
        a, b = self.rows[5][:2]
        b["start_data_index"] = a["start_data_index"]
        b["end_data_index_exclusive"] = str(int(b["start_data_index"])+int(b["samples"]))
        with self.assertRaises(ValueError):
            availability(self.rows)


if __name__ == "__main__":
    unittest.main()
