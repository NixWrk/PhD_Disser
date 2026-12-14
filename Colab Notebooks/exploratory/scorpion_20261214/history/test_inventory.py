"""Проверки снимка без запуска ноутбуков, расчётов и записи файлов."""
import csv
import fnmatch
import io
import subprocess
import unittest
from collections import Counter

import inventory as inv


def rows(name):
    with (inv.HERE / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class Snapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = {p: oid for p, _, _, oid in inv.tree()}

    def test_partition(self):
        counts = Counter()
        for r in rows("groups.csv"):
            counts[r["role"]] += int(r["tracked"])
        self.assertEqual(len(self.files), 5545)
        self.assertEqual(sum(counts.values()), len(self.files))
        self.assertEqual(counts, dict(frozen=1075, preserve=386, mixed=722, reuse=3,
                                      review=529, derived=72, legacy_code=20, outside=2738))
        frozen = [p for p in self.files if p.startswith(inv.REPORT)]
        self.assertEqual(len(frozen), 1062)
        self.assertTrue(all(inv.classify(p)[0] == "frozen" for p in frozen))

    def test_historical_locators(self):
        seen = set()
        for row in rows("historical.csv"):
            loc = row["tracked_locator"]
            matches = fnmatch.filter(self.files, loc) if "*" in loc else [loc]
            self.assertEqual(len(matches), 1)
            path, = matches
            self.assertEqual(self.files[path], row["git_blob"])
            self.assertNotIn(path, seen)
            seen.add(path)
        self.assertEqual(len(seen), 92)
        self.assertFalse(any(p.startswith((inv.REPORT, "Experiments/", inv.C + "archive/",
                                           inv.C + "scorpion_v2/", inv.E + "bmstu_inverse_")) for p in seen))
        self.assertFalse(any(p.endswith(("observations.csv", "pulse_inputs.csv", ".local.json")) for p in seen))

    def test_shared_inputs(self):
        for path, role in [(inv.C + "notebook_runtime.py", "mixed"),
                           (inv.C + "scorpion_v2/session_equipment.py", "mixed"),
                           (inv.E + "bmstu_inverse_20261111/scorpion.py", "mixed"),
                           (inv.M + "src/trkg4_lateral_cem_response.m", "reuse"),
                           (inv.C + "two_layer_model.py", "reuse"),
                           (inv.OUT + "lateral_real_application_20260915/observations.csv", "preserve")]:
            self.assertIn(path, self.files)
            self.assertEqual(inv.classify(path)[0], role)
        for path, expected in [(inv.FIG + "summary.csv", {"BMSTU": 19, "Scorpion": 15}),
                               (inv.E + "bmstu_inverse_20261111/baseline_estimates.csv",
                                {"BMSTU": 6, "Scorpion": 6})]:
            data = subprocess.check_output(["git", "cat-file", "blob", self.files[path]], cwd=inv.ROOT)
            self.assertEqual(Counter(r["series"] for r in csv.DictReader(
                io.StringIO(data.decode("utf-8-sig")))), expected)

    def test_equal_identity_is_not_equal_result(self):
        overlaps = {r["git_blob"]: int(r["tracked_paths"]) for r in rows("overlaps.csv")}
        self.assertEqual((len(overlaps), sum(overlaps.values())), (23, 47))
        for sub in ("", "broad/", "capped100/"):
            root = inv.OUT + "lateral_fat_inverse_20260916/" + sub
            a, b = root + "fits_inhale.csv", root + "fits_exhale.csv"
            x, y = self.files[a + ".identity.json"], self.files[b + ".identity.json"]
            self.assertEqual(x, y)
            self.assertEqual(overlaps[x], 2)
            if a in self.files and b in self.files:
                self.assertNotEqual(self.files[a], self.files[b])

    def test_rebuild(self):
        for name, result in inv.build(inv.tree()).items():
            self.assertEqual((inv.HERE / name).read_text(encoding="utf-8"), result)


if __name__ == "__main__":
    unittest.main()
