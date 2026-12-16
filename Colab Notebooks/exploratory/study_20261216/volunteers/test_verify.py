"""Tests use synthetic records and the small de-identified tables only."""
import unittest
from dataclasses import replace
from math import comb

from audit_ct import Frame, KEYWORD, single
from audit_signals import check_focus, interval
from common import HERE, SESSIONS, read, unique
from sampling import deletion, interpolate, links, span, summarize, thinning


def synthetic():
    return [Frame("U1", 1, p, p * 10, 500 - p, 100 + p, 99 + p, False, False, 0, 0)
            for p in (1, 10, 27, 40, 61)]


class Sampling(unittest.TestCase):
    def test_irregular_clock(self):
        points = synthetic()
        self.assertEqual(span(p.t for p in points), 600)
        self.assertEqual(interpolate(points[0], points[-1], 100), 110)
        self.assertRaises(ValueError, interpolate, points[0], points[-1], 700)
        summary, rows = summarize(points)
        self.assertEqual(summary["pairs"], 10)
        self.assertEqual(summary["short_adjacent"], 2)
        self.assertEqual(summary["opposite_dH_dLV"], 4)
        self.assertEqual(summary["mae_neighbors_ml"], 0)
        self.assertEqual(rows[0]["neighbors_ml"], "")
        self.assertEqual(rows[-1]["loss_range_ml"], 21)

    def test_no_heldout_volume_leak(self):
        points = synthetic()
        original = deletion(points)
        points[2] = replace(points[2], lv=177)
        changed = deletion(points)
        self.assertEqual(original[2]["neighbors_ml"], 0)
        self.assertEqual(changed[2]["neighbors_ml"], 50)
        self.assertEqual(changed[2]["endpoints_ml"], 50)
        self.assertEqual(changed[2]["incident_transitions"], 2)
        self.assertEqual(sum(r["opposite_versions"] for r in links(points)), 1)

    def test_all_budgets(self):
        for size in (3, 4, 5):
            points = synthetic()[:size]
            points[1] = replace(points[1], lv=101)
            sweep = thinning(points)
            summary, _ = summarize(points)
            self.assertEqual(sum(r["comparisons"] for r in sweep), (size-2) * 2**(size-3))
            self.assertEqual(sweep[0]["mae_v2_ml"], summary["mae_endpoints_ml"])
            self.assertEqual(sweep[-1]["mae_v2_ml"], summary["mae_neighbors_ml"])
            for r in sweep:
                self.assertEqual(r["comparisons"], (size-2) * comb(size-3, r["retained"]-2))
                self.assertAlmostEqual(r["mae_v1_ml"], 0)

    def test_no_crossing(self):
        points = synthetic()
        for change in (dict(rr=2), dict(subject="U2"), dict(t=10), dict(pct=1)):
            altered = [points[0], replace(points[1], **change), *points[2:]]
            self.assertRaises(ValueError, thinning, altered)
        self.assertRaises(ValueError, links, [points[0], replace(points[1], rr=2)])
        self.assertRaises(ValueError, deletion, points[:2])

    def test_no_extra_frame(self):
        one = synthetic()[0]
        self.assertRaises(ValueError, unique, [one, one], lambda r: (r.subject, r.rr, r.pct))


class Inventory(unittest.TestCase):
    def test_single_does_not_make_a_cycle(self):
        fields = [dict(keyword=k, missing_instances=265, usable_complete_partition=False)
                  for k in (KEYWORD, "TemporalPositionIdentifier", "TriggerTime")]
        fields.append(dict(keyword="AcquisitionNumber", group_count=1, usable_complete_partition=False))
        source = dict(series=[dict(modality="CT", instances=265, unique_slice_positions_0_001mm=265,
                                   phase_candidates=fields)],
                      parsed_objects=265, dicm_signatures=272, rejected_candidates=[None] * 7)
        self.assertEqual(single(source), (265, 7))
        fields[0]["usable_complete_partition"] = True
        self.assertRaises(ValueError, single, source)

    def test_trigger_samples(self):
        self.assertEqual(interval("23.575", "40.646", 81795), 17071)
        self.assertEqual(interval(0, 8, 8000), 8000)
        for args in ((1, 1, 2000), (-1, 0, 100), (0, 8, 7999), (0.0001, 1, 1000)):
            self.assertRaises(ValueError, interval, *args)

    def test_swapped_sessions(self):
        # The frozen two-lead register is de-identified. Reject a substituted channel or day.
        pairs = read(SESSIONS / "pairs.csv")
        check_focus(pairs)
        target = next(i for i, p in enumerate(pairs) if p["record"] == "013")
        for changed in (dict(bei1="right100"), dict(participant="U1"), dict(date="2026-11-19"),
                        dict(cycles="4"), dict(posture="lying"), dict(start_s="0")):
            fake = list(pairs)
            fake[target] = dict(pairs[target], **changed)
            self.assertRaises(ValueError, check_focus, fake)

    def test_published_totals(self):
        static = read(HERE / "volunteers.csv")
        self.assertEqual([(r["subject"], r["dynamic_frames"]) for r in static],
                         [("U1", "12"), ("U2", "15"), ("U3", "0")])
        self.assertTrue(all(r["confirmed_CT_signal_sync"] == r["confirmed_ED_ES_pairs"] == "0"
                            for r in static))
        data = read(HERE / "signals.csv")
        self.assertEqual(sum(int(r["txt"]) for r in data), 58)
        self.assertEqual(sum(int(r["samples"]) for r in data), 4035076)
        windows = read(HERE / "windows.csv")
        self.assertEqual(sum(int(r["ge5"]) for r in windows), 23)
        self.assertEqual(sum(int(r["cycles_in_ge5_windows"]) for r in windows), 210)
        self.assertEqual(sum(int(r["samples_in_ge5_windows"]) for r in windows), 228484)

    def test_public_intervals(self):
        drops = read(HERE / "deletion.csv")
        times = read(HERE / "transitions.csv")
        sweep = read(HERE / "thinning.csv")
        self.assertEqual(len(times), 23)
        self.assertEqual(len(drops), 27)
        self.assertEqual(sum(bool(r["neighbors_ml"]) for r in drops), 19)
        self.assertEqual(sum(int(r["comparisons"]) for r in sweep), 721)
        for row in read(HERE / "rr.csv"):
            def local(r):
                return (r["subject"], r["rr"]) == (row["subject"], row["rr"])
            pts = row["pct"].split()
            transitions = [r for r in times if local(r)]
            self.assertEqual([(r["initial_pct"], r["final_pct"]) for r in transitions],
                             list(zip(pts, pts[1:])))
            self.assertEqual([r["pct"] for r in drops if local(r)], pts)
            self.assertTrue(all(float(r["dt_ms"]) < 140 for r in transitions))
            subset = [r for r in sweep if local(r)]
            self.assertEqual(subset[0]["mae_v2_ml"], row["mae_endpoints_ml"])
            self.assertEqual(subset[-1]["mae_v2_ml"], row["mae_neighbors_ml"])


if __name__ == "__main__":
    unittest.main()
