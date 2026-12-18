"""Воспроизводимые малые испытания без решения поля."""

import tempfile
import unittest
from unittest.mock import patch
from itertools import product
from pathlib import Path
import drive
import gates
import layout
from parents import coverage, verify_retry, emit, read


def sample():
    rows = []
    groups = []
    for num, (name, anchor) in enumerate(layout.PILOT + [("U1_S_A", "U1_R2")]):
        for level in (1, 2):
            keys = []
            for q, policy in product((1024, 4096), ("nearest", "soft")):
                batch = f"{name}_{anchor}_L{level}_{policy}_Q{q}"
                row = dict(
                    anchor=anchor,
                    set_id=name,
                    level=level,
                    points=q,
                    policy=policy,
                    batch_id=batch,
                    source="original",
                    role="main" if (level, q) == (2, 4096) else "numerical_control",
                )
                rows.append(row)
                keys.append(batch)
            for s in ("real", "approx"):
                groups.append(dict(id=f"{num}-{level}-{s}", group=s, batch_ids=keys))
    return rows, groups


class Controls(unittest.TestCase):
    def test_inventory(self):
        frames, pairs = layout.inventory()
        self.assertEqual(list(map(len, frames.values())), [9, 3, 8, 7])
        self.assertEqual(
            sum(len(p["variants"]) for v in pairs.values() for p in v), 847
        )

    def test_missing_repeat(self):
        d, groups = sample()
        self.assertEqual(coverage(d), 10)
        with self.assertRaises(ValueError):
            coverage(d[1:])
        u, b = gates.cases(d, groups)
        self.assertEqual((len(u), b), (10, []))
        with self.assertRaises(ValueError):
            gates.cases(d, groups[1:])
        u, b = gates.cases(d, groups[:-2])
        self.assertEqual((len(u), len(b)), (8, 2))

    def test_crossed_groups(self):
        d, groups = sample()
        groups[0]["batch_ids"][0] = groups[-1]["batch_ids"][0]
        with self.assertRaises(ValueError):
            gates.cases(d, groups)

    def test_threshold(self):
        a = {r: {"zero": dict(z_ohm=0.0, dz_mohm=0.0)} for r in gates.REPEATS}
        a[1, 1024, "nearest"]["zero"]["z_ohm"] = 0.02
        self.assertEqual(max(t["ratio"] for t in gates.test_grid(a)), 1)
        a[1, 1024, "nearest"]["zero"]["z_ohm"] += 1.0e-6
        self.assertGreater(max(t["ratio"] for t in gates.test_grid(a)), 1)
        a[1, 4096, "soft"] = {}
        with self.assertRaises(ValueError):
            gates.test_grid(a)

    def test_retry_exclusion(self):
        d, _ = sample()
        ks = [x["batch_id"] for x in d[:8]]
        checks = []
        for k in ks:
            for a, b, tag in (
                ("_L1_", "_L2_", "mesh"),
                ("_Q1024", "_Q4096", "quadrature"),
            ):
                if a in k:
                    checks.append(
                        dict(
                            first=k,
                            second=k.replace(a, b),
                            kind=tag,
                            within=True,
                            ratio=0.5,
                            sign_disagreements=0,
                        )
                    )
        report = dict(
            key="k", answers=dict.fromkeys(ks), stage=0, held=[], checks=checks
        )
        self.assertEqual(verify_retry("k", ks, report), set(ks))
        checks[0]["sign_disagreements"] = 1
        with self.assertRaises(ValueError):
            verify_retry("k", ks, report)
        report["held"] = [k for k in ks if "nearest" in k]
        self.assertEqual(verify_retry("k", ks, report), {k for k in ks if "soft" in k})

    def test_recovery(self):
        d, g = sample()
        units, _ = gates.cases(d, g)
        job = dict(units=units)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with patch.object(drive, "execute", return_value=False) as do:
                self.assertFalse(drive.dispatch(folder, job, {}, folder, 2))
                self.assertEqual(do.call_count, 4)
                self.assertEqual(
                    read(folder / "status.json")["stage"], "real_control_failed"
                )
            with patch.object(
                drive, "execute", side_effect=lambda f, j, p, r, i: i != 4
            ) as do:
                self.assertTrue(drive.dispatch(folder, job, {}, folder, 2))
                self.assertEqual(do.call_count, 9)
                self.assertEqual(read(drive.checkpoint(folder, 9))["skip"], "real")
            (folder / "STOP").touch()
            with patch.object(drive, "execute") as do:
                self.assertFalse(drive.dispatch(folder, job, {}, folder, 2))
                do.assert_not_called()

    def test_changed_approval(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            emit(folder / "queue.json", {})
            with self.assertRaises(ValueError):
                drive.validate(folder, "0" * 64)


if __name__ == "__main__":
    unittest.main()
