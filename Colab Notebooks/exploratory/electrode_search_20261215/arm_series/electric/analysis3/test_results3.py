"""Synthetic fixtures only. No solver, clinical input, queue worker or other private directory."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
if __package__:
    from . import results3 as r
else:
    import results3 as r

c, np = r.c, r.np
ROWS, EXCLUDED, SPECS, MATCHES = c.catalog()
BASES = sorted({row["base"] for row in ROWS})
SETUPS = {row["base"]: row for row in ROWS}
PRIVATE = Path(__file__).resolve().parent / "private"
MATERIAL = {"soft": 0, "mixed10": 1, "core": 2, "layer10": 4, "both": 9}


def setUpModule():
    PRIVATE.mkdir(exist_ok=True)


def scale(base):
    n = len(SETUPS[base]["leads"].split("+"))
    return 2*BASES.index(base)+np.arange(1, n+1, dtype=float)


def fixture(row, grid):
    """Dyadic values allow exact checks, including interaction and matrix-to-vector extraction."""
    s = c.arm_data.FIXED.index(row["shape"])
    m = MATERIAL[row["material"]]
    w = scale(row["base"])
    d = (s + m + s*m) * w
    # Offsets only in inherited values. Same offset for each alternative within a setup.
    delta = (1, 0, -1, 0)[c.GRIDS.index(grid)]
    z = 20 + (d+delta)/1024
    j = (256 + d[:, None] + np.arange(11) + delta)/1024
    step = -1000. * (128 + d + delta)/65536
    j[:, 7] = -step
    if row["material"] not in ("both", "core"):
        j[:, 9] = 0
    if row["material"] in ("soft", "core"):
        j[:, 10] = 0
    return dict(Z_ohm=z, J_ohm=j, heart_step_mohm=step)


def samples():
    return {(*g, row["id"]): fixture(row, g) for row in ROWS for g in c.GRIDS}


def stress():
    results = samples()
    # Cancellation for absolute Z. Other grids unchanged.
    results[2, "inherit", "U1_A_reference_mixed10"]["Z_ohm"][0] += .5
    # Stable absolute Z does not imply stability of a small step.
    results[2, "inherit", "U2_A_T4_reference_core"]["heart_step_mohm"][0] *= -1
    # A stable joint response need not permit an inference about interaction.
    results[2, "inherit", "U1_A_T4_reference_both"]["Z_ohm"][1] -= 3*scale("U1_A_T4")[1]/1024
    # L1 alone fails. This must not change the L2 comparison.
    results[1, "inherit", "U2_A_R100_junction_core"]["Z_ohm"][0] += 1
    return results


def task(row):
    return dict(row, hold="", leads=row["leads"].split("+"), after=row["after"].split())


def fake_reply(t, item):
    n = len(t["leads"])
    modes = {}
    for mode in ("base", "heart_down"):
        mat = np.eye(2*n)*100
        for i, z in enumerate(item["Z_ohm"]):
            if mode == "heart_down":
                z += item["heart_step_mohm"][i]/1000
            mat[2*i+1, 2*i] = mat[2*i, 2*i+1] = z
        modes[mode] = dict(subject=t["subject"], level=2, leads=t["leads"], mode=mode,
                           rho=c.recipes.densities(mode), T=mat.tolist(), J=item["J_ohm"].tolist(),
                           qc=dict(factorizations=1, right_hand_sides=2*n,
                                   system_relative_residual=0., reciprocity_ohm=0.))
    return dict(id=t["id"], level=2, version="synthetic", integration="fresh", modes=modes)


def csv_rows(out, name):
    with (out / (name+".csv")).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def panels(records, bases):
    cells, inventory = c.collect(records, ROWS)
    raw = {b: c.raw_panel(cells[b]) for b in bases}
    effects = {b: c.contrasts(cells[b], raw[b], SPECS) for b in bases}
    return raw, effects, inventory


class DesignTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(BASES), 16)
        self.assertEqual(Counter(x["subject"] for x in ROWS), {"U1": 180, "U2": 300})
        self.assertEqual(Counter(x["exclusion"] for x in EXCLUDED),
                         {"CT_cut": 120, "shift_review": 80, "CT_cut+shift_review": 20})
        self.assertEqual(sum("T3" in x["leads"] for x in ROWS), 120)
        self.assertFalse(any("T3" in x["leads"] and x["subject"] == "U1" for x in ROWS))
        self.assertEqual(sum(x["caution"] == "posterior_contour" for x in ROWS), 300)
        self.assertEqual(sum(int(x["disputed_U2"]) for x in ROWS), 180)
        self.assertEqual(sum(x["subject"] == "U1" for x in MATCHES), 8)
        self.assertEqual(len({(x["minus"], x["plus"]) for x in MATCHES}), 32)

    def test_geometry_guard(self):
        original = c.pinned
        def shifted(name):
            table = original(name)
            if name == "volumes.csv":
                table[-1]["shift_mm"] = "0.25"
            return table
        with patch.object(c, "pinned", shifted), self.assertRaisesRegex(ValueError, "displaced"):
            c.catalog()
        with patch.dict(c.PINS, {"design.csv": "changed"}), self.assertRaisesRegex(ValueError, "source"):
            c.catalog()

    def test_unexpected_key_fails_before_writing(self):
        k = ROWS[0]["id"]
        with tempfile.TemporaryDirectory(dir=PRIVATE) as out:
            for key in [(0, "fresh", k), (True, "fresh", k), (1, "unknown", k),
                        (1, "fresh", "U1_A_T3_reference_soft"), (2, "fresh", "U2_A_shift_soft"),
                        (1, "fresh", k, "extra")]:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "key"):
                    r.summarize(Path(out), {key: None})
            self.assertFalse(list(Path(out).iterdir()))

    def test_invalid_array(self):
        row = ROWS[0]
        record = fixture(row, c.GRIDS[0])
        for bad in [None, dict(record, extra=0), dict(record, Z_ohm=[0, 0]),
                    dict(record, J_ohm=np.ones((2, 9))), dict(record, Z_ohm=np.ones(1)),
                    dict(record, Z_ohm=np.array([0., np.inf])),
                    dict(record, Z_ohm=np.array([0., np.nan])),
                    dict(record, Z_ohm=np.array([1j, 1j])),
                    dict(record, heart_step_mohm=np.array([True, False]))]:
            with self.assertRaises(ValueError):
                c.validate(bad, row)
        for column, message in [(9, "unassigned_bone"), (10, "unassigned_fat")]:
            item = fixture(row, c.GRIDS[0])
            item["J_ohm"][1, column] = .125
            with self.assertRaisesRegex(ValueError, message):
                c.validate(item, row)


class CriteriaTests(unittest.TestCase):
    @staticmethod
    def check(values):
        x = np.broadcast_to(np.array(values, float), (14, 4))
        return c.screen(x, raw=True)

    def test_absolute_limit_and_one_percent(self):
        chk = self.check([1, 1, 1, 1.02])
        self.assertEqual((chk.l2[0], chk.one2[0]), (0, 0))
        self.assertEqual(self.check([20, 20, 20, 20.125]).l2[0], c.REMAP | c.TOTAL)
        self.assertEqual(self.check([0, 0, 0, 0]).one2[1], 0)
        self.assertEqual(self.check([0, .02, 0, 0]).l2[0], 0)
        self.assertEqual(self.check([20, 20, 21, 20]).l2[0], c.MESH | c.REMAP)
        self.assertTrue(self.check([20, 20, 21, 20]).hidden[0])
        # Tolerance for the mesh component uses I2, not F2.
        self.assertTrue(self.check([20.1201, 20.1201, 20., 20.1]).l2[0] & c.MESH)

    def test_signed_changes_and_boundaries(self):
        chk = self.check([50, 1, 2, 1])
        self.assertEqual(chk.l2[2], c.MESH | c.REMAP)
        self.assertTrue(chk.hidden[2])
        self.assertEqual(chk.l1[2], c.REMAP)
        np.testing.assert_array_equal(chk.changes[2], [-49, 1, -1, 0])
        self.assertTrue(self.check([1, 1, 0, 1]).hidden[2])
        self.assertTrue(self.check([1, 1, -1, 1]).l2[2] & c.SIGN_MESH)
        self.assertTrue(self.check([1, 1, 1, -1]).l2[2] & c.SIGN_TOTAL)
        self.assertFalse(self.check([1, 1, 1, -1]).hidden[2])
        self.assertTrue(self.check([0, 0, 0, 0]).l2[2] & c.ZERO)
        self.assertEqual(self.check([-5, -5, -3, -4]).l2[2], 0)
        self.assertEqual(self.check([np.nan, 2, 2, 2]).l2[2], 0)
        self.assertEqual(self.check([1, 2, np.nan, 2]).l2[2], c.MISSING)
        self.assertEqual(self.check([1, 2, np.nan, 2]).one2[0], 1)
        self.assertEqual(self.check([1, 2, np.nan, np.nan]).one2[0], -1)

    def test_independent_scalar_screens(self):
        rng = np.random.default_rng(20261215)
        x = rng.integers(-5, 6, size=(1000, 4))/16.
        data = np.broadcast_to(x[:, None], (len(x), 14, 4))
        result = c.screen(data, raw=True)
        for j, (i, a, b, d) in enumerate(x):
            zpass = all(abs(u-v) <= .02+.005*abs(v) for u, v in ((a,b), (b,d), (a,d)))
            effect = (min(a,b,d) > 0 or max(a,b,d) < 0) and max(abs(a-b),abs(b-d),abs(d-a)) < abs(d)
            end = a*d > 0 and abs(d-a) < abs(d)
            self.assertEqual(result.l2[j, 0] == 0, zpass)
            self.assertEqual(result.l2[j, 2] == 0, effect)
            self.assertEqual(result.hidden[j, 0], abs(d-a) <= .02+.005*abs(d) and not zpass)
            self.assertEqual(result.hidden[j, 2], end and not effect)
            self.assertEqual(result.l1[j, 2] == 0, i*a > 0 and abs(i-a) < abs(a))
            self.assertEqual(result.l1[j, 0] == 0, abs(i-a) <= .02+.005*abs(a))
        # A contrast of Z uses the effect criterion even in the first two columns.
        np.testing.assert_array_equal(c.screen(data).l2[:, 0], result.l2[:, 2])


class ContrastTests(unittest.TestCase):
    def test_all_pair_orders_and_identity(self):
        _, panels_by_base, _ = panels(samples(), BASES)
        # Independent expression for the shape x distribution contrast.
        # (5+4+5*4) - (5+1+5*1) - 4 + 1 = 15.
        for match in MATCHES:
            p, _, _ = c.pair_panel(match, SETUPS, panels_by_base)
            t = p.labels.index(("junction_x_distribution", "interaction"))
            for h, (a, b) in enumerate((("common", "common"), ("old", "new"))):
                def weight(key, channel):
                    base = match[key]
                    return scale(base)[base.split("_")[1:].index(match[channel])]
                difference = weight("plus", b)-weight("minus", a)
                np.testing.assert_array_equal(p.check.data[t, h, 0], np.full(4, difference*15/1024))
                np.testing.assert_array_equal(p.check.data[t, h, 2], np.full(4, -1000*difference*15/65536))
        bad = dict(MATCHES[0], subject="U2")
        with self.assertRaisesRegex(ValueError, "pair matching"):
            c.pair_panel(bad, SETUPS, panels_by_base)

    def test_heart_requires_resolved_derivative_difference(self):
        data = samples()
        base = "U2_A_T4"
        baseline = data[2, "inherit", base+"_reference_soft"]
        sample = data[2, "inherit", base+"_reference_core"]
        sample["J_ohm"][0, 7] = baseline["J_ohm"][0, 7]
        _, panels_by_base, _ = panels(data, [base])
        p = panels_by_base[base]
        t = p.labels.index(("reference_add_core", "change"))
        self.assertTrue(p.eligible()[t, 0, c.STEP])
        self.assertFalse(p.eligible()[t, 0, c.HEART])
        req = [q for q in ROWS if q["base"] == base]
        item, = [v for v in r.within(req, p, SPECS) if v["alternative"] == "reference_core"
                 and v["metric"] == "heart_step_mohm"]
        self.assertEqual((item["smaller_L2"], item["unresolved_inputs"]), ("", "A_Jheart"))

    def test_order_changes_even_with_stable_effects(self):
        # A and T4 are both resolved on L2, while their magnitude ordering flips.
        data = samples()
        base = "U2_A_T4"
        key = base+"_reference_mixed10"
        data[2, "inherit", key]["Z_ohm"][0] += 2/1024
        _, panels_by_base, _ = panels(data, [base])
        p = panels_by_base[base]
        t = p.labels.index(("reference_add_mixed10", "change"))
        self.assertTrue(p.eligible()[t, :, 0].all())
        req = [q for q in ROWS if q["base"] == base]
        item, = [v for v in r.within(req, p, SPECS) if v["alternative"] == "reference_mixed10"
                 and v["metric"] == "Z_ohm"]
        self.assertIn("sign_mesh", item["reason_L2"])
        self.assertEqual(item["smaller_L2"], "")

    def test_synthetic_response_and_original_compare_sets(self):
        # The retained T4 moves from slot 1 to slot 0. No reuse of an index across setups.
        left, right = "U1_A_T4", "U1_T4_R100"
        match, = [m for m in MATCHES if m["minus"] == left and m["plus"] == right]
        selected = [task(row) for row in ROWS if row["base"] in (left, right)]
        records = samples()
        replies = {}
        for t in selected:
            fixture_item = records[2, "fresh", t["id"]]
            replies[t["id"]] = reply = fake_reply(t, fixture_item)
            result = c.outcomes.response(t, reply, "synthetic", 2, "fresh")
            for key, array in result.items():
                np.testing.assert_array_equal(array, fixture_item[key])
            records[2, "fresh", t["id"]] = result
        reference, failures = c.outcomes.compare_sets(match, selected, replies, "synthetic", 2, "fresh")
        self.assertEqual(failures, {})
        _, effects, _ = panels(records, [left, right])
        paired, old, new = c.pair_panel(match, SETUPS, effects)
        for t, (label, part) in enumerate(paired.labels):
            got = paired.check.data[t, ..., -1]
            for field, column in (("Z_ohm", 0), ("J_ohm", slice(3, None)), ("heart_step_mohm", 2)):
                np.testing.assert_array_equal(got[:, column], reference[label][field][part])
        t = paired.labels.index(("reference_layer_minus_mix", "change"))
        np.testing.assert_array_equal(old[t, :, 0, -1], scale(left)[::-1]*3/1024)
        np.testing.assert_array_equal(new[t, :, 0, -1], scale(right)*3/1024)
        self.assertNotEqual(*paired.check.data[t, :, 0, -1])

    def test_all_factorial_terms_and_duplicate(self):
        base = "U2_A_T3"
        _, effects, _ = panels(samples(), [base])
        panel = effects[base]
        w = scale(base)
        for label, answers in (("reference_core_x_layer", (2, 4, 9, 6, 3)),
                               ("longer_x_both", (4, 9, 49, 13, 36)),
                               ("junction_x_distribution", (10, 3, 28, 13, 15))):
            for part, factor in zip(c.FACTORS, answers, strict=True):
                k = panel.labels.index((label, part))
                np.testing.assert_array_equal(panel.check.data[k, :, 0, -1], w*factor/1024)
                np.testing.assert_array_equal(panel.check.data[k, :, 2, -1], -1000*w*factor/65536)
                np.testing.assert_array_equal(panel.check.data[k, :, c.HEART, -1], 1000*w*factor/65536)
        group = [q for q in ROWS if q["base"] == base]
        refs = r.alternatives(group, panel, SPECS)
        self.assertEqual(len(refs), 29)
        self.assertEqual(panel.labels[refs["reference_both"]], ("reference_add_both", "change"))
        for v in r.shifts(group, panel, SPECS):
            if v["metric"] == "Z_ohm":
                self.assertEqual((v["eligible"], v["up"], v["down"]), (29, 29, 0))
                self.assertEqual(v["max_case_eligible"], "junction_both")
        for v in r.within(group, panel, SPECS):
            self.assertEqual(v["smaller_L2"], "A")

    def test_absence_is_not_an_effect_or_a_refusal(self):
        base = "U1_A"
        raw, effects, _ = panels(samples(), [base])
        panel = effects[base]
        idx = panel.labels.index(("reference_add_core", "change"))
        self.assertEqual(panel.check.l2[idx, 0, -1], c.ABSENT)
        self.assertEqual(panel.check.l2[idx, 0, -2], 0)
        self.assertTrue(panel.eligible()[idx, 0, -2])
        t = raw[base].labels.index("reference_core")
        self.assertEqual(raw[base].check.l2[t, 0, -1], c.ABSENT)
        self.assertFalse(raw[base].eligible()[t, 0, -1])

    def test_failures_preserved_with_missing_prerequisites(self):
        data = samples()
        base = "U1_A_T4"
        data[2, "fresh", base+"_reference_mixed10"]["Z_ohm"][0] = np.nan
        del data[1, "inherit", base+"_junction_both"]
        del data[2, "inherit", "U2_A_oval_both"]
        _, effects, inventory = panels(data, [base, "U2_A"])
        failed = {q["id"]: q for q in inventory if q["status"] != "ok"}
        self.assertEqual(failed[base+"_reference_mixed10"]["status"], "invalid")
        self.assertEqual(failed[base+"_reference_layer10"]["status"], "blocked")
        self.assertEqual(failed[base+"_junction_both"]["status"], "blocked")
        self.assertEqual(failed["U2_A_oval_both"]["status"], "missing")
        self.assertEqual(failed[base+"_reference_layer10"]["unavailable_after"], base+"_reference_mixed10")
        self.assertNotIn(base+"_reference_core", failed)
        other = effects["U2_A"]
        ix = other.labels.index(("oval_x_both", "first"))
        self.assertEqual(other.check.l2[ix, 0, 0], c.MISSING)
        self.assertTrue(np.isnan(other.check.data[ix, 0, 0, 2]))
        self.assertTrue(np.isfinite(other.check.data[ix, 0, 0, 3]))
        self.assertEqual(other.check.l2[other.labels.index(("oval_shape_at_soft", "change")), 0, 0], 0)
        self.assertEqual(sum(q["sequence_gap"] for q in inventory), 2)

    def test_hidden_instability_and_dependency_propagation(self):
        bases = ["U1_A", "U2_A_T4", "U1_A_T4", "U2_A_R100"]
        raw, effects, _ = panels(stress(), bases)
        single = raw["U1_A"]
        t = single.labels.index("reference_mixed10")
        self.assertTrue(single.check.hidden[t, 0, 0])
        self.assertEqual(single.check.l2[t, 0, c.HEART], 0)
        self.assertFalse(single.eligible()[t, 0, c.HEART])
        self.assertEqual(single.support[t, 0, c.HEART], c.SRC_Z)
        pair = raw["U2_A_T4"]
        t = pair.labels.index("reference_core")
        self.assertTrue(pair.eligible()[t, 0, :2].all())
        self.assertTrue(pair.check.hidden[t, 0, c.STEP])
        panel = effects["U1_A_T4"]
        joint = panel.labels.index(("reference_core_x_layer", "joint"))
        interaction = panel.labels.index(("reference_core_x_layer", "interaction"))
        self.assertTrue(panel.eligible()[joint, 1, 0])
        self.assertFalse(panel.eligible()[interaction, 1, 0])
        self.assertTrue(panel.check.hidden[interaction, 1, 0])
        control = raw["U2_A_R100"]
        t = control.labels.index("junction_core")
        self.assertEqual(control.check.l1[t, 0, 0], c.REMAP)
        self.assertTrue(control.eligible()[t, 0, 0])

    def test_pair_requires_both_constituent_effects(self):
        # A small one-sided effect reverses sign, but the difference remains large.
        data = samples()
        left, right = "U1_A_R100", "U1_T4_R100"
        data[2, "inherit", left+"_reference_mixed10"]["Z_ohm"][0] -= (scale(left)[0]+1)/1024
        match, = [m for m in MATCHES if m["minus"] == left and m["plus"] == right]
        _, effects, _ = panels(data, [left, right])
        joint, _, _ = c.pair_panel(match, SETUPS, effects)
        t = joint.labels.index(("reference_add_mixed10", "change"))
        self.assertEqual(joint.check.l2[t, 1, 0], 0)
        self.assertEqual(joint.support[t, 1, 0], c.MINUS)
        self.assertFalse(joint.eligible()[t, 1, 0])
        self.assertTrue(joint.eligible()[t, 0, 0])


def incomplete():
    data = samples()
    del data[2, "fresh", "U1_A_reference_mixed10"]
    data[2, "inherit", "U2_A_T3_oval_core"]["Z_ohm"][0] = np.inf
    del data[1, "inherit", "U2_A_T4_reference_soft"]
    del data[1, "fresh", "U1_T4_R100_longer_both"]
    return data


class FileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=PRIVATE)
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def verify(self, name, info):
        self.assertEqual(json.loads(json.dumps(info, allow_nan=False)), info)
        self.assertEqual(len(info["files"]), 11)
        self.assertEqual({p.name for p in self.out.iterdir()}, set(info["files"]))
        for file, props in info["files"].items():
            data = (self.out/file).read_bytes()
            self.assertEqual(c.queue.digest(data), props["sha256"])
            if file.endswith(".csv"):
                self.assertEqual(data.count(b"\n"), props["rows"]+1)
                self.assertNotIn(b",nan,", data)
                self.assertNotIn(b",inf,", data)
            self.assertNotIn(str(c.HERE).encode(), data)
        table = list(csv_rows(c.HERE, "verification"))
        entry, = [v for v in table if v["synthetic"] == name]
        for k, expected in entry.items():
            if k != "synthetic":
                actual = info
                for field in k.split("."):
                    actual = actual[field]
                self.assertEqual(actual, int(expected), k)
        text = (self.out/"result.md").read_text(encoding="utf-8")
        for file in info["files"]:
            if file != "result.md":
                self.assertIn("]("+file+")", text)
        self.assertNotIn("nan", text)
        self.assertNotIn("inf", text)
        self.assertNotIn("U1_A_T3", text)
        self.assertIn("posterior_contour", text)
        self.assertIn("мягкие ткани без отдельно выделенной жировой ткани", text)
        self.assertIn("Размещение электродных сборок", text)
        for group in csv_rows(self.out, "review"):
            self.assertEqual(int(group["rows"]), sum(int(group[k]) for k in
                             ("missing_L2", "absent_part", "failed_L2", "pass_L2")))
            self.assertEqual(int(group["pass_L2"]), int(group["eligible_L2"])+int(group["source_only_L2"]))
        return text

    def review_complete_tables(self, info, report):
        """Read the three tables as an independent consumer using scalar arithmetic."""
        roles = Counter()
        limits = {"U1": [], "U2": []}
        for table in ("mesh", "contrasts", "pairs"):
            totals = Counter()
            for x in csv_rows(self.out, table):
                i, a, b, y = [float(x[k]) for k in ("L1_inherit", "L1_fresh", "L2_inherit", "L2_fresh")]
                di, db, dr, dt = [float(x[k]) for k in ("remap_L1", "mesh_L2", "remap_L2", "total_L2")]
                self.assertEqual((di, db, dr, dt), (a-i, b-a, y-b, y-a))
                if table == "pairs":
                    roles[x["role"], x["subject"]] += 1
                    self.assertEqual(y, float(x["plus_L2_fresh"])-float(x["minus_L2_fresh"]))
                    self.assertEqual({q.split("_")[0] for q in (x["minus"], x["plus"])}, {x["subject"]})
                if x["status_L2"] == "absent":
                    self.assertIn(x["metric"], ("J_arm_fat_ohm", "J_arm_bone_ohm"))
                    self.assertTrue(i == a == b == y == 0 and x["eligible_L2"] == "0")
                    totals["absent_part"] += 1
                    continue
                if table == "mesh" and x["metric"] in ("Z_ohm", "Z_down_ohm"):
                    end = abs(dt) <= .02+.005*abs(y)
                    ok = end and abs(db) <= .02+.005*abs(b) and abs(dr) <= .02+.005*abs(y)
                    ok1 = abs(di) <= .02+.005*abs(a)
                else:
                    end = a*y > 0 and abs(dt) < abs(y)
                    ok = end and a*b > 0 and max(abs(db), abs(dr)) < abs(y)
                    ok1 = i*a > 0 and abs(di) < abs(a)
                self.assertEqual(ok, x["status_L2"] == "pass")
                self.assertEqual(ok1, x["status_L1"] == "pass")
                self.assertEqual(end and not ok, bool(int(x["hidden_L2"])))
                self.assertEqual(ok and not x["source_flags_L2"], bool(int(x["eligible_L2"])))
                self.assertEqual(max(abs(db), abs(dr), abs(dt)), float(x["max_drift_L2"]))
                totals["pass_L2" if ok else "failed_L2"] += 1
                totals["hidden_L2"] += int(end and not ok)
                if (table == "contrasts" and x["metric"] == "Z_ohm" and
                        x["contrast"] == "reference_layer_minus_mix" and int(x["eligible_L2"])):
                    limits[x["subject"]].append(y)
            for k, count in totals.items():
                self.assertEqual(info["counts"][table][k], count)
        self.assertEqual(roles, {(role, subject): n*210*14 for role in ("common", "substituted")
                                 for subject, n in (("U1", 8), ("U2", 24))})
        for owner, values in limits.items():
            line, = [v for v in report.splitlines() if v.startswith("**У"+owner[1]+".**")]
            for v in (min(values), max(values)):
                self.assertIn(format(v, "+.6g").replace(".", ","), line)

    def test_complete_replay_and_refusals(self):
        data = stress()
        before = {k: item["Z_ohm"].copy() for k, item in data.items()}
        info = r.summarize(self.out, data)
        self.assertTrue(info["complete"])
        self.assertEqual(info["terms"], 55+31*5)
        for k, v in before.items():
            np.testing.assert_array_equal(data[k]["Z_ohm"], v)
        report = self.verify("stress", info)
        self.assertIn("Полный набор", report)
        self.assertEqual(info["counts"]["mesh"]["total_L2"], 0)
        self.assertEqual(info["counts"]["mesh"]["heart_both_L2"], 898)
        self.assertEqual(info["counts"]["mesh"]["percent_checked_L2"], 1800)
        self.assertEqual(info["counts"]["mesh"]["absent_part"], 900)
        self.assertEqual(info["counts"]["contrasts"]["failed_L2"], 120)
        self.assertEqual(info["counts"]["pairs"]["failed_L2"], 216)
        warning, = [v for v in csv_rows(self.out, "factorial") if v["base"] == "U1_A_T4"
                    and v["channel"] == "T4" and v["metric"] == "Z_ohm"
                    and v["contrast"] == "reference_core_x_layer"]
        self.assertEqual((warning["joint_only_warning"], warning["uncertain"]), ("1", "interaction"))
        self.review_complete_tables(info, report)
        self.assertEqual(info, r.summarize(self.out, dict(reversed(list(data.items())))))
        del data[2, "fresh", "U1_A_reference_soft"]
        with self.assertRaisesRegex(ValueError, "immutable"):
            r.summarize(self.out, data)
        self.assertEqual(c.queue.digest((self.out/"result.md").read_bytes()),
                         info["files"]["result.md"]["sha256"])

    def test_partial_report(self):
        info = r.summarize(self.out, incomplete())
        self.assertFalse(info["complete"])
        text = self.verify("partial", info)
        self.assertIn("Неполный набор", text)
        self.assertEqual(info["counts"]["mesh"]["available_L1"], 12600-62*14)
        rows = [v for v in csv_rows(self.out, "mesh") if v["metric"] == "Z_ohm"]
        partial, = [v for v in rows if v["id"] == "U1_A_reference_layer10"]
        self.assertEqual(partial["status_L2"], "missing")
        self.assertEqual((partial["L2_fresh"], partial["remap_L2"], partial["total_L2"]), ("", "", ""))
        self.assertTrue(partial["mesh_L2"])
        for v in rows:
            if v["base"] == "U2_A_T4":
                self.assertEqual((v["status_L1"], v["status_L2"], v["eligible_L2"]),
                                 ("missing", "pass", "1"))
            if v["id"] == "U2_A_T3_oval_both":
                self.assertEqual((v["L2_inherit"], v["status_L2"], v["one_percent_L2"]),
                                 ("", "missing", "1"))
        missing = [v for v in csv_rows(self.out, "within") if v["base"] == "U2_A_T3"
                   and v["alternative"] == "oval_both"]
        self.assertEqual(len(missing), 3)
        self.assertTrue(all(v["reason_L2"] == "incomplete" and v["smaller_L2"] == "" for v in missing))

    def test_no_answers(self):
        info = r.summarize(self.out, {})
        self.assertFalse(info["complete"])
        text = self.verify("empty", info)
        for counts in info["counts"].values():
            self.assertEqual(counts["rows"], counts["missing_L2"])
            self.assertEqual(counts["eligible_L2"], 0)
        for row in csv_rows(self.out, "shifts"):
            self.assertEqual((row["observed"], row["min_all"], row["max_eligible"]), ("0", "", ""))
        self.assertIn("Установить направление изменения по этим данным нельзя", text)


def demo():
    """Reproducible labelled synthetic files, never a submission to a worker."""
    dest = PRIVATE / "synthetic"
    dest.mkdir(parents=True, exist_ok=True)
    c.queue.write(dest/"SYNTHETIC.txt", "Только синтетические значения из test_results3.stress().\n".encode())
    info = r.summarize(dest, stress())
    c.queue.write(dest/"counts.json", c.queue.encode(info))
    print(c.queue.encode(info).decode(), end="")


if __name__ == "__main__":
    if sys.argv[1:] == ["--demo"]:
        demo()
    else:
        unittest.main()
