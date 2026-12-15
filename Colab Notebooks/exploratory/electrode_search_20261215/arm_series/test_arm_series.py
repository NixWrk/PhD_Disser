"""Tests use published tables and small fixtures. Temporary files stay in private/."""
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from arm_data import (FIXED, MATERIALS, MODES, PRIVATE, STATUS, check_masks,
                      clear_of_disks, disjoint, locked, np, queue, unique, volume)
from design import compare, contrasts, dry, leads, matched_pairs, sessions, tasks
from outcomes import compare_sets, mesh_check, paired, response
from recipes import densities, fold, historical, inheritance, weights

BASE = leads()
LINKS = sessions(BASE)
PLAN = tasks(BASE, LINKS)


def trial(t, scale=1):
    """Invented numbers only. Offset cancels in each within-set difference."""
    n = len(t["leads"])
    a = int(t["shape"] == "junction")
    b = int(t["material"] in ("both", "layer10"))
    modes = {}
    for mode in MODES:
        mat = np.eye(2 * n) * 100
        for i in range(n):
            change = scale * (i + 1) * (2 * a + 3 * b + 5 * a * b)
            z = 10 * scale + change + (.001 * (1 + change) if mode == "heart_down" else 0)
            mat[2*i, 2*i+1] = mat[2*i+1, 2*i] = z
        modes[mode] = dict(subject=t["subject"], level=0, leads=t["leads"], mode=mode,
                           rho=densities(mode), T=mat.tolist(), J=np.zeros((n, 11)).tolist(),
                           qc=dict(factorizations=1, right_hand_sides=2*n,
                                   system_relative_residual=0., reciprocity_ohm=0.))
    return dict(id=t["id"], level=0, version="example", integration="fresh", modes=modes)


class ArmTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(PLAN), 700)
        self.assertEqual(Counter(t["hold"] for t in PLAN),
                         {"": 480, "CT_cut": 120, "shift_review": 80, "CT_cut+shift_review": 20})
        active = [t for t in PLAN if not t["hold"]]
        self.assertEqual(sum(bool(t["flag"]) for t in active), 300)
        self.assertEqual(sum(t["disputed_U2"] for t in active), 180)
        self.assertTrue(all(t["shape"] in FIXED and
                            (t["subject"] == "U2" or "T3" not in t["leads"]) for t in active))
        self.assertTrue(any("T3" in t["leads"] for t in active))

    def test_sessions(self):
        self.assertEqual(len(LINKS["U1_A_T4"]), 0)
        self.assertEqual(LINKS["U2_A_T3"][0]["record"], "013")
        self.assertEqual(LINKS["U2_A_T4"][0]["record"], "014")
        self.assertEqual(LINKS["U2_T4_R100"], [])
        self.assertEqual(sorted(r["pulse"] for r in LINKS["U2_A_R100"]), ["candidate", "insufficient"])
        self.assertEqual(sum(map(len, LINKS.values())), 10)

    def test_dependency_order(self):
        queue.validate_plan(dict(tasks=PLAN))
        with self.assertRaises(ValueError):
            queue.validate_plan(dict(tasks=list(reversed(PLAN))))
        for t in PLAN:
            if t["material"] == "both":
                self.assertTrue({"core", "layer10"} <= {k.split("_")[-1] for k in t["after"]})

    def test_volume_order(self):
        xyz = np.vstack([np.zeros((1, 3)), np.eye(3)])
        self.assertAlmostEqual(volume(xyz, [[0, 1, 2, 3]])[0], 1/6000)
        for vertices in ([[1, 0, 2, 3]], [[0, 1, 1, 3]]):
            with self.assertRaises(ValueError):
                volume(xyz, vertices)

    def test_mask_corruption(self):
        for f in ([0., .1], [.1, .1], [-.3, .5], [np.nan, 0.]):
            with self.assertRaises(ValueError):
                check_masks(np.array([1., 0.]), np.array(f), np.ones(2))
        check_masks(np.array([1., 0.]), np.array([0., .2]), np.ones(2))

    def test_indices(self):
        for ix in ([-1, 2], [1, 1], [1, 3], [2, 1]):
            with self.assertRaises(ValueError):
                unique(np.asarray(ix), 3)
        with self.assertRaises(ValueError):
            disjoint([2, 4], [4, 5])

    def test_locked(self):
        with self.assertRaises(ValueError):
            locked([1], [1], [0], [0])
        with self.assertRaises(ValueError):
            locked([1], [2], [0], [-.25])

    def test_swept_triangle(self):
        a = np.array([[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]])
        b = a + [0., 0., 6.]
        for centre, ok in (([0., 0., 3.], False), ([0., 0., 10.], True)):
            args = (a, b, [[0, 1, 2]], [(np.asarray(centre), 1.)])
            if ok:
                self.assertEqual(clear_of_disks(*args), 3.)
            else:
                with self.assertRaises(ValueError):
                    clear_of_disks(*args)

    def test_partition(self):
        z = np.array([1, 2, 3, 4, 0])
        w = weights(z, np.array([0, 0, .4, 0, 0]), np.array([.1, 0, 0, 0, 0]))
        np.testing.assert_array_equal(w.argmax(1), np.arange(5))
        np.testing.assert_allclose(fold(w).sum(1), 1)
        with self.assertRaises(ValueError):
            weights(z, np.zeros(5), np.ones(5) * .1)
        with self.assertRaises(ValueError):
            fold(w[:, :9])

    def test_barycentric(self):
        xyz = np.vstack([np.zeros((1, 3)), np.eye(3)])[None, ...]
        w = np.eye(4)[None, ...]
        w[0, 1] = [.5, .5, 0, 0]
        before, after, f = inheritance([0], w, xyz, 2 * xyz, np.array([[.9, .1]]))
        np.testing.assert_allclose(after, 2 * before)
        np.testing.assert_allclose(f[0], [.9, .1])
        for arg in (([1], w), ([0], -w), ([0], w[:, ::-1, :][:, [0, 1, 3, 2]])):
            with self.assertRaises(ValueError):
                inheritance(*arg, xyz, xyz, f)

    def test_signed_contrasts(self):
        valid = {s + "_" + m for s in FIXED for m in MATERIALS}
        specs = list(contrasts())
        self.assertEqual(len({q["name"] for q in specs}), 86)
        for q in specs:
            self.assertTrue({q[k] for k in ("q00", "q10", "q01", "q11")} <= valid | {""})
        q = next(q for q in specs if q["name"] == "junction_x_both")
        v = dict(reference_soft=4, junction_soft=6, reference_both=1, junction_both=0)
        self.assertEqual(compare(v, q), dict(first=2, second=-3, joint=-4, additive=-1, interaction=-3))
        del v["junction_soft"]
        self.assertIsNone(compare(v, q))

    def test_two_channels(self):
        match, = [v for v in matched_pairs(BASE) if v["old"] == "T3" and v["new"] == "T4"
                  and v["common"] == "R100"]
        self.assertEqual(len(list(matched_pairs(BASE))), 32)
        replies = {t["id"]: trial(t, 1 if t["base"] == match["minus"] else 3)
                   for t in PLAN if t["base"] in (match["minus"], match["plus"]) and not t["hold"]}
        result, rejected = compare_sets(match, PLAN, replies, "example", 0, "fresh")
        self.assertFalse(rejected)
        cell = result["junction_x_both"]
        np.testing.assert_allclose(cell["Z_ohm"]["interaction"], [20, 10])
        np.testing.assert_allclose(cell["heart_step_mohm"]["interaction"], [20, 10])
        np.testing.assert_allclose(cell["Z_ohm"]["joint"], [40, 20])
        del replies["U2_T3_R100_reference_layer10"]
        values, failed = paired("U2_T3_R100", PLAN, replies, "example")
        self.assertEqual(failed["U2_T3_R100_junction_both"], "blocked")
        self.assertIsNone(values["junction_x_both"]["Z_ohm"])
        self.assertIsNotNone(values["junction_x_core"]["Z_ohm"])

    def test_bad_reply(self):
        t = next(v for v in PLAN if v["id"] == "U2_A_R200_reference_soft")
        for field in ("version", "level", "integration", "id"):
            with self.assertRaises(ValueError):
                response(t, dict(trial(t), **{field: "other"}), "example", 0, "fresh")
        for field in ("J", "T", "rho", "residual", "electrode", "mode", "reversed"):
            res = trial(t)
            q = res["modes"]["base"]
            if field == "J": q["J"][0][9] = 1.
            if field == "T": q["T"][0][1] += .2
            if field == "rho": q["rho"][10] = np.nan
            if field == "residual": q["qc"]["system_relative_residual"] = 1e-7
            if field == "electrode": q["leads"] = ["A", "R100"]
            if field == "reversed": q["leads"] = ["R200", "A"]
            if field == "mode": del res["modes"]["base"]
            with self.assertRaises(ValueError):
                response(t, res, "example", 0, "fresh")

    def test_mesh(self):
        r = mesh_check([1, 3, 0], [1.01, 3.04, 0], [.5, -.1, 2], [.4, .1, 1])
        np.testing.assert_array_equal(r["base_limit"], [True, False, True])
        np.testing.assert_array_equal(r["one_percent"], [True, False, False])
        np.testing.assert_array_equal(r["unresolved"], [False, True, True])

    def test_prior(self):
        np.testing.assert_allclose([r["delta_ohm"] for r in historical()], [1.012567438, .860044772])

    def test_queue_rejection_and_resume(self):
        PRIVATE.mkdir(exist_ok=True)
        a = dict(id="a", subject="U2", shape="reference", material="soft", hold="")
        plan = dict(tasks=[a, dict(a, id="b", after=["a"]), dict(a, id="c", hold="CT_cut")])
        geo = {("U2", "reference", "soft"): dict(status=STATUS, min_ratio=.8, shift_mm=0,
                                                max_fat_error_ml=0)}
        with tempfile.TemporaryDirectory(dir=PRIVATE) as folder:
            out, s = dry(Path(folder), plan, geo)
            self.assertEqual(s, {"a": "ok", "b": "ok", "c": "excluded"})
            self.assertEqual(s, dry(Path(folder), plan, geo)[1])
            (out / "a/accepted.json").write_bytes(b"{}")
            self.assertEqual(dry(Path(folder), plan, geo)[1],
                             {"a": "invalid", "b": "blocked", "c": "excluded"})
        with tempfile.TemporaryDirectory(dir=PRIVATE) as folder:
            next(iter(geo.values()))["min_ratio"] = 0
            self.assertEqual(dry(Path(folder), plan, geo)[1],
                             {"a": "rejected", "b": "blocked", "c": "excluded"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
