"""Тесты в один поток. Первичные маски нужны только для класса Local."""
from itertools import combinations
import unittest

import inputs7 as src
from inputs7 import PRIVATE, HERE, check, close, read, sha, angle, np, ph
import geometry7 as g
import run7 as r
import screen7 as s
from scipy.spatial.transform import Rotation


def fake(pct, location=(0., 0., 0.), scale=1., turn=0., ratio=1., subject="U1", rr=1):
    return dict(pct=pct, index=pct, subject=subject, rr=rr, t_ms=pct*10, rr_ms=1000.,
                H_ml=4*np.pi/3000*scale**3, center=list(location), radius=scale, sha="synthetic",
                radii=[2*scale*ratio, scale/ratio, .5*scale],
                axes=Rotation.from_euler("z", turn, degrees=True).as_matrix().tolist())


class Geometry(unittest.TestCase):
    def setUp(self):
        self.a = fake(10)
        self.b = fake(20, (1., 2., 3.), 1.1, 25., 1.04)
        self.pivot = np.array([4., 5., 6.])

    def test_refusals(self):
        for other in (fake(20, rr=2), fake(20, subject="U2"), fake(20, subject="U3"),
                      fake(10), fake(5), {**self.b, "t_ms": 150.}):
            with self.assertRaises((ValueError, AssertionError)):
                g.batch(self.a, other, self.pivot)
        with self.assertRaises(ValueError):
            g.recipe(self.a, self.b, self.pivot, "sphere", "R")
        with self.assertRaises(ValueError):
            src.reduced(np.ones((4, 4, 4)), np.eye(4))

    def test_rotation_sign(self):
        axes = np.array(self.b["axes"])
        for sign in ([1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
            changed = dict(self.b, axes=axes @ np.diag(sign))
            close(g.rot(self.a, changed), axes)
        close(angle(g.rot(self.b, self.a)), 25)

    def test_decomposition(self):
        d = g.batch(self.a, self.b, self.pivot)
        self.assertEqual(len(d), 38)
        for name, item in d.items():
            expected = self.b if "V" in item["factors"] else self.a
            close(item["volume_ml"], expected["H_ml"])
            close(item["center_mm"], self.pivot + (np.array([1., 2., 3.]) if item["T"] == "xyz" else 0))
            if name.startswith("native"):
                T = np.array(item["source_lps_to_static_lps"])
                donor = self.a if item["source"] == 10 else self.b
                close(np.linalg.det(T[:3, :3])*donor["H_ml"], expected["H_ml"])
        def lin(k):
            return np.array(d["native_"+k]["source_lps_to_static_lps"])[:3, :3]

        close(lin("R") @ lin("D") * 1.1, np.eye(3))
        close(lin("VTRP") @ np.diag(self.a["radii"]),
              np.array(self.b["axes"]) @ np.diag(self.b["radii"]))
        q = d["ellipsoid_VTRD"]["Q_mm_inv2"]
        B = np.array(self.b["axes"]) * self.b["radii"]
        close(B.T @ q @ B, np.eye(3))

    def test_points(self):
        item = g.recipe(self.a, self.b, self.pivot, "native", "T")
        z = np.array(item["center_mm"])+np.array([[0, 0, 0], [.51, 0, 0], [-.49, 0, 0]])
        data = np.ones((1, 1, 1), bool), np.eye(4)
        self.assertEqual(g.evaluate(item, z, data).tolist(), [True, False, True])
        sphere = g.recipe(self.a, self.b, self.pivot, "sphere", "0")
        self.assertEqual(g.evaluate(sphere, self.pivot+[[0, 0, 0], [1.01, 0, 0]], None).tolist(),
                         [True, False])

    def test_raw(self):
        a = dict(self.a, origin=[3, 5, 6], voxels=8, affine=np.eye(4), H_ml=.008)
        b = dict(self.b, origin=[2, 5, 6], voxels=8, affine=np.eye(4), H_ml=.008)
        x = np.ones((2, 2, 2), bool)
        close(r.raw_change(a, b, x, x)["mask_change_ml"], .008)
        close(r.raw_change(a, dict(b, origin=[0, 0, 0]), x, x)["mask_change_ml"], .016)

    def test_transfer(self):
        anchor = fake(10, (4., 5., 6.), 2., 10., subject="U2")
        forecast = g.predict([self.a, self.b], anchor, 15)
        close(forecast["H_ml"]/anchor["H_ml"], (1 + 1.1**3)/2)
        close(forecast["center"], [5., 7., 9.])
        close(angle(g.rot(anchor, forecast)), 12.5)
        close(np.prod(g.ratios(forecast)), 1)
        self.assertIsNone(g.predict([self.a, self.b], anchor, 21))
        with self.assertRaises(ValueError):
            g.predict([self.a, fake(20, rr=2)], anchor, 15)
        with self.assertRaises(ValueError):
            g.predict([self.a, self.b], self.a, 15)


class Screening(unittest.TestCase):
    def test_sat(self):
        d = np.array([[1.1, 0, 0], [1., 0, 0], [.7, 0., 0.]])
        close(s.sat_gap(d, np.eye(3)), [.1, 0., -.3])
        turn = Rotation.from_euler("z", 45, degrees=True).as_matrix()
        self.assertLess(s.sat_gap(d[:1], turn)[0], 0)
        self.assertGreater(s.sat_gap(np.array([[.9, .9, 0]]), turn)[0], 0)

    def test_static_cells(self):
        labels = np.zeros((15, 15, 15), np.uint8)
        labels[7, 7, 7] = 1
        table = s.integral(labels)
        mask = np.zeros((5, 4, 3), bool)
        mask[4, 3, 2] = True
        levels = s.pyramid(mask)
        T = np.eye(4)
        for shift, expected in ((1.01, "clear"), (1., "touch"), (.98, "bone")):
            T[:3, 3] = [3.+shift, 4., 5.]
            self.assertEqual(s.native(labels, table, levels, T), expected)
        T[:3, 3] = [-5., 1., 2.]
        self.assertEqual(s.native(labels, table, levels, T), "field_limit")

    def test_quadratic(self):
        labels = np.zeros((9, 9, 9), np.uint8)
        labels[4, 4, 4] = 2
        close(s.minimum_on_cells(np.array([[.1, .2, .4], [1., 2., 3.]]), np.eye(3)), [0, 8.75])
        for shift, tag in ((1.501, "clear"), (1.5, "touch"), (1.499, "outside")):
            self.assertEqual(s.continuous(labels, np.array([4.+shift, 4., 4.]), np.eye(3)), tag)
        # Для повёрнутого эллипсоида минимум на грани не совпадает с ближайшей точкой.
        Q = np.array([[1., .4, 0.], [.4, 1., 0.], [0., 0., 2.]])
        close(s.minimum_on_cells(np.array([[1., 0., 0.]]), Q), [.21])

    def test_pruning_vs_direct(self):
        rng = np.random.default_rng(20261217)
        for i in range(24):
            labels = np.zeros((36, 36, 36), np.uint8)
            labels[9:26, 9:26, 9:26] = rng.random((17,)*3) < .008
            mask = rng.random((13, 9, 8)) < .04
            T = np.eye(4)
            T[:3, :3] = Rotation.random(random_state=rng).as_matrix() @ np.diag([.8, .9, .55])
            T[:3, 3] = 17-T[:3, :3] @ [6., 4., 3.]
            xyz = np.argwhere(mask) @ T[:3, :3].T + T[:3, 3]
            d = (xyz[:, None, :] - np.argwhere(labels)).reshape(-1, 3)
            expected = "bone" if np.any(s.sat_gap(d, T[:3, :3]) < 0) else "clear"
            self.assertEqual(s.native(labels, s.integral(labels), s.pyramid(mask), T), expected)


class Tables(unittest.TestCase):
    def test_integrity(self):
        info = read(HERE / "checks.json")
        for file, pin in info["tables"].items():
            self.assertEqual(sha(HERE / file), pin)
        for module, name in [(src, "reader"), (g, "geometry"), (r, "runner"), (s, "screen")]:
            self.assertEqual(sha(module.__file__), info[name+"_sha"])
        self.assertEqual(info["input_digest"], r.INPUT)
        self.assertEqual(len(info["packets"]), 88)

    def test_scope_and_balance(self):
        rows = ph.read(HERE / "transitions.csv")
        keys = set()
        for subject, intervals in src.audit.PCT.items():
            for rr, points in enumerate(intervals, 1):
                keys.update(g.token(subject, rr, a, b) for a, b in combinations(points, 2))
        for name in ("transitions", "chambers", "screen"):
            data = ph.read(HERE / (name+".csv"))
            self.assertEqual({x["pair"] for x in data}, keys)
            self.assertEqual(len(data), len(keys))
        self.assertEqual(sum(r["steps"] == "1" for r in rows), 23)
        self.assertEqual(sum(r["short_140"] == "1" for r in rows), 29)
        for row in rows:
            close(float(row["occupied_ml"])-float(row["released_ml"]), float(row["dH_ml"]))
        for row in ph.read(HERE / "frames.csv"):
            for v in ("v1", "v2"):
                close(sum(float(row[v+"_"+k+"_ml"]) for k in ("B_in", "M_in", "residual")), float(row["H_ml"]))

    def test_refused_predictions(self):
        rows = ph.read(HERE / "transfer.csv")
        self.assertEqual(len(rows), 49)
        self.assertEqual(sum(row["decision"] == "test" for row in rows), 22)
        for row in rows:
            self.assertEqual(row["subject"], "U2")
            self.assertEqual(row["predicted_dH_ml"] == "", int(row["stop"]) > int(row["donor_max"]))
        self.assertEqual(sum(int(x["opposite"]) for x in rows if x["decision"] == "test"), 16)

    def test_comparison_and_conflicts(self):
        screen = ph.read(HERE / "screen.csv")
        flags = [x for row in screen for k, x in row.items() if k not in ("pair", "status")]
        self.assertEqual((flags.count("bone"), flags.count("clear")), (128, 3216))
        self.assertEqual(sum(x["native_V"] == x["native_VTRP"] == "clear" for x in screen), 77)
        for row in screen:
            for name in ("native_0", "native_VTRD", "ellipsoid_0", "ellipsoid_VTRD"):
                self.assertEqual(row[name], "clear")
        for row in ph.read(HERE / "transitions.csv"):
            self.assertGreater(float(row["VTRP_diff_ml"])-.5*float(row["VTRP_diff_ml_spread"]),
                               float(row["V_diff_ml"])+.5*float(row["V_diff_ml_spread"]))
        for row in ph.read(HERE / "frames.csv"):
            self.assertGreater(float(row["ellipsoid_dice"]), float(row["sphere_dice"]))


@unittest.skipUnless((PRIVATE / "frames.json").is_file(), "Требуются локальные маски")
class Local(unittest.TestCase):
    def test_packet(self):
        for subject in ("U1", "U2"):
            for rr, points in enumerate(src.audit.PCT[subject], 1):
                p = g.packet(subject, rr, points[0], points[-1])
                self.assertFalse(p["electrical_release"])
                self.assertEqual(len(p["masks"]), 2)
                self.assertEqual(len(p["screen"]), 38)
                self.assertEqual(set(p["items"]), {k for k, v in p["screen"].items() if v == "clear"})
                for stage in ("native_0", "native_VTRD"):
                    item = p["items"][stage]
                    m, aff = p["masks"][item["source"]]
                    close(np.count_nonzero(m)*abs(np.linalg.det(aff[:3, :3]))/1000, item["volume_ml"])
        with self.assertRaises(ValueError):
            g.packet("U3", 1, 10, 20)
        with self.assertRaises(ValueError):
            g.packet("U1", 1, 14, 21)

    def test_anchor_zero(self):
        data = read(PRIVATE / "frames.json")
        for name, anchor in data["anchors"].items():
            first = next(f for f in data["frames"] if name == f"{f['subject']}_R{f['rr']}")
            close(first["H_ml"], anchor["zero_ml"])
            check(first["sha"] == anchor["phase"]["mask"], "VI")

    def test_spheres_by_cartesian_distance(self):
        # Независимое расстояние до прямоугольных вокселей кости в статической КТ.
        data = read(PRIVATE / "frames.json")
        cases = src.common.registry()
        for subject in ("U1", "U2"):
            root = src.common.ROOT / cases[subject][0]["FEM_preparation_directory"]
            bone = src.nib.load(root / "bone_within_domain.nii.gz")
            affine = src.LPS @ bone.affine
            width = src.nib.affines.voxel_sizes(affine)
            close(affine[:3, :3].T @ affine[:3, :3], np.diag(width**2))
            voxels = np.asarray(bone.dataobj)
            for rr in (1, 2):
                group = [a for a in data["frames"] if a["subject"] == subject and a["rr"] == rr]
                pivot = data["anchors"][f"{subject}_R{rr}"]["center"]
                for a in group:
                    c = src.nib.affines.apply_affine(np.linalg.inv(affine), pivot+g.diff(group[0], a))
                    extent = np.ceil(a["radius"]/width)+2
                    lo, hi = np.floor(c-extent).astype(int), np.ceil(c+extent).astype(int)
                    cells = np.argwhere(voxels[tuple(map(slice, lo, hi))])+lo
                    distance = np.maximum(0, np.abs(cells-c)-.5)*width
                    collision = np.any(np.linalg.norm(distance, axis=1) < a["radius"])
                    row, = [x for x in ph.read(HERE / "frames.csv")
                            if x["subject"] == subject and int(x["index"]) == a["index"]]
                    self.assertEqual(collision, row["sphere_screen"] == "bone")


if __name__ == "__main__":
    unittest.main()
