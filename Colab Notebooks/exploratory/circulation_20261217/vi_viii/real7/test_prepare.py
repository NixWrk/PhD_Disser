"""СКТ3.5. Искусственные тетраэдры, границы вокселей и проверка описи."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import prepare as p
else:
    from real7 import prepare as p

np = p.np


class Masks(unittest.TestCase):
    def test_native_boundaries(self):
        image = np.zeros((3, 3, 3), bool)
        image[1, 1, 1] = True
        x = np.repeat(np.array([[1., 1., 1.], [0., 0., 0.], [.5, 1., 1.],
                                [1.5, 1., 1.], [-1., 0., 0.]])[:, None], 4, axis=1)
        full, cut = p.classify(x, p.integral(image))
        np.testing.assert_array_equal(full, [True, False, False, False, False])
        np.testing.assert_array_equal(cut, [False, False, True, True, False])

    def test_shortcut_vs_points(self):
        rng = np.random.default_rng(726)
        mask = rng.integers(0, 2, size=(9, 8, 7), dtype=np.uint8).astype(bool)
        mask[2:5, 2:5, 2:5] = True
        for form in ("native", "ellipsoid", "sphere"):
            item = dict(form=form, source_lps_to_static_lps=np.eye(4))
            xyz = rng.normal(size=(500, 4, 3))*.22 + rng.normal(size=(500, 1, 3))
            xyz[0] = np.vstack((np.zeros((1, 3)), np.eye(3)*.1))
            xyz[1] = xyz[0]+4
            if form == "native":
                xyz = xyz*3+3
                coords, table = xyz, p.integral(mask)
            else:
                q = np.eye(3) if form == "sphere" else np.array([[2, .5, 0], [.5, 1, .2], [0, .2, 1]])
                item.update(center_mm=np.ones(3)*.1, Q_mm_inv2=q)
                coords, table = (xyz-item["center_mm"]) @ np.linalg.cholesky(q), None
            full, part = p.classify(coords, table)
            pts = p.d.sobol()[:64] @ xyz
            truth = p.geo.evaluate(item, pts.reshape(-1, 3), (mask, np.eye(4))).reshape(len(xyz), -1)
            self.assertTrue(full.any() and part.any() and (~(full | part)).any())
            self.assertTrue(truth[full].all())
            self.assertFalse(truth[~(full | part)].any())

    def test_refuse_cross_cycle(self):
        with self.assertRaisesRegex(ValueError, "pair_scope"):
            p.geo.validate_pair(dict(subject="U1", rr=1), dict(subject="U1", rr=2))


class Support(unittest.TestCase):
    def test_prefix_is_exact(self):
        reg = dict(parent=np.array([1, 2]), elem=np.array([[1, 2, 3, 4], [2, 3, 4, 5]]),
                   volume=np.ones(2), original=np.array([[0, 0, 0, 1, 0], [1, 0, 0, 0, 0]]))
        base = {k: v[:1].copy() for k, v in reg.items()}
        p.original_prefix(reg, base, 1)
        reg["elem"][0, 1] = 4
        with self.assertRaisesRegex(ValueError, "prefix_elem"):
            p.original_prefix(reg, base, 1)
        reg["original"][1] = reg["original"][0]
        with self.assertRaisesRegex(ValueError, "prefix_length"):
            p.original_prefix(reg, base, 1)

    def test_no_silent_grid_change(self):
        xyz = np.vstack([np.zeros((1, 3)), np.eye(3), np.array([[1., 1., 1.]])])
        elem = np.array([[1, 2, 3, 4], [2, 3, 4, 5]])
        ext = dict(elem=elem, volume=np.array([1., 2.])/6000, parent=np.array([1, 2]),
                   original=np.array([[0., 0., 0., 1., 0.], [1., 0., 0., 0., 0.]]))
        mesh = dict(nodes_mm=xyz.copy(), parent=np.array([2, 1]), elems=elem[::-1].copy(),
                    changed=np.empty(0, int), frac=np.empty((0, 5)))
        region, points, mapping = p.actual_cells(mesh, ext, xyz, 1)
        np.testing.assert_array_equal(mapping["child"], [2, 1])
        np.testing.assert_array_equal(points, xyz[elem-1])
        np.testing.assert_array_equal(region["original"], ext["original"])
        mesh["nodes_mm"][4, 0] += 1.e-11
        with self.assertRaisesRegex(ValueError, "base_cells_changed"):
            p.actual_cells(mesh, ext, xyz, 1)
        mesh["parent"][0] = 3
        with self.assertRaisesRegex(ValueError, "parent coverage"):
            p.actual_cells(mesh, ext, xyz, 1)

    def test_one_hit_blocks_strict(self):
        ext = dict(parent=np.array([1, 2, 2, 3]), volume=np.ones(4),
                   original=np.repeat(np.eye(5)[[0]], 4, axis=0))
        v = {}
        with TemporaryDirectory(dir=p.OUT) as folder:
            root = Path(folder)
            for q in p.POINTS:
                counts = np.zeros((4, 2, 5), np.uint16)
                counts[:, :, 0] = q
                counts[:2, :, 0] -= 1
                counts[:2, :, 3] = 1
                f = root / f"x{q}.mat"
                v[str(q)] = dict(extra_hits=1, extra_cells=1, extra_ml=1/q, actual_ml=2/q,
                                 target_ml=2/q, drift_mm=0., reasons=[], file=f.name,
                                 sha=p.d.mat(f, counts=counts))
            rows = [dict(key="x", screen="clear", values=v, pair=None, variant="native",
                         pct=1, index=0)]
            keep = p.selected_cells(root, ext, rows, 1)
            np.testing.assert_array_equal(keep, [True, True, True, False])
            strict = p.collect(root, ext, rows, 1, np.arange(4) == 0, False)
            self.assertEqual(strict[4096]["real"]["rejected"][0]["reasons"], ["outside_VI_support"])
            self.assertFalse(strict[1024]["real"]["steps"])
            expanded = p.collect(root, ext, rows, 1, keep, True)
            self.assertEqual(len(expanded[4096]["real"]["steps"]), 1)
            with self.assertRaisesRegex(ValueError, "uncovered_heart"):
                p.collect(root, ext, rows, 1, np.arange(4) == 0, True)
            v["1024"]["sha"] = "0"*64
            with self.assertRaisesRegex(ValueError, "coverage_file"):
                p.selected_cells(root, ext, rows, 1)

    def setUp(self):
        p.OUT.mkdir(exist_ok=True, parents=True)


class Receipt(unittest.TestCase):
    def test_output_scope(self):
        self.assertEqual(p.destination(p.parent_path("parents"), True), p.OUT / "real")
        for key in ("preview", "final"):
            f = p.PARENTS.with_name(key+".json")
            self.assertEqual(p.parent_path(str(f)), f)
            self.assertEqual(p.destination(f, False), p.OUT / key)
            with self.assertRaisesRegex(ValueError, "both_groups_required"):
                p.destination(f, True)
        with self.assertRaisesRegex(ValueError, "unknown_parents"):
            p.parent_path("misc/final.json")

    def test_bone_and_policies(self):
        counts = np.zeros((1, 2, 5), np.uint16)
        counts[0, :, 0] = 4096
        reg = dict(volume=np.ones(1), original=np.eye(5)[[0]])
        counts[0, 1, :] = [4095, 0, 0, 1, 0]
        with self.assertRaisesRegex(ValueError, "policy_heart"):
            p.validate_counts(counts, reg, 4096)
        counts[0, :, :] = [4095, 0, 1, 0, 0]
        with self.assertRaisesRegex(ValueError, "bone_VI"):
            p.validate_counts(counts, reg, 4096)


if __name__ == "__main__":
    unittest.main()
