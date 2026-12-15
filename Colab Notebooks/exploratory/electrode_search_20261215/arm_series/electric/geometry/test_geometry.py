"""Small independent and negative cases. No field solution or outside writes."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as Record
from unittest.mock import patch

from grid import (OUT, FIXED, LEVELS, np, parent_coordinates, check_sums, check_lineage,
                  subset_positions, verify_soft, unique, room, loadmat, sha)
from arm_data import cdf, check_masks, queue, volume, read
import transfer_arms as transfer
from verify_shapes import check_inheritance, check_p1, hull_fraction, check_package


def bisect():
    p = np.vstack([np.zeros((1, 3)), np.eye(3)])
    f = np.array([[0, 1, 2, 3]])
    y = np.vstack([p, (p[0] + p[1]) / 2])
    e = np.array([[0, 4, 2, 3], [4, 1, 2, 3]])
    parent = Record(x=p, e=f)
    child = Record(x=y, e=e, volume=volume(y, e), local=e, ids=np.arange(2),
                   parent=np.array([0, 0]), support=np.array([0, 2, 3]),
                   zones=np.array([1, 1], dtype=np.uint8), dst=np.array([True, True]),
                   boundary=np.empty((0, 3), dtype=int))
    return parent, child


def fixture(grid):
    return dict(x=grid.x.copy(), ids=grid.ids.copy(), zones=grid.zones.copy(),
                bone=np.zeros(2), fat=np.array([.2, 0.]),
                bone_inherit=np.zeros(2), fat_inherit=np.full(2, .1))


class TransferTests(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(len(LEVELS) * len(FIXED), 24)
        self.assertNotIn("shift", FIXED)
        self.assertEqual(set(FIXED), {"reference", "oval", "radius", "taper", "longer", "junction"})

    def test_reserve(self):
        with patch("grid.psutil.virtual_memory", return_value=Record(available=30 * 2**30)):
            with self.assertRaises(ValueError):
                room()

    def test_union(self):
        for ix in ([2, 1], [1, 1], [-1, 2], [1, 4]):
            with self.assertRaises(ValueError):
                unique(np.array(ix), 4)
        np.testing.assert_array_equal(subset_positions(np.array([2, 8, 9]), np.array([8, 8, 9])),
                                      [1, 1, 2])
        with self.assertRaises(ValueError):
            subset_positions(np.array([1, 4, 6]), np.array([3]))

    def test_parent(self):
        a, b = bisect()
        self.assertEqual(check_lineage(a, b, b.parent), (0., 0., 2))
        w, _ = parent_coordinates(a.x, a.e[b.parent], b.x, b.e)
        np.testing.assert_array_equal(w[:, :, :2].sum(2), [[1., 1., 0., 0.]] * 2)
        b.x[4] = [-.1, 0., 0.]
        with self.assertRaises(ValueError):
            parent_coordinates(a.x, a.e[b.parent], b.x, b.e)

    def test_orientation(self):
        a, b = bisect()
        with self.assertRaises(ValueError):
            volume(b.x, b.e[:, [0, 2, 1, 3]])
        with self.assertRaises(ValueError):
            volume(a.x, [[0, 1, 2, 2]])
        with self.assertRaises(ValueError):
            check_sums(np.array([1.]), np.array([.5, .4]), np.array([0, 0]))
        with self.assertRaises(ValueError):
            check_sums(np.array([1., 1.]), np.array([1.]), np.array([0]))

    def test_motion(self):
        a, b = bisect()
        a.disks = []
        w, _ = parent_coordinates(a.x, a.e[b.parent], b.x, b.e)
        x0 = a.x.copy()
        x0[1] = [1.5, .1, .2]
        x, error, _ = transfer.deform(a, b, x0, np.arange(2), w)
        np.testing.assert_allclose(x[4], [.75, .05, .1])
        self.assertLess(error, 1e-14)
        check_p1(a.x[a.e[b.parent]], b.x[b.e], x0[a.e[b.parent]], x[b.e])
        x[4, 0] += .01
        with self.assertRaises(ValueError):
            check_p1(a.x[a.e[b.parent]], b.x[b.e], x0[a.e[b.parent]], x[b.e])
        b.support = np.array([4])
        with self.assertRaises(ValueError):
            transfer.deform(a, b, x0, np.arange(2), w)

    def test_clip(self):
        rng = np.random.default_rng(20261215)
        fields = np.vstack([rng.random((100, 4)), [0., 0., 1., 1.], [1., 0., 0., 0.]])
        exact = np.array([hull_fraction(v, .5) for v in fields])
        np.testing.assert_allclose(cdf(np.sort(fields, axis=1), .5), exact, atol=1e-13, rtol=0)

    def test_reclip_and_inherit_are_different(self):
        a, b = bisect()
        w, _ = parent_coordinates(a.x, a.e[b.parent], b.x, b.e)
        field = np.array([0., 1., 0., 0.])
        split = 1 - cdf(np.sort(w @ field, axis=1), .5)
        np.testing.assert_allclose(split, [0., .25])
        self.assertAlmostEqual(float(b.volume @ split), float(volume(a.x, a.e)[0] * .125))
        prev = dict(fat=split, bone=np.zeros(2))
        ix = np.array([0, 0, 1, 1])
        data = dict(fat_inherit=split[ix], bone_inherit=np.zeros(4))
        check_inheritance(data, prev, ix)
        data["fat_inherit"][:] = .125
        with self.assertRaises(ValueError):
            check_inheritance(data, prev, ix)

    def test_soft_join(self):
        a = Record(f=np.array([[1., 0., 0., 0., 0.], [.7, 0., .3, 0., 0.]]))
        prev = Record(ids=np.array([0]), soft=np.array([1.]))
        p = np.array([0, 0, 1])
        ix = np.array([0, 1])
        sample = np.array([1, 2])
        good = a.f.copy()
        verify_soft(a, prev, ix, p, p, sample, good)
        bad = good.copy()
        bad[0] = bad[1]
        with self.assertRaises(ValueError):
            verify_soft(a, prev, ix, p, p, sample, bad)
        prev.soft[0] = .999
        with self.assertRaises(ValueError):
            verify_soft(a, prev, ix, p, p, sample, good)

    def test_mask_rejections(self):
        z = np.zeros(2)
        check_masks(z, np.array([.1, .1]), np.ones(2))
        for bone, fat in ((z, [.1, 0.]), ([.2, 0.], [.1, .1]), (z, [np.nan, 0.]),
                          (z, [-.1, .3]), ([1.2, 0.], [0., .2])):
            with self.assertRaises(ValueError):
                check_masks(np.array(bone), np.array(fat), np.ones(2))

    def test_shapes_and_flags(self):
        _, grid = bisect()
        check_package(fixture(grid), grid)
        for key in ("zones", "x", "ids", "fat"):
            data = fixture(grid)
            data[key][0] = 4
            with self.assertRaises(ValueError):
                check_package(data, grid)
        grid.dst[0] = False
        with self.assertRaises(ValueError):
            check_package(fixture(grid), grid)

    def test_mat_header(self):
        _, grid = bisect()
        raw = transfer.mat_bytes(grid.x)
        self.assertEqual(raw, transfer.mat_bytes(grid.x.copy()))
        self.assertTrue(raw[:116].startswith(b"MATLAB 5.0 MAT-file"))
        np.testing.assert_array_equal(loadmat(io.BytesIO(raw))["nodes_mm"], grid.x)

    def test_publish_and_tamper(self):
        OUT.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT) as folder, redirect_stdout(io.StringIO()):
            target = Path(folder)
            _, grid = bisect()
            grid.subject, grid.level, grid.key = "U1", 1, "U1_L1"
            grid.mesh_sha = "1" * 64
            grid.dest = target / grid.key
            data = fixture(grid)
            with patch.object(transfer, "OUT", target):
                marker = transfer.publish(grid, "reference", data, {})
                self.assertEqual(marker, transfer.publish(grid, "reference", data, {}))
                np.testing.assert_array_equal(transfer.previous(grid, "reference")["x"], grid.x)
                self.assertEqual(marker["nodes_sha"], sha(grid.dest / "reference.mat"))
                for filename in ("reference.npz", "reference.mat"):
                    p = grid.dest / filename
                    original = p.read_bytes()
                    p.write_bytes(original[:10])
                    with self.assertRaises(ValueError):
                        transfer.previous(grid, "reference")
                    p.write_bytes(original)
                p = grid.dest / "reference.json"
                p.write_bytes(queue.encode(dict(read(p), subject="U2")))
                with self.assertRaises(ValueError):
                    transfer.previous(grid, "reference")


if __name__ == "__main__":
    unittest.main(verbosity=2)
