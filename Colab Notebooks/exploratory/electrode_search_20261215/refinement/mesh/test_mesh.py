"""Offline checks with analytic tetrahedra, no measured signals or field solutions."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import grids as g
import parts
from grids import np, require
from scipy.io import savemat
from scipy.sparse import csc_matrix


class TestGeometry(unittest.TestCase):
    def setUp(self):
        g.OUT.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=g.OUT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.x = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], float)
        self.e = np.array([[0,1,2,3]], np.int32)
        self.face = np.array([[0,2,1], [0,1,3], [0,3,2], [1,2,3]], np.int32)

    def test_signed_volumes(self):
        self.assertEqual(g.check_volumes(self.x, self.e, np.array([1/12, 1/12]), np.zeros(2,int)),0)
        with self.assertRaises(ValueError):
            g.check_volumes(self.x, self.e, np.array([-1/6, 2/6]), np.zeros(2,int))
        with self.assertRaises(AssertionError):
            g.check_volumes(self.x, self.e, np.array([1/12]), np.zeros(1,int))

    def test_surface(self):
        g.boundary_identity(self.x, self.face, self.x, self.face, np.arange(4))
        with self.assertRaises(ValueError):
            g.boundary_identity(self.x, self.face, self.x, self.face[:,::-1], np.arange(4))
        with self.assertRaises(ValueError):
            g.boundary_identity(self.x, self.face, self.x + .01, self.face, np.arange(4))

    def test_parent_map_uses_only_new_L1(self):
        d = self.root / "U1_L1"
        d.mkdir()
        common = dict(nodes_mm=self.x, elems=self.e+1, parent=np.array([1]), face_id=np.arange(4)+1)
        g.matfile(d / "mesh.mat", common)
        version = g.sha(d / "mesh.mat")
        g.write(d / "ready.json", g.encode(dict(sha=version)))
        case = dict(subject="U1", previous_sha=version)
        fine = dict(common, immediate_parent=np.array([1]), immediate_face=np.arange(4)+1)
        with patch.object(parts, "OUT", self.root), patch.object(g, "OUT", self.root):
            op = parts.assembly()
            self.assertEqual(op.WORK, self.root)
            with patch.object(op, "loadmat", wraps=g.loadmat) as reader:
                _, ids = op.parent_map(case, fine)
                reader.assert_called_once_with(d / "mesh.mat")
                np.testing.assert_array_equal(ids, [0])
            with self.assertRaises(ValueError):
                op.parent_map(dict(case, previous_sha="0"*64), fine)
            with self.assertRaises(AssertionError):
                op.parent_map(case, dict(fine, immediate_parent=np.array([2])))
            with self.assertRaises(AssertionError):
                op.parent_map(case, dict(fine, immediate_face=np.array([2,1,3,4])))

    def test_inventory(self):
        zone = np.array([1,2,3,4,0,0,0,0,0])
        f = np.eye(5)[[0,0,0,0,0,1,2,3,4]]
        np.testing.assert_array_equal(parts.inventory(np.full(9,1000.), f, zone), np.ones(9))
        f[0,0] = .5
        with self.assertRaises(ValueError):
            parts.inventory(np.ones(9), f, zone)
        f[0,1] = .5
        with self.assertRaises(ValueError):
            parts.inventory(np.ones(9), f, zone)

    def test_linear_coordinate_identity(self):
        # Exact reference integral of grad(N_i).grad(N_j) over a 1 mm tetrahedron.
        grad = np.vstack((-np.ones(3), np.eye(3)))
        a = csc_matrix(grad @ grad.T * .001/6)
        path = self.root / "p1.mat"
        savemat(path, {f"k{k}": a for k in range(1,10)})
        qc = parts.audit(path, self.x, [1/6000]*9)
        self.assertLess(qc["moment_error_ml"], 1e-14)
        with self.assertRaises(ValueError):
            parts.audit(path, self.x, [2/6000]*9)

    def test_real_kernel_on_synthetic_regions(self):
        x = np.concatenate([self.x + [3*i, 0, 0] for i in range(9)])
        e = np.arange(36).reshape(9,4)
        grid = dict(nodes_mm=x, elems=e+1, parent=np.arange(1,10), changed=np.array([9]),
                    frac=np.array([[.25,0.,0.,0.,.75]]))
        job = {}
        for key, data in [("mesh", grid), ("zones", dict(zone=np.array([1,2,3,4,0,0,0,0,0]))),
                          ("frac", dict(fractions=np.eye(5)[[0,0,0,0,0,1,2,3,4]]))]:
            file = self.root / (key + ".mat")
            g.matfile(file, data)
            job[key] = str(file)
            job[key + "_sha"] = g.sha(file)
        case = dict(job=job, level=1, path=job["mesh"], mesh_sha=job["mesh_sha"])
        op = parts.assembly()
        for variant in parts.VARIANTS:
            path = op.build(self.root, case, variant)
            expected = np.ones(9)/6000
            if variant == "fresh":
                expected[[4,8]] = [1.25/6000, .75/6000]
            self.assertEqual(g.sha(path), g.read(path.with_suffix(".json"))["sha"])
            self.assertLess(parts.audit(path, x, expected)["moment_error_ml"], 1e-14)

    def test_resources(self):
        with patch.object(g.psutil, "virtual_memory") as vm:
            vm.return_value.available = 25 * 2**30
            self.assertEqual(g.room(self.root), "memory")
            vm.return_value.available += 1
            self.assertEqual(g.room(self.root), "")

    def test_checkpoint_recovery(self):
        plan = dict(tasks=[dict(id="grid")])
        calls = []
        def produce(task, folder, tick):
            calls.append(task["id"])
            return dict(ok=True)
        def accept(task, value):
            require(value["ok"], "invalid")
        root, status = g.queue.execute(self.root, plan, produce, accept)
        self.assertEqual(status["grid"], "ok")
        # Simulate interruption just before the queue commits a verified result.
        accepted = root / "grid/accepted.json"
        accepted.rename(root / "grid/old.json")
        _, status = g.queue.execute(self.root, plan, produce, accept)
        self.assertEqual(status["grid"], "ok")
        self.assertEqual(calls, ["grid"])
        accepted.write_bytes(b"{}")
        _, status = g.queue.execute(self.root, plan, produce, accept)
        self.assertEqual(status["grid"], "invalid")


if __name__ == "__main__":
    unittest.main()
