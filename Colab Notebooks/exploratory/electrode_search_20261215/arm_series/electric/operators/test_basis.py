"""Analytic P1 and queue tests. No solver entry points."""
import tempfile
import unittest
from unittest.mock import patch
import basis as b
from basis import np
import l0


class Basic(unittest.TestCase):
    def setUp(self):
        b.OUT.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=b.OUT)
        self.addCleanup(self.temp.cleanup)
        self.root = b.Path(self.temp.name)
        self.xyz = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], float)
        self.e = np.arange(4).reshape(1,4)
        self.grad = np.vstack((-np.ones(3), np.eye(3)))
        self.unit = b.csc_matrix(self.grad @ self.grad.T / 6000.)
        self.parts = [self.unit]*9 + [b.zero(4)]*2
        self.ml = np.r_[np.ones(9)/6000, 0., 0.]

    def test_exact_unit(self):
        k = b.stiffness(self.xyz, self.e, np.ones(1))
        np.testing.assert_allclose(k.toarray(), self.unit.toarray(), rtol=1e-14)
        np.testing.assert_allclose(b.volumes(self.xyz, self.e), [1/6000.], rtol=1e-14)

    def test_reversed(self):
        with self.assertRaises(ValueError):
            b.volumes(self.xyz, self.e[:, [0,1,3,2]])

    def test_soft_control(self):
        d = l0.corrections(self.parts[:3], "soft")
        self.assertEqual(len(d), 11)
        self.assertTrue(all(k.nnz == 0 and k.shape == (4,4) for k in d))
        b.validate(self.parts, d, self.xyz, self.ml)

    def test_mixed_control(self):
        d = l0.corrections(self.parts[:3], "mixed10")
        for i,k in enumerate(d):
            scale = -.1 if i < 3 else .3 if i == 10 else 0
            np.testing.assert_allclose(k.toarray(), self.unit.toarray() * scale, rtol=1e-14)
        self.ml[:3] *= .9
        self.ml[10] = .3/6000.
        b.validate(self.parts, d, self.xyz, self.ml)
        self.ml[10] *= 2
        with self.assertRaises(ValueError):
            b.validate(self.parts, d, self.xyz, self.ml)

    def test_corruption(self):
        for i,j in [(0, 0), (0, 1)]:
            k = self.unit.copy()
            k[i,j] += .01
            with self.assertRaises(ValueError):
                b.check_operator(k, 4)
        with self.assertRaises(ValueError):
            b.check_operator(self.unit, 5)

    def test_stable_header(self):
        d = l0.corrections(self.parts[:3], "mixed10")
        p, q = (self.root / name for name in ("one.mat", "two.mat"))
        b.save_delta(p, d)
        b.save_delta(q, d)
        self.assertEqual(b.sha(p), b.sha(q))
        back = b.load_delta(q)
        self.assertTrue(all((u-v).nnz == 0 for u,v in zip(back, d, strict=True)))
        self.assertEqual(q.read_bytes()[:6], b"MATLAB")

    def test_resources(self):
        with patch.object(b.psutil, "virtual_memory") as vm:
            vm.return_value.available = 30*b.GIB
            self.assertEqual(b.room(self.root), "memory")
            vm.return_value.available += 1
            self.assertEqual(b.room(self.root), "")

    def test_resume(self):
        calls = []
        def task(q, work, tick):
            calls.append(q["id"])
            return dict(ok=True)
        def accept(q, result):
            b.require(result["ok"], "acceptance")
        plan = dict(tasks=[dict(id="control")])
        p, state = b.queue.execute(self.root, plan, task, accept)
        self.assertEqual(state["control"], "ok")
        marker = p / "control/accepted.json"
        marker.rename(marker.with_suffix(".old"))
        _, state = b.queue.execute(self.root, plan, task, accept)
        self.assertEqual(state["control"], "ok")
        self.assertEqual(len(calls), 1)
        marker.write_bytes(b"{}")
        _, state = b.queue.execute(self.root, plan, task, accept)
        self.assertEqual(state["control"], "invalid")


if __name__ == "__main__":
    unittest.main()
