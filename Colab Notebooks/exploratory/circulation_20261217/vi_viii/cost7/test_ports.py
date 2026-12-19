"""Проверка формулы прямым решением и примеры отказа на малых матрицах."""
import unittest
import numpy as np


def data(seed, nrhs, scale):
    rng = np.random.default_rng(seed)
    n, m = 39, 11
    a = rng.normal(size=(n, n))
    h = np.eye(n) + a.T @ a / n
    rhs = rng.normal(size=(n, nrhs))
    rhs[-m:] = 0.
    c = rng.normal(size=(m, m))
    d = scale * (c + c.T) / np.linalg.norm(c + c.T, 2)
    op = h.copy()
    op[-m:, -m:] += d
    return h, d, rhs, op


def local(h, d, rhs, perturb=0., stale=False):
    m = d.shape[0]
    l = np.linalg.cholesky(h)
    r = l[-m:, -m:].copy()
    if stale:
        r[0, 0] *= 1.05
    q = np.linalg.solve(l, rhs)
    u0 = np.linalg.solve(l.T, q)
    r0 = h @ u0 - rhs
    b0 = u0[-m:]
    a = np.eye(m) + np.linalg.solve(r, np.linalg.solve(r, d.T).T)
    y = np.linalg.solve(a, -np.linalg.solve(r, d @ b0))
    y[0, 0] += perturb
    b = b0 + np.linalg.solve(r.T, y)
    t = rhs.T @ u0 + q[-m:].T @ y
    r0[-m:] += r @ y + d @ b
    du = np.zeros_like(rhs)
    du[-m:] = y
    full = u0 + np.linalg.solve(l.T, du)
    return t, r0, full


class TestPorts(unittest.TestCase):
    def test_exact(self):
        for seed in range(10):
            for nrhs in (2, 6):
                for scale in (0., .1, .95, -.95):
                    h, d, rhs, op = data(seed, nrhs, scale)
                    t, res, u = local(h, d, rhs)
                    truth = np.linalg.solve(op, rhs)
                    self.assertLess(np.max(np.abs(t - rhs.T @ truth)), 1.e-11)
                    self.assertLess(np.max(np.abs(res - (op @ u - rhs))), 1.e-11)

    def test_wrong_iterate(self):
        h, d, rhs, op = data(0, 6, .5)
        _, res, u = local(h, d, rhs, perturb=1.e-3)
        self.assertGreater(np.linalg.norm(res) / np.linalg.norm(rhs), 1.e-7)
        self.assertLess(np.max(np.abs(res - (op @ u - rhs))), 1.e-11)

    def test_stale_factor(self):
        h, d, rhs, op = data(2, 2, .8)
        t, res, u = local(h, d, rhs, stale=True)
        self.assertLess(np.linalg.norm(res) / np.linalg.norm(rhs), 1.e-10)
        self.assertGreater(np.linalg.norm(op @ u - rhs) / np.linalg.norm(rhs), 1.e-7)
        self.assertGreater(np.max(np.abs(t - rhs.T @ np.linalg.solve(op, rhs))), 1.e-7)

    def test_outside_change(self):
        h, d, rhs, op = data(1, 2, .5)
        t, res, u = local(h, d, rhs)
        op[0, 0] += .15
        self.assertLess(np.linalg.norm(res) / np.linalg.norm(rhs), 1.e-10)
        self.assertGreater(np.linalg.norm(op @ u - rhs) / np.linalg.norm(rhs), 1.e-7)
        self.assertGreater(np.max(np.abs(t - rhs.T @ np.linalg.solve(op, rhs))), 1.e-7)


if __name__ == "__main__":
    unittest.main()
