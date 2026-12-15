"""Pure bounded inverse. Inputs are the static derivatives, bounds and a contrast.
No phase index, anatomy, CT time series or volume labels are needed.
"""

import json
import sys
import numpy as np
from scipy.optimize import linprog


def normals(A):
    if len(A) == 1:
        return np.ones((1, 1))
    # Edge normals of the image of a box, including error axes for L-infinity.
    assert len(A) == 2
    n = np.vstack([np.eye(2), np.column_stack([-A[1], A[0]])])
    size = np.abs(n).sum(1)
    return n[size > 0] / size[size > 0, None]


def distance(A, box, y):
    # Smallest common tolerance in observation units.
    n = normals(A)
    mid = box.mean(1)
    rad = np.diff(box, axis=1).ravel() / 2
    return max(0.0, float(np.max(np.abs(n @ (y - A @ mid)) - np.abs(n @ A) @ rad)))


def interval(A, box, y, tolerance):
    """Global projection of a linear box with one or two observations."""
    A, box, y, tolerance = map(np.asarray, (A, box, y, tolerance))
    assert A.shape == (len(y), len(box)) and box.shape[1] == 2 and np.all(box[:, 0] <= box[:, 1])
    assert np.all(tolerance >= 0) and all(np.isfinite(a).all() for a in (A, box, y, tolerance))
    mid = box[1:].mean(1)
    rad = np.diff(box[1:], axis=1).ravel() / 2
    v, J = A[:, 0], A[:, 1:]
    n = normals(J)
    rhs = n @ (y - J @ mid)
    lim = np.abs(n @ J) @ rad + np.abs(n) @ np.broadcast_to(tolerance, y.shape)
    low, high = box[0].copy()
    for alpha, beta, width in zip(n @ v, rhs, lim):
        if abs(alpha) < 1e-13:
            if abs(beta) > width + 1e-9:
                return None
            continue
        a, b = sorted(((beta - width) / alpha, (beta + width) / alpha))
        low = max(low, a)
        high = min(high, b)
    if low > high + 1e-8:
        return None
    if low > high:
        low = high = (low + high) / 2
    return [float(low), float(high)]


def witness(A, box, y, v):
    """Construct and independently check a feasible nuisance vector at exact y."""
    sol = linprog(
        np.zeros(len(box) - 1),
        A_eq=A[:, 1:],
        b_eq=y - A[:, 0] * v,
        bounds=box[1:],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9},
    )
    if not sol.success:
        raise ValueError(sol.message)
    x = np.r_[v, sol.x]
    assert np.max(np.abs(A @ x - y)) < 1e-7
    assert np.all(x >= box[:, 0] - 1e-8) and np.all(x <= box[:, 1] + 1e-8)
    return x


def solve(records):
    output = []
    for r in records:
        assert set(r) == {"A", "box", "y", "tau"}
        output.append(interval(r["A"], r["box"], r["y"], r["tau"]))
    return output


if __name__ == "__main__":

    def block(event, args):
        if event == "open":
            raise PermissionError("inverse cannot open files")

    sys.addaudithook(block)
    try:
        open("answers.npy", "rb")
    except PermissionError:
        pass
    else:
        raise RuntimeError("guard")
    print(json.dumps(solve(json.load(sys.stdin)), allow_nan=False))
