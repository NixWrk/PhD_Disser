"""Bounded linear inverse for any number of rows. No file or label inputs."""
from dataclasses import dataclass
import json
import sys

import numpy as np
from scipy.optimize import linprog


class NumericalError(RuntimeError):
    """No defensible conclusion about optimality or feasibility."""


def numbers(values):
    raw = np.asarray(values)
    if raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
        raise ValueError("finite real numbers required")
    return raw.astype(float)


@dataclass(frozen=True)
class Endpoint:
    value: float
    x: tuple[float, ...]
    active_box: tuple[str, ...]
    active_rows: tuple[int, ...]


@dataclass(frozen=True)
class Span:
    low: Endpoint
    high: Endpoint

    @property
    def width(self):
        return self.high.value - self.low.value

    @property
    def bounds(self):
        return [self.low.value, self.high.value]


def _minimum(cost, matrix, rhs, bounds):
    result = linprog(cost, A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs",
                     options={"primal_feasibility_tolerance": 1e-10,
                              "dual_feasibility_tolerance": 1e-10})
    if result.status == 2:
        return None
    if not result.success or not np.isfinite(result.x).all():
        raise NumericalError(result.message)
    if (np.any(result.x < bounds[:, 0] - 1e-10) or
            np.any(result.x > bounds[:, 1] + 1e-10) or
            np.any(matrix @ result.x > rhs + 1e-9)):
        raise NumericalError("invalid primal solution")
    # A nonpositive multiplier gives a rigorous lower bound in exact arithmetic
    # after minimising the Lagrangian over the finite parameter box.
    lam = np.minimum(result.ineqlin.marginals, 0.)
    slope = cost - matrix.T @ lam
    lower = lam @ rhs + np.minimum(slope * bounds[:, 0], slope * bounds[:, 1]).sum()
    gap = cost @ result.x - lower
    if not np.isfinite(gap) or abs(gap) > 1e-8:
        raise NumericalError("primal-dual gap")
    return result.x


class Polytope:
    """Box intersected with |A x - y| <= tau. Zero rows of data are a prior."""

    def __init__(self, A, box, y, tau):
        self.box, A, y, tau = map(numbers, (box, A, y, tau))
        if self.box.ndim != 2 or self.box.shape[1] != 2 or not len(self.box):
            raise ValueError("expected one pair of bounds per unknown")
        if np.any(self.box[:, 0] > self.box[:, 1]):
            raise ValueError("reversed bounds")
        if A.shape == (0,):
            A = A.reshape(0, len(self.box))
        if A.ndim != 2 or A.shape[1] != len(self.box) or y.shape != (len(A),):
            raise ValueError("row or column mismatch")
        if tau.ndim == 0:
            if tau < 0:
                raise ValueError("negative tolerance")
            tau = np.full(y.shape, tau.item())
        if tau.shape != y.shape or np.any(tau < 0):
            raise ValueError("expected scalar or one nonnegative tolerance per row")

        self.A, self.y, self.tau = A, y, tau
        self.mid = self.box.mean(axis=1)
        self.rad = self.box[:, 1] - self.mid
        # The free coordinates have bounds [-1,1], irrespective of physical units.
        self.free = self.box[:, 1] != self.box[:, 0]
        if np.any(self.rad[self.free] <= 0):
            raise NumericalError("unrepresentable box width")
        M = A[:, self.free] * self.rad[self.free]
        b = y - A @ self.mid
        self.scale = np.maximum.reduce((np.abs(M).sum(axis=1), np.abs(b), tau))
        if not np.isfinite(self.scale).all() or not np.isfinite(self.rad).all():
            raise NumericalError("overflow during scaling")
        self.scale[self.scale == 0] = 1.
        self.mat = np.vstack((M, -M)) / np.tile(self.scale, 2)[:, None]
        self.rhs = np.r_[b / self.scale, -b / self.scale] + np.tile(tau / self.scale, 2)
        self.bounds = np.tile([-1., 1.], (self.free.sum(), 1))
        self.rank = int(np.linalg.matrix_rank(M)) if M.size else 0

    def _point(self, cost):
        direction = cost[self.free] * self.rad[self.free]
        norm = np.abs(direction).max(initial=0.)
        if not np.isfinite(norm):
            raise NumericalError("nonfinite objective")
        if not self.free.any():
            return self.mid if np.all(self.rhs >= 0) else None
        if not len(self.y):
            z = -np.sign(direction)
        else:
            z = _minimum(direction / (norm or 1.), self.mat, self.rhs, self.bounds)
            if z is None:
                # A separate bounded slack LP must confirm a positive minimum
                # violation. Its feasible point z=0, slack=1 is known.
                slack = _minimum(np.r_[np.zeros(len(direction)), 1.],
                                 np.column_stack((self.mat, -np.ones(len(self.rhs)))),
                                 self.rhs, np.vstack((self.bounds, [0., 1.])))
                if slack is None or slack[-1] <= 2e-8:
                    raise NumericalError("unconfirmed infeasibility")
                return None
        x = self.mid.copy()
        x[self.free] += self.rad[self.free] * z
        return np.clip(x, *self.box.T)

    def project(self, cost, offset=0.):
        """Project an affine function, retaining both complete feasible vectors."""
        cost = numbers(cost)
        if cost.shape != self.mid.shape or numbers(offset).ndim != 0:
            raise ValueError("invalid affine objective")
        ends = []
        for sign in (1, -1):
            x = self._point(sign * cost)
            if x is None:
                if ends:
                    raise NumericalError("inconsistent feasibility")
                return None
            err = (np.abs(self.A @ x - self.y) - self.tau) / self.scale
            val = float(cost @ x + offset)
            # A near-dependent exact row can be lost at the solver's default
            # feasibility tolerance. Recheck in original units to roundoff.
            rounding = 64 * np.finfo(float).eps * len(x)
            if not np.isfinite(val) or not np.all(err <= rounding):
                raise NumericalError("endpoint residual")
            active = tuple(f"{i}{side}" for i in np.flatnonzero(self.free)
                           for side, bound in zip(("-", "+"), self.box[i])
                           if abs(x[i] - bound) <= 1e-9 * self.rad[i])
            ends.append(Endpoint(val, tuple(map(float, x)), active,
                                 tuple(map(int, np.flatnonzero(err >= -1e-9)))))
        if ends[0].value > ends[1].value:
            if ends[0].value - ends[1].value > 1e-10:
                raise NumericalError("inverted extrema")
            ends.reverse()
        return Span(*ends)

    def first(self):
        return self.project(np.eye(1, len(self.box))[0])


def interval(A, box, y, tau):
    """Compatible result format with the frozen one/two-channel implementation."""
    span = Polytope(A, box, y, tau).first()
    return None if span is None else span.bounds


def solve(records):
    out = []
    for row in records:
        if set(row) != {"A", "box", "y", "tau"}:
            raise ValueError("unexpected inputs")
        out.append(interval(**row))
    return out


if __name__ == "__main__":
    def block(event, args):
        if event == "open":
            raise PermissionError("no file access during prediction")

    sys.addaudithook(block)
    try:
        open("answers.npy", "rb")
    except PermissionError:
        pass
    else:
        raise RuntimeError("guard")
    print(json.dumps(solve(json.load(sys.stdin)), allow_nan=False))
