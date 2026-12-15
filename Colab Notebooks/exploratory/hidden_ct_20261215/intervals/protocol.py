"""One record and cycle per comparison. All dependencies refer to root inputs."""
from dataclasses import dataclass, replace

import numpy as np

from projection import NumericalError, Polytope, Span, numbers


# R = arms, G = chest, C = back. Empty tuple = same prior with no observations.
SETS = ((), ("R",), ("G",), ("C",), ("G", "C"), ("R", "G"), ("R", "C"), ("R", "G", "C"))


@dataclass(frozen=True)
class Scope:
    source: str
    session: str
    record: str
    cycle: str
    setup: str
    time: tuple[float, ...]

    def __post_init__(self):
        # No loader for human recordings or new electrical solutions in this stage.
        if self.source not in ("math", "KR1", "KR1_motion_control"):
            raise ValueError("unapproved source")
        if not all(isinstance(s, str) and s.strip()
                   for s in (self.session, self.record, self.cycle, self.setup)):
            raise ValueError("incomplete provenance")
        t = numbers(self.time)
        if t.ndim != 1 or len(t) < 2 or not (np.diff(t) > 0).all():
            raise ValueError("expected ordered samples of one beat")


@dataclass(frozen=True)
class Origins:
    channels: frozenset[str]  # includes ECG, timing, filtering, normalisation, QC
    fitted_records: frozenset[str]  # globally unique record keys
    other_ct_phases: bool

    def check(self, visible, scope, *, historical_motion=False):
        if not self.channels <= visible or self.other_ct_phases is not historical_motion:
            raise ValueError("withheld input")
        if scope.record in self.fitted_records:
            raise ValueError("calibration used target record")


@dataclass(frozen=True)
class Block:
    scope: Scope
    origins: Origins
    A: tuple
    y: tuple
    tau: tuple


@dataclass(frozen=True)
class Prior:
    scope: Scope
    origins: Origins
    box: tuple


def select(prior, channels, keep):
    """Emit only visible rows. Each retained channel supplies every transition."""
    visible = frozenset(keep)
    if len(visible) != len(keep) or not visible <= channels.keys():
        raise ValueError("missing or repeated channel")
    prior.origins.check(frozenset(), prior.scope)
    request = dict(A=[], y=[], tau=[], box=prior.box)
    n = len(prior.scope.time) - 1
    for name in keep:
        block = channels[name]
        if block.scope != prior.scope:
            raise ValueError("incompatible setup, record, session, cycle or times")
        block.origins.check(visible, prior.scope,
                            historical_motion=prior.scope.source == "KR1_motion_control")
        if name not in block.origins.channels:
            raise ValueError("missing channel provenance")
        for field in ("A", "y", "tau"):
            values = getattr(block, field)
            if len(values) != n:
                raise ValueError("incomplete channel")
            request[field].extend(values)
    return request


@dataclass(frozen=True)
class Family:
    # Each row represents an assumed trajectory value V_i = offset_i + B_i x.
    scope: Scope
    origins: Origins
    rows: tuple
    absolute: bool
    ed: int | None = None
    es: int | None = None


def _fraction(poly, stroke, end_diastole):
    """Linear-fractional extrema on the same feasible set, in percent."""
    denominator = poly.project(end_diastole[1:], end_diastole[0])
    dmin = denominator.low.value
    if dmin <= 0:
        raise ValueError("nonpositive ED volume")
    ends = []
    for side in ("low", "high"):
        ratio = 0.
        for _ in range(100):
            row = stroke - ratio * end_diastole
            point = getattr(poly.project(row[1:], row[0]), side)
            path = np.r_[1., point.x]
            ratio = float((stroke @ path) / (end_diastole @ path))
            # For D >= dmin, the gap to the exact ratio is at most |U-qD|/dmin.
            if abs(point.value) <= 1e-10 * dmin:
                ends.append(replace(point, value=100. * ratio))
                break
        else:
            raise NumericalError("fractional optimisation did not converge")
    if ends[0].value > ends[1].value + 1e-8:
        raise NumericalError("inverted fraction")
    return Span(*sorted(ends, key=lambda p: p.value))


def trajectory(prior, channels, keep, family):
    """Optimise over entire affine trajectories. Returns None for an empty set."""
    if family.scope != prior.scope or prior.scope.source != "math":
        raise ValueError("different cycle")
    family.origins.check(frozenset(), prior.scope)
    rows = numbers(family.rows)
    if rows.shape != (len(prior.scope.time), len(prior.box) + 1):
        raise ValueError("one affine volume per time required")
    if type(family.absolute) is not bool:
        raise ValueError("missing volume convention")
    ed, es = family.ed, family.es
    for i in (ed, es):
        if i is not None and (type(i) is not int or not 0 <= i < len(rows)):
            raise ValueError("invalid phase index")
    if ed is not None and es is not None and ed >= es:
        raise ValueError("invalid phase order")
    poly = Polytope(**select(prior, channels, keep))

    def project(row):
        return poly.project(row[1:], row[0])

    delta = project(rows[-1] - rows[0])
    if delta is None:
        return None
    if family.absolute and any(project(r).low.value <= 0 for r in rows):
        raise ValueError("nonpositive absolute volume")
    out = {"delta_ml": delta}
    if ed is not None and es is not None:
        stroke = rows[ed] - rows[es]
        out["stroke_ml"] = project(stroke)
        if out["stroke_ml"].low.value < -1e-9:
            raise ValueError("phase labels allow negative stroke volume")
        if family.absolute:
            out["fraction_pct"] = _fraction(poly, stroke, rows[ed])
    return out
