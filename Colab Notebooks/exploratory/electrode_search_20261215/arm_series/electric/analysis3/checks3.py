"""Numerical checks on accepted response arrays. No geometry, field or signal loader."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ARM = HERE.parents[1]
# Use the same frozen recipes as the parent runner. Restore the caller's import path.
_paths = sys.path[:]
try:
    sys.path.insert(0, str(ARM))
    import arm_data
    import design
    import outcomes
    import recipes
finally:
    sys.path[:] = _paths

queue = arm_data.queue
require = queue.require
for _module in (arm_data, design, outcomes, recipes):
    require(Path(_module.__file__).resolve().parent == ARM, "ambiguous arm_series import")
require(Path(queue.__file__).resolve() == ARM.parent / "series/queue_ctl.py", "wrong queue")
VERSION_II = "19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36"
PINS = {
    "design.csv": "10859a483d627c0cb6a5b8a955fcca6aae41304155e31a2538da1e314e2ee1a0",
    "contrasts.csv": "98abb16fdc588ecbdf8a48f576f4a4c49926b1c4f46ced8ac177d73dded096be",
    "pair_matches.csv": "31a3e98f88e6fc0920c17a8f4c0a3cb8f8cec9a220e1484a1c7a8a4092a5bacc",
    "volumes.csv": "629d4322f34e972964e56638bfbb73f6cbc22bbda54381c77e8289c2600c959d",
}
GRIDS = ((1, "inherit"), (1, "fresh"), (2, "inherit"), (2, "fresh"))
GRID_NAMES = ("L1_inherit", "L1_fresh", "L2_inherit", "L2_fresh")
PARTS = recipes.PARTS
require(PARTS == ("near_I", "near_V", "distal_rest", "join", "other_soft", "lung",
                  "bone", "heart", "fat", "arm_bone", "arm_fat"), "column order")
METRICS = ("Z_ohm", "Z_down_ohm", "heart_step_mohm", *("J_"+k+"_ohm" for k in PARTS))
STEP = METRICS.index("heart_step_mohm")
HEART = METRICS.index("J_heart_ohm")
FACTORS = ("first", "second", "joint", "additive", "interaction")
BASELINE = "reference_soft"


def pinned(name):
    file = ARM / "tables" / name
    require(queue.digest(arm_data.normalized(file)) == PINS[name], "changed source: " + name)
    return arm_data.table(file)


def catalog():
    """Only public task/geometry tables. Do not query the running series II."""
    first = "series/design.csv"
    require(queue.digest(arm_data.normalized(ARM.parent / first)) == arm_data.TABLES[first],
            "changed physical sets")
    require(arm_data.series.MODES["heart_down"] == {7: -1} and arm_data.series.STEP == .001,
            "unexpected heart step")
    registry = pinned("design.csv")
    specs = list(design.contrasts())
    bases = design.leads()
    matches = list(design.matched_pairs(bases))
    require(specs == pinned("contrasts.csv") and matches == pinned("pair_matches.csv"),
            "changed contrasts or pairs")
    require(len(matches) == 32 and len(specs) == 86 and sum(bool(s["q11"]) for s in specs) == 31,
            "comparison counts")
    geo = pinned("volumes.csv")
    index = {(r["subject"], r["shape"], r["material"]): r for r in geo}
    require(len(geo) == len(index) == 60, "geometry coverage")
    for r in geo:
        require(r["status"] == arm_data.STATUS and float(r["shift_mm"]) == 0
                and int(r["pads"]) == {"U1": 16, "U2": 20}[r["subject"]]
                and float(r["min_ratio"]) > 0 and 0 <= float(r["max_fat_error_ml"]) <= 1e-7,
                "displaced or unverified geometry")
    active = {q["id"]: q for q in bases if not q["hold"]}
    rows, excluded, seen = [], [], set()
    for r in registry:
        sub, shape, material = r["subject"], r["shape"], r["material"]
        leads = r["leads"].split("+")
        base = "_".join([sub, *leads])
        posterior = bool({"R100", "R200"}.intersection(leads))
        reason = "+".join(k for k in ("CT_cut" if sub == "U1" and "T3" in leads else "",
                                      "shift_review" if shape == "shift" else "") if k)
        require(r["id"] == design.key(base, shape, material) and r["id"] not in seen
                and r["side"] == "LR" and r["exclusion"] == reason
                and r["caution"] == ("posterior_contour" if posterior else "")
                and int(r["disputed_U2"]) == (posterior and sub == "U2")
                and r["preparation"] == ("excluded" if reason else "ok"), "case provenance")
        if reason:
            excluded.append(r)
        else:
            require(base in active and active[base]["leads"] == leads
                    and (sub, shape, material) in index and shape in arm_data.FIXED
                    and material in arm_data.MATERIALS and set(r["after"].split()) <= seen,
                    "unknown setup or prerequisite")
            rows.append(dict(r, base=base, label=shape+"_"+material))
        seen.add(r["id"])
    require(len(rows) == 480 and len(excluded) == 220
            and Counter(r["base"] for r in rows) == {k: 30 for k in active}, "case coverage")
    return rows, excluded, specs, matches


def validate(record, task):
    """Match the exact output of outcomes.response; never coerce a missing array to zero."""
    require(isinstance(record, dict) and set(record) == {"Z_ohm", "J_ohm", "heart_step_mohm"},
            "fields")
    n = len(task["leads"].split("+"))
    for name in ("Z_ohm", "J_ohm", "heart_step_mohm"):
        values = record[name]
        require(type(values) is np.ndarray and values.dtype.kind in "iuf"
                and values.shape == ((n, len(PARTS)) if name == "J_ohm" else (n,)), "shape_"+name)
        require(np.isfinite(values).all(), "nonfinite_"+name)
    z = record["Z_ohm"].astype(float, copy=False)
    heart = record["heart_step_mohm"].astype(float, copy=False)
    j = record["J_ohm"].astype(float, copy=False)
    if task["material"] not in ("core", "both"):
        arm_data.near(j[:, 9], np.zeros(n), "unassigned_bone")
    if task["material"] in ("soft", "core"):
        arm_data.near(j[:, 10], np.zeros(n), "unassigned_fat")
    # Recover the second Z from the signed finite increment, never from J.
    with np.errstate(over="raise", invalid="raise"):
        result = np.column_stack((z, z + heart/1000., heart, j))
    require(np.isfinite(result).all(), "unrepresentable")
    return result


def collect(records, rows):
    """Preserve direct failures, missing prerequisites and answers supplied despite a gap."""
    require(isinstance(records, dict), "records must be a dict")
    allowed = {r["id"] for r in rows}
    for key in records:
        require(type(key) is tuple and len(key) == 3 and type(key[0]) is int
                and type(key[1]) is str and type(key[2]) is str
                and key[:2] in GRIDS and key[2] in allowed, "unexpected, shifted or excluded key")
    cells, inventory = {}, []
    accepted = {g: set() for g in GRIDS}
    for r in rows:
        k = r["id"]
        data = np.full((len(r["leads"].split("+")), len(METRICS), 4), np.nan)
        for pos, g in enumerate(GRIDS):
            key = (*g, k)
            missing = [d for d in r["after"].split() if d not in accepted[g]]
            issue = ""
            if key not in records:
                source = "missing"
            else:
                try:
                    value = validate(records[key], r)
                    source = "valid"
                except (ValueError, FloatingPointError, OverflowError) as exc:
                    issue = str(exc) if type(exc) is ValueError else type(exc).__name__
                    source = "invalid"
            if source == "valid" and not missing:
                data[..., pos] = value
                accepted[g].add(k)
                state = "ok"
            else:
                state = "blocked" if missing and source == "valid" else source
            # Keep each grid independent for diagnostics. A missing earlier package
            # precludes a full conclusion but does not erase an available F1/I2/F2.
            gap = state == "ok" and pos > 0 and k not in accepted[GRIDS[pos-1]]
            inventory.append(dict(level=g[0], integration=g[1], id=k, subject=r["subject"],
                                  leads=r["leads"], caution=r["caution"], disputed_U2=r["disputed_U2"],
                                  source=source, status=state, issue=issue, unavailable_after=" ".join(missing),
                                  sequence_gap=int(gap), response_sha256=(
                                      sha256(data[..., pos].astype("<f8").tobytes()).hexdigest()
                                      if state == "ok" else "")))
        cells.setdefault(r["base"], {})[r["label"]] = data
    return cells, inventory


# A bit set stores every cause, including cancellation of opposite components.
ZERO, SIGN_MESH, SIGN_REMAP, SIGN_TOTAL = 1, 2, 4, 8
MESH, REMAP, TOTAL, ABSENT, MISSING = 16, 32, 64, 128, 256
CAUSES = {ZERO: "zero", SIGN_MESH: "sign_mesh", SIGN_REMAP: "sign_remap",
          SIGN_TOTAL: "sign_total", MESH: "mesh", REMAP: "remap", TOTAL: "total",
          ABSENT: "absent_part", MISSING: "incomplete"}
CODES = tuple("+".join(name for bit, name in CAUSES.items() if mask & bit)
              for mask in range(512))


@dataclass
class Screen:
    data: np.ndarray
    changes: np.ndarray
    l1: np.ndarray
    l2: np.ndarray
    hidden: np.ndarray
    one1: np.ndarray
    one2: np.ndarray


def _limits(a, b):
    """Use the same two Z criteria as outcomes.mesh_check (including Z=0)."""
    good = np.isfinite(a) & np.isfinite(b)
    limit = np.zeros(a.shape, bool)
    percent = np.full(a.shape, -1, dtype=np.int8)
    x, y = a[good], b[good]
    check = outcomes.mesh_check(x, y, x, y)
    limit[good] = check["base_limit"]
    percent[good] = check["one_percent"]
    return limit, percent


def screen(data, *, raw=False, absent=False):
    """Last axis I1,F1,I2,F2. Only absolute Z uses the tolerance in ohms."""
    require(data.shape[-2:] == (len(METRICS), 4) and not np.isinf(data).any(), "numeric shape")
    i, a, b, c = np.moveaxis(data, -1, 0)
    with np.errstate(over="raise", invalid="raise"):
        l1, mesh, remap, total = a-i, b-a, c-b, c-a
        known = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        require(np.allclose((mesh+remap)[known], total[known], atol=1e-12, rtol=1e-12),
                "grid closure")
    ok1 = np.isfinite(i) & np.isfinite(a)
    ok2 = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    z = np.zeros(a.shape, bool)
    if raw:
        z[..., :2] = True
    # Effect comparisons use the same final denominator |c| for all three changes.
    reason1 = np.zeros(a.shape, dtype=np.int16)
    reason2 = np.zeros(a.shape, dtype=np.int16)
    reason1[~z & ((i == 0) | (a == 0))] |= ZERO
    reason2[~z & ((a == 0) | (b == 0) | (c == 0))] |= ZERO
    reason1[~z & (np.sign(i) != np.sign(a))] |= SIGN_REMAP
    for u, v, bit in ((a, b, SIGN_MESH), (b, c, SIGN_REMAP), (a, c, SIGN_TOTAL)):
        reason2[~z & (np.sign(u) != np.sign(v))] |= bit
    reason1[~z & (abs(l1) >= abs(a))] |= REMAP
    for diff, bit in ((mesh, MESH), (remap, REMAP), (total, TOTAL)):
        reason2[~z & (abs(diff) >= abs(c))] |= bit
    one1 = np.full(a.shape, -1, dtype=np.int8)
    one2 = one1.copy()
    if raw:
        for u, v, target, bit, pct in ((i, a, reason1, REMAP, one1), (a, b, reason2, MESH, None),
                                       (b, c, reason2, REMAP, None), (a, c, reason2, TOTAL, one2)):
            passed, separate = _limits(u[z], v[z])
            target[z] |= (~passed).astype(np.int16)*bit
            if pct is not None:
                pct[z] = separate
    reason1 = np.where(ok1, np.where(absent, ABSENT, reason1), MISSING)
    reason2 = np.where(ok2, np.where(absent, ABSENT, reason2), MISSING)
    # A comparison using F1 and F2 alone would overlook this failed check.
    hidden = (reason2 & (MESH | REMAP | SIGN_MESH | SIGN_REMAP) != 0) & (
        (reason2 & (SIGN_TOTAL | TOTAL)) == 0) & (z | ((a != 0) & (c != 0)))
    return Screen(data, np.stack((l1, mesh, remap, total), axis=-1),
                  reason1, reason2, hidden, one1, one2)


# Attribute failure of a comparison separately from failure of an input to it.
SRC_Z, SRC_DOWN, SRC_STEP, SRC_J, SRC_JH, SRC_MISSING, MINUS, PLUS = (1 << k for k in range(8))
SOURCES = {SRC_Z: "base_Z", SRC_DOWN: "down_Z", SRC_STEP: "heart_step",
           SRC_J: "derivative", SRC_JH: "heart_derivative", SRC_MISSING: "missing_cell",
           MINUS: "minus_effect", PLUS: "plus_effect"}
SUPPORT = tuple("+".join(v for k, v in SOURCES.items() if mask & k) for mask in range(256))
INDICES = dict(change=(0, 1), first=(0, 1), second=(0, 2), joint=(0, 3),
               additive=(0, 1, 2), interaction=(0, 1, 2, 3))


@dataclass
class Panel:
    """Arrays have dimensions (state or term, lead, metric[, grid])."""
    labels: list
    check: Screen
    absent: np.ndarray
    support: np.ndarray

    def eligible(self):
        return (self.check.l2 == 0) & (self.support == 0)


def raw_panel(states):
    labels = list(states)
    values = np.stack(list(states.values()))
    absent = np.zeros(values.shape[:-1], dtype=bool)
    for i, label in enumerate(labels):
        material = label.split("_")[-1]
        absent[i, :, -2] = material not in ("core", "both")
        absent[i, :, -1] = material in ("soft", "core")
    chk = screen(values, raw=True, absent=absent)
    support = np.zeros_like(chk.l2)
    # Heart-step claims need both absolute values and the original heart derivative.
    for col, code in ((0, SRC_Z), (1, SRC_DOWN), (HEART, SRC_JH)):
        support[..., STEP] |= np.where(chk.l2[..., col] != 0, code, 0).astype(np.int16)
    support[..., 3:] |= np.where(chk.l2[..., :1] != 0, SRC_Z, 0).astype(np.int16)
    return Panel(labels, chk, absent, support)


def contrasts(states, raw, specs):
    """Use the same signed operations as outcomes.paired on already validated arrays."""
    inputs = raw.support.copy()
    codes = np.array([SRC_Z, SRC_DOWN, SRC_STEP] + [SRC_J]*len(PARTS), dtype=np.int16)
    inputs |= ((raw.check.l2 != 0) & ~raw.absent)*codes
    inputs[raw.check.l2 == MISSING] |= SRC_MISSING
    idx = {label: n for n, label in enumerate(raw.labels)}
    values, labels, support, absent = [], [], [], []
    for spec in specs:
        keys = [spec[k] for k in ("q00", "q10", "q01", "q11") if spec[k]]
        ix = [idx[k] for k in keys]
        valid = np.isfinite(raw.check.data[ix]).all(axis=(0, 1, 2))
        with np.errstate(over="raise", invalid="raise"):
            terms = outcomes.compare(states, spec)
            require(tuple(terms) == (FACTORS if len(keys) == 4 else ("change",)), "terms")
            if len(keys) == 4:
                require(np.allclose((terms["joint"]-terms["additive"])[..., valid],
                                    terms["interaction"][..., valid], rtol=1e-12, atol=1e-12),
                        "factorial closure")
        for part, data in terms.items():
            # A four-corner experiment is indivisible, even for its first term.
            data[..., ~valid] = np.nan
            subset = [ix[j] for j in INDICES[part]]
            absent.append(raw.absent[subset].all(axis=0))
            dependency = np.bitwise_or.reduce(inputs[subset], axis=0)
            if not valid[1:].all():
                dependency |= SRC_MISSING
            support.append(dependency)
            values.append(data)
            labels.append((spec["name"], part))
    require(len(labels) == len(set(labels)) == 210, "signed term coverage")
    absent = np.stack(absent)
    return Panel(labels, screen(np.stack(values), absent=absent), absent, np.stack(support))


def pair_panel(match, setups, panels):
    """Separate the retained channel from the substituted one, even if indices change."""
    ordered, masks, support = [], [], []
    left, right = (panels[match[key]] for key in ("minus", "plus"))
    require(left.labels == right.labels, "different contrasts")
    for p, side, role, bit in ((left, "minus", "old", MINUS), (right, "plus", "new", PLUS)):
        row = setups[match[side]]
        leads = row["leads"].split("+")
        require(row["subject"] == match["subject"] and
                set(leads) == {match["common"], match[role]}, "pair matching")
        order = [leads.index(match["common"]), leads.index(match[role])]
        ordered.append(p.check.data[:, order])
        masks.append(p.absent[:, order])
        issues = p.support[:, order].copy()
        issues[(p.check.l2[:, order] != 0) & ~masks[-1]] |= bit
        support.append(issues)
    minus, plus = ordered
    absent = masks[0] & masks[1]
    with np.errstate(over="raise", invalid="raise"):
        result = screen(plus-minus, absent=absent)
    return Panel(left.labels, result, absent, support[0] | support[1]), minus, plus
