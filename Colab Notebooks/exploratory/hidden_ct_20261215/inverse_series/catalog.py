"""Series V. Strictly local, frozen dependencies and a reproducible factorial design."""
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CT = HERE.parent
ROOT = CT.parent
SERIES = ROOT / "electrode_search_20261215" / "series"
STATUS = "exploratory_hypothesis_not_validated"
GRID = {1: (14, 23, 33, 43, 53, 62, 72, 82, 92), 2: (1, 11, 21)}
SHAPES = ("native", "sphere", "ellipsoid")
SOURCES = (
    SERIES / "queue_ctl.py", SERIES / "design.csv",
    ROOT / "scorpion_20261214/limits.py",
    *(CT / name for name in (
        "intervals/projection.py", "intervals/protocol.py", "intervals/replay.py",
        "intervals/scenarios.csv", "intervals/kr1.csv", "intervals/holdout.csv",
        "coverage/compare.py", "coverage/by_transition.csv", "coverage/summary.csv",
        "cardiac/phases.csv", "cardiac/pairs.csv", "exchange/changes.csv",
        "exchange/paths.csv", "run/sensitivity.csv", "run/residual.csv",
        "run/errors.csv", "run/transitions.csv", "run/forward.py", "run/predict.py"
    ))
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def checksum(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def manifest():
    return "".join(f"{checksum(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in SOURCES)


def verify():
    require(manifest() == (HERE / "inputs.sha256").read_text(encoding="utf-8"),
            "input version mismatch: review sources")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def setups():
    base = {}
    design = read(SERIES / "design.csv")
    require(len(design) == len({r["id"] for r in design}) == 184, "design inventory")
    for r in design:
        if r["mode"] != "base":
            continue
        lead = tuple(r["leads"].split("+"))
        sub = r["subject"]
        require(sub in ("U1", "U2") and r["id"] == "_".join((sub, *lead))
                and len(set(lead)) == len(lead) and 1 <= len(lead) <= 3
                and set(lead) <= {"A", "T3", "T4", "R100", "R200"}
                and not {"R100", "R200"} <= set(lead), "unknown layout")
        cut = sub == "U1" and "T3" in lead
        contour = sub == "U2" and any(k.startswith("R") for k in lead)
        require(r["exclusion"] == ("CT_cut" if cut else "") and
                r["caution"] == ("posterior_contour" if contour else ""), "changed exclusions")
        base[r["id"]] = r
    require(len(base) == 40 and sum(bool(r["exclusion"]) for r in base.values()) == 9,
            "physical set count")
    return base


def subsets(leads):
    for n in range(len(leads) + 1):
        yield from combinations(leads, n)


def designs():
    base = setups()
    for name, r in base.items():
        sub = r["subject"]
        leads = r["leads"].split("+")
        for keep in ([()] if r["exclusion"] else subsets(leads)):
            smaller = "_".join((sub, *keep)) if keep and len(keep) < len(leads) else ""
            if smaller:
                require(smaller in base and not base[smaller]["exclusion"], "missing physical control")
            state = r["exclusion"] or ("await_IV" if sub == "U1" else "no_phase_reference")
            yield dict(setup=name, installed=r["leads"], keep="+".join(keep) or
                       ("excluded" if r["exclusion"] else "prior"),
                       hidden="+".join(k for k in leads if k not in keep) if not r["exclusion"] else "",
                       physical_control=smaller, source_caution=r["caution"],
                       caution="posterior_contour" if any(k.startswith("R") for k in leads) else "",
                       status=state)


# A grouped column is the SUM of the contributions of disjoint regions.
# Independent branches free one factor at a time, then their combinations.
COMMON = ("V", "S+F+A+J")
TISSUE = ("V", "S", "F", "L", "A", "J")
MOVE = TISSUE + ("x", "y", "z")
STAGES = {
    "volume": ("V",),
    "common": COMMON,
    "lung": COMMON + ("L",),
    "fat": ("V", "S+A+J", "F", "L"),
    "arms": ("V", "S+J", "F", "L", "A"),
    "join": TISSUE,
    "x": TISSUE + ("x",), "y": TISSUE + ("y",), "z": TISSUE + ("z",),
    "xyz": MOVE,
    "turn": MOVE + ("rx", "ry", "rz"),
    "deform": MOVE + ("rx", "ry", "rz", "D"),
    "heart_control": ("V", "H"),
    "free_heart": MOVE + ("rx", "ry", "rz", "D", "H"),
}
PARENTS = {
    "common": ("volume",), "lung": ("common",), "fat": ("lung",),
    "arms": ("fat",), "join": ("arms",), "x": ("join",), "y": ("join",),
    "z": ("join",), "xyz": ("x", "y", "z"), "turn": ("xyz",),
    "deform": ("turn",), "heart_control": ("volume",),
    "free_heart": ("deform", "heart_control")
}


def stages():
    for key, groups in STAGES.items():
        yield dict(stage=key, after=" ".join(PARENTS.get(key, ())), columns=" ".join(groups),
                   heart="fixed_only" if "H" in groups else "per_model")


def trials():
    for rr, points in GRID.items():
        for start, stop in zip(points, points[1:]):
            yield dict(rr=rr, start=start, stop=stop, role="development" if rr == 1 else "check",
                       archive_anchor="RR1_14", iv_anchor=f"RR{rr}_{points[0]}",
                       reference="U1_v1_v2", target="delta_only")
