"""IV to V: one immutable, synthetic, same-condition cohort. No human recordings."""
from itertools import pairwise
import json
import math
from pathlib import Path
import re
import sys

from catalog import (CT, GRID, HERE, ROOT, SERIES, SHAPES, STAGES, STATUS, checksum,
                     require, setups)
from bounds import pack, predict, score
from audit import references

sys.path[:0] = [str(SERIES), str(ROOT / "scorpion_20261214")]
import queue_ctl as queue
import limits

require(Path(queue.__file__).resolve() == SERIES / "queue_ctl.py" and
        Path(limits.__file__).resolve() == ROOT / "scorpion_20261214/limits.py",
        "queue origin")
UNITS = dict(V="ml", S="dlnrho", F="dlnrho", L="dlnrho", A="dlnrho",
             J="dlnrho", H="dlnrho", x="mm", y="mm", z="mm",
             rx="rad", ry="rad", rz="rad", D="1")
FIXED = dict(schema="IV-V-1", status=STATUS, subject="U1", role="synthetic_only",
             device="Scorpion", frequency_hz=100000, signal_inputs=[],
             breath="deep_inspiration_hold", shift_mm=0, electrode_order=["I+", "V+", "V-", "I-"],
             y_unit="mOhm", difference="stop-start", passive_bone=True,
             one_lung_region=True, disjoint_regions=True, hidden_phase_predictors=False,
             fitted_records=[], imported_device_parameters=[], observed="full_contour",
             qc="passed", series_II_verified=True, held_out_calibration=True,
             contour_policy="original", design_sha256=checksum(SERIES / "design.csv"))
PROOFS = ("iv", "mesh", "geometry", "single_ct", "bounds", "tolerance", "operator",
          "state", "base_qc")
TIMES = [(rr, a, b) for rr in GRID for a, b in pairwise(GRID[rr])]


def times(doc):
    return [k for k in TIMES if k[0] == doc["rr"]]


def anchor_digest(rr):
    # Canonical queue encoding of motion_series/prepare.py:one_ct.
    src = CT / "run/inputs.json"
    require(checksum(src) == "5576b407c3f55a4abb9ae130ffc593948df5b4718c63888919363573188e5f78",
            "changed original anchor")
    anchor = dict(rr=rr, anchor_pct=GRID[rr][0], mask_sha256=queue.read(src)[{1:"H0", 2:"H9"}[rr]],
                  role="one_ct_only", status=STATUS, coordinate_system="LPS_mm")
    return queue.digest(queue.encode(anchor))


def sha(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "sha256")


def number(x):
    require(type(x) in (float, int) and math.isfinite(x), "expected finite number")
    return x


def exact(value, names):
    require(type(value) is dict and set(value) == set(names), "unexpected or missing fields")


def json_object(items):
    require(len(items) == len(dict(items)), "duplicate JSON key")
    return dict(items)


def load(digest):
    sha(digest)
    folder = HERE / "private"
    path = folder / "iv.json"
    require(path.resolve() == path and path.stat().st_size <= 1024**2, "IV path or size")
    raw = path.read_bytes()
    require(queue.digest(raw) == digest, "IV digest")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=json_object)
    validate(doc)
    return doc


def validate(doc):
    exact(doc, (*FIXED, "rr", "proof", "rho", "units", "box", "setups", "composition", "shape", "policy"))
    require(queue.encode({k: doc[k] for k in FIXED}) == queue.encode(FIXED), "inadmissible provenance")
    exact(doc["proof"], PROOFS)
    for digest in doc["proof"].values():
        sha(digest)
    require(type(doc["rr"]) is int and doc["rr"] in GRID and
            doc["proof"]["single_ct"] == anchor_digest(doc["rr"]), "wrong one_ct anchor")
    require(doc["shape"] in SHAPES and doc["policy"] in ("nearest", "soft")
            and doc["composition"] in ("fixed", "linked", "chambers"), "model family")
    rho = doc["rho"]
    exact(rho, limits.MATERIALS)
    vec = [number(rho[k]) for k in limits.MATERIALS]
    _, edges = limits.classify(vec, mode="primary", device="Scorpion", frequency_hz=100000)
    require(rho["lung"] >= limits.anchor[1], "deep inspiration range")
    if rho["lung"] == limits.anchor[1] and "lung" not in edges:
        edges.append("lung")
    box = doc["box"]
    require(type(box) is dict and "V" in box and set(box) <= UNITS.keys(), "column list")
    exact(doc["units"], box)
    require(doc["composition"] == "fixed" or "H" not in box, "composition counted twice")
    require(doc["shape"] != "sphere" or not set(box).intersection(("D", "rx", "ry", "rz")),
            "sphere orientation/deformation")
    tissues = dict(S=0, L=1, F=4, H=3, A=0, J=0)
    for col, bounds in box.items():
        require(doc["units"][col] == UNITS[col] and type(bounds) is list and len(bounds) == 2,
                "units or bounds")
        lo, hi = map(number, bounds)
        require(lo <= 0 <= hi and hi > lo, "invalid scenario")
        if col in tissues:
            idx = tissues[col]
            lower, upper = limits.bounds()[idx]
            if col == "L":
                lower = max(lower, limits.anchor[1])
            require(lo >= math.log(lower/vec[idx])-1e-14 and hi <= math.log(upper/vec[idx])+1e-14,
                    "rho bounds")
    base = setups()
    require(type(doc["setups"]) is dict and 1 <= len(doc["setups"]) <= 11, "setup count")
    ids, sources, tolerances = set(), set(), {}
    for name, run in doc["setups"].items():
        require(name in base and base[name]["subject"] == "U1" and not base[name]["exclusion"],
                "unapproved setup")
        exact(run, ("caution", "pads_sha256", "channels"))
        sha(run["pads_sha256"])
        require(run["pads_sha256"] not in ids, "reused physical pad set")
        ids.add(run["pads_sha256"])
        leads = base[name]["leads"].split("+")
        require(run["caution"] == ("posterior_contour" if any(k.startswith("R") for k in leads)
                                   else ""), "contour")
        exact(run["channels"], leads)
        for c, row in run["channels"].items():
            exact(row, ("setup", "channel", "depends", "J", "tau", "observations", "source_sha256"))
            sha(row["source_sha256"])
            require(row["source_sha256"] not in sources, "reused row source")
            sources.add(row["source_sha256"])
            require(row["setup"] == name and row["channel"] == c and row["depends"] == [c],
                    "cross-channel dependence")
            exact(row["J"], box)
            for x in row["J"].values():
                number(x)
            require(number(row["tau"]) > 0, "positive tolerance required")
            require(tolerances.setdefault(c, row["tau"]) == row["tau"],
                    "different tolerances in physical controls")
            obs = row["observations"]
            require(type(obs) is list and len(obs) == len(times(doc)), "incomplete observations")
            for r, k in zip(obs, times(doc), strict=True):
                exact(r, ("rr", "start", "stop", "y", "record", "session"))
                require(queue.encode([r["rr"], r["start"], r["stop"]]) == queue.encode(k)
                        and r["record"] == name + "_RR" + str(k[0]) and
                        r["session"] == doc["proof"]["state"], "mixed or reordered observations")
                number(r["y"])
    return edges


def supported(doc):
    return {s: groups for s, groups in STAGES.items()
            if all(set(g.split("+")) <= doc["box"].keys() for g in groups)}


def estimate(doc, name, i):
    """Select one physical installation and transition without passing metadata to fit."""
    rows = doc["setups"][name]["channels"]
    leads = setups()[name]["leads"].split("+")
    return predict(supported(doc), doc["box"], {c: rows[c]["J"] for c in leads},
                   {c: rows[c]["observations"][i]["y"] for c in leads},
                   {c: rows[c]["tau"] for c in leads})


def analyze(doc, name, i):
    raw = estimate(doc, name, i)
    k = times(doc)[i]
    rows = score(raw, references()[k])
    return dict(rows=[dict(r, rr=k[0], start=k[1], stop=k[2], setup=name,
                           shape=doc["shape"], caution=doc["setups"][name]["caution"]) for r in rows],
                detail=pack(raw), unavailable=sorted(set(STAGES)-supported(doc).keys()))


def contrasts(rows):
    """No pooling of setups. The smaller setup needs its own operator AND observations."""
    idx = {(r["setup"], r["rr"], r["start"], r["stop"], r["stage"], r["keep"]): r for r in rows}
    require(len(idx) == len(rows), "duplicate prediction")
    for (name, rr, a, b, stage, keep), r in idx.items():
        if keep == "prior":
            continue
        physical = "U1_" + keep.replace("+", "_")
        if physical == name:
            continue
        other = idx.get((physical, rr, a, b, stage, keep))
        pair = dict(setup=name, reduced=physical, rr=rr, start=a, stop=b, stage=stage, keep=keep,
                    hidden_status=r["status"], removed_status=other["status"] if other else "missing",
                    delta_width_ml=None, delta_midpoint_ml=None, hidden_hits=None, removed_hits=None)
        if other and r["status"] == other["status"] == "ok":
            pair.update(delta_width_ml=other["width_LV"]-r["width_LV"],
                        delta_midpoint_ml=other["error_v1"]-r["error_v1"],
                        hidden_hits=r["both"], removed_hits=other["both"])
        yield pair
