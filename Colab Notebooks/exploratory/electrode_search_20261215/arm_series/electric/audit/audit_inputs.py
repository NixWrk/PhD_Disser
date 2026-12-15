"""Read the pinned series I/II releases. No queue submission, solver or producer writes."""

from collections import Counter
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from audit_math import BASES, EXTRA, PARTS, need, posterior, validate_design

sys.dont_write_bytecode = True
for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
ES = HERE.parents[2]
ROOT = ES.parents[2]
S = ES / "series"
R = ES / "refinement"
ARM = ES / "arm_series"
PRIVATE = HERE / "private"
VERSION = "19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36"
FIRST = "33a951b3ebe19fbf22df80770667cddccecdfbc709595c185d6eeca083b997bc"
OUT = R / "private/runs" / VERSION
GRIDS = R / "mesh/private"
PARTS_VERSION = "d535fe564da4f186418269ecdcfdc2ba7ea314bed92635f4c3e30271adfa0fc5"
GRID_VERIFIER = "6d282a22071c9b907e0930d6ed3fd761aa084bca9a63d6b7c3a239196b978ec1"
PINS = {
    R / "control_II.csv": "e3ba4e764f844504520b5adb7641e3d16060fc9831259530763a154fc6befebe",
    R / "control_II_U2.csv": "ad0c547a41d418f628ce27694aa62beb5250e377272bb21d33e9ee867358ae2f",
    R / "tasks.csv": "b42e1eae3a429edffaced20857fe168a0150c69cd73af056bb251afbdce4af12",
    R / "L0.csv": "d16e11992c7350d481b32cdec5a327eeab9ef9aee956d2106c19bd5fd7aa5859",
    R / "baseline.py": "da7fec22a8b855e8b69b5960ba9266ea8fa5f0892e6e0a9cc8b9144cebf356e0",
    S / "control_L0.csv": "d24331220c291997cebe0c46449705ac1efe09e259e9bd526f0a6e1e0c75c934",
    ARM / "tables/design.csv": "10859a483d627c0cb6a5b8a955fcca6aae41304155e31a2538da1e314e2ee1a0",
    R / "mesh/grids.py": GRID_VERIFIER,
    GRIDS / "source_verification.json": "6a2d7ea0a0ab60698938a7596035925d8300f12cd799a101329e474b10bbafbd",
    GRIDS
    / (
        "verified_" + GRID_VERIFIER + ".json"
    ): "bae66778087056ac41477e775690f9a458f2e9f7ed0364d1d88ec9235bd48157",
    R
    / "private"
    / (VERSION + "_supports.json"): "286f73bcc1735eefb50c279e37c7a91d9dbc13e2ba5bb96ac02588000e1ecef9",
    S
    / "private/input"
    / (FIRST + ".json"): "f35670ad04d5a517d09ce336da5ba2ef776ec27ade030f5872364ede2fc3011b",
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(path, expected, label):
    need(sha(path) == expected, "SHA-256 " + label)


def duplicates(pairs):
    result = dict(pairs)
    need(len(result) == len(pairs), "duplicate JSON key")
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=duplicates)


def read(path):
    return decode(path.read_bytes())


def original():
    """The SHA of the canonical queue plan is the authorized version."""
    stamp(OUT / "plan.json", VERSION, "II plan")
    frozen = read(OUT / "plan.json")
    need(
        frozen["origin"]["origin"] == FIRST
        and frozen["device"] == "Scorpion"
        and frozen["kind"] == "refinement_L1_L2"
        and frozen["frequency"] == 100000,
        "series metadata",
    )
    for name, digest in frozen["program"].items():
        if name == "limits.py":
            path = ES.parent / "scorpion_20261214" / name
        elif name.startswith("trkg4_"):
            path = ROOT / "MATLAB_TRKG4_real_subjects/src" / name
        else:
            path = ES / name
        stamp(path, digest, "program " + path.name)
    validate_design(frozen["tasks"])
    return frozen


def load_modules():
    """Check the release before importing its drivers. Called only by CLI or tests."""
    sys.path[:0] = [str(R), str(S), str(R / "mesh")]
    import series_two as two
    import check_first as one
    import contrasts
    import queue_ctl as queue
    import baseline
    import grids

    for module, folder in [
        (one, R),
        (two, R),
        (contrasts, R),
        (baseline, R),
        (grids, R / "mesh"),
        (one.base, S),
        (one.first, S),
        (queue, S),
    ]:
        need(Path(module.__file__).resolve().parent == folder, "unexpected import")
    need(one.ORIGIN == FIRST and two.RUNS / VERSION == OUT, "queue origin")
    return two, one, queue, contrasts, baseline, grids


def readonly_protocol(two, one):
    """Regenerate L0 supports in memory and compare every historical write byte for byte."""
    files = {}
    seen = []
    original_prepare = one.first.prepare

    def capture(subject, cache):
        body, checks = original_prepare(subject, cache)
        need(len(checks) == {"U1": 16, "U2": 20}[subject], "L0 contact count")
        files[subject] = body
        return body, checks

    def existing(path, *args, **kwargs):
        need(path in (one.first.CACHE, one.PRIVATE) and path.is_dir(), "missing source directory")

    def compare(path, raw, replace=False):
        need(not replace and path.is_file() and path.read_bytes() == raw, "immutable L0 cache")
        seen.append(path)

    # These are process-local bindings during a single synchronous call. The original
    # writers would otherwise create a missing cache, masking the failure.
    with (
        patch.object(one.first, "prepare", capture),
        patch.object(one.base, "write", compare),
        patch.object(one, "write", compare),
        patch.object(Path, "mkdir", existing),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        plan, inputs, initial = two.protocol()
    expected = [Path(files[s]["support"]["path"]) for s in ("U1", "U2")]
    need(Counter(seen) == Counter([*expected, one.PRIVATE / "checked_I.json"]), "L0 support verification")
    return plan, inputs, initial, files


def controls(one, two, q, files, inputs, initial):
    """Reconstruct exact request bytes, not just the completion lines of the two logs."""
    first = one.first
    saved = read(first.CACHE / (FIRST + ".json"))
    d = first.PRIVATE / saved["folder"]
    need(
        d.resolve().parent == first.PRIVATE.resolve()
        and saved["version"] == FIRST
        and saved["check"] == "CONTACT_CHECK 11 20",
        "L0 support provenance",
    )
    stamp(d / "matlab.log", saved["log"], "I supports")
    need(
        saved["check"] in (d / "matlab.log").read_text(encoding="utf-8", errors="replace").splitlines(),
        "L0 support log",
    )
    requests = []
    for s in one.base.S:
        cases = [
            dict(subject=s, leads=t["leads"])
            for t in one.base.tasks("base")
            if t["subject"] == s and not t["hold"]
        ]
        requests.append(dict(first.description(s, files), cases=cases))
    need((d / "input.json").read_bytes() == q.encode(requests), "I support request")
    two.check_supports(VERSION)
    proof = read(two.PRIVATE / (VERSION + "_supports.json"))
    folder = two.PRIVATE / proof["folder"]
    expected = []
    for info in inputs.values():
        cases = [
            dict(subject=t["subject"], leads=t["leads"])
            for t in two.selected()
            if t["subject"] == info["subject"] and t["mode"] == "base"
        ]
        expected.append(dict(info, cases=cases))
    need(
        len(expected) == 8
        and sum(len(r["cases"]) for r in expected) == 44
        and (folder / "input.json").read_bytes() == q.encode(expected)
        and not (folder / "response.json").exists(),
        "44 support checks",
    )
    with (S / "control_L0.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need(len(rows) == 3, "I control count")
    for row in rows:
        k = row["participant"] + "_" + row["physical_leads"].replace("+", "_")
        v = initial[k]
        need(
            v["T"][1][0] == float(row["Z_A_ohm"])
            and v["T"][3][2] == float(row["Z_T_ohm"])
            and row["decision"] == "pass"
            and row["n_compared"] == "22",
            "I reference pair",
        )
    return dict(
        I=31,
        II=44,
        request_I=q.digest(q.encode(requests)),
        request_II=proof["request"],
        log_I=saved["log"],
        log_II=proof["log"],
    )


def check_bases(tasks):
    """Preserve historical flags, add a separate posterior label for both participants."""
    with (ARM / "tables/design.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["shape"] == "reference" and r["material"] == "soft"]
    need(len(rows) == 20, "III design count")
    active = set()
    for r in rows:
        s = r["subject"]
        leads = r["leads"].split("+")
        tag = "_".join([s, *leads])
        cut = s == "U1" and "T3" in leads
        need(
            r["id"] == tag + "_reference_soft"
            and r["side"] == "LR"
            and r["exclusion"] == ("CT_cut" if cut else "")
            and r["preparation"] == ("excluded" if cut else "ok")
            and r["caution"] == posterior(leads)
            and int(r["disputed_U2"]) == int(bool(posterior(leads)) and s == "U2"),
            "III design",
        )
        if not cut:
            active.add(tag)
    measured = {t["source"] for t in tasks if t["mode"] == "base"}
    need(
        measured == set(BASES) and active - measured == set(EXTRA) and len(active) == 16,
        "III independent reference scope",
    )


def input_queue(root, version, queue):
    folder = root / version
    plan = read(folder / "plan.json")
    state = read(folder / "status.json")
    need(
        queue.validate_plan(plan) == state["version"] == version
        and state["jobs"] == {s["id"]: "ok" for s in plan["tasks"]},
        "geometry queue",
    )
    values = {}
    for task in plan["tasks"]:
        key = task["id"]
        row = read(folder / key / "accepted.json")
        need(
            row["version"] == version
            and row["id"] == key
            and row["sha256"] == queue.digest(queue.encode(row["payload"])),
            "geometry acceptance",
        )
        values[key] = row["payload"]
    return plan, values


def geometry_inputs(base, queue, grids, plan):
    proof = read(GRIDS / "source_verification.json")
    checked = read(GRIDS / ("verified_" + GRID_VERIFIER + ".json"))
    mesh_plan, grids_saved = input_queue(GRIDS / "queue_mesh", checked["queue"], queue)
    op_plan, ops = input_queue(GRIDS / "queue_parts", PARTS_VERSION, queue)
    need(
        checked["producer"] == proof["code"] == mesh_plan["code"]
        and checked["verifier"] == op_plan["mesh_code"] == GRID_VERIFIER
        and op_plan["zones"] == mesh_plan["zones"] == base.ZONES
        and mesh_plan["contacts"] == base.ARCHIVE,
        "grid versions",
    )
    for key, file in [
        ("code", R / "mesh/parts.py"),
        ("kernel", ES / "paired/operators.py"),
        ("stiffness", ES / "paired/arms.py"),
    ]:
        stamp(file, op_plan[key], "operator " + key)
    need(
        grids_saved.keys() == ops.keys() == checked["products"].keys() and len(ops) == 4, "geometry coverage"
    )
    source_hashes = {}
    for subject in ("U1", "U2"):
        job, prep, guides, contacts = grids.sources(subject)
        origin = dict(
            job=queue.digest(queue.encode(job)),
            prep=sha(Path(job["mesh"]).with_name("preparation.local.json")),
            contacts=contacts,
            mesh=job["mesh_sha"],
            guides={k: queue.digest(a.tobytes()) for k, a in guides.items()},
        )
        need(origin == proof["subjects"][subject], "original CT metadata")
        cfg = prep["configuration"]["inputs"]
        ct = [cfg["ct"], *cfg["masks"].values()]
        need(len(ct) == 5, "CT masks")
        for path in ct:
            need(Path(path).drive == HERE.drive, "CT must be local")
            stamp(path, prep["sources"][path], "CT or mask")
        source_hashes[subject] = [prep["sources"][path] for path in ct]
        stamp(job["cem"], job["cem_sha"], "source contacts")
        for path, digest in zip(job["answers"], job["answer_sha"], strict=True):
            stamp(path, digest, "historic reference")
        body = prep["completed_geometry_settings"]["body"]
        shape = ROOT / body["source_stl"]
        stamp(shape, body["source_stl_sha256"], "surface")
        stamp(shape.with_name("contact_placement.local.json"), job["placement_file_sha"], "join")
        for level in (1, 2):
            name = f"{subject}_L{level}"
            grid = grids_saved[name]
            need(
                grid == read(GRIDS / name / "ready.json")
                and grid["code_sha"] == proof["code"]
                and grid["prep_sha"] == job["frac_sha"]
                and checked["products"][name]
                == dict(mesh=grid["sha"], ready=plan["inputs"][name + "_fresh"]["grid"]),
                "mesh agreement",
            )
            for variant in ("inherit", "fresh"):
                raw = read(GRIDS / name / f"parts_{variant}.json")
                need(
                    ops[name]["markers"][variant] == raw
                    and raw["code_sha"] == op_plan["code"]
                    and raw["paired_kernel"] == op_plan["kernel"],
                    "operator agreement",
                )
    return dict(
        ct_and_masks=10,
        grids=4,
        operators=8,
        source_digest=queue.digest(queue.encode(source_hashes)),
        mesh_version=checked["queue"],
        parts_version=PARTS_VERSION,
    )


def contact_inputs(base, plan, files):
    import numpy as np
    from scipy.io import loadmat

    counts = Counter()
    for s in ("U1", "U2"):
        expected = [t for t in base.tasks("base") if t["subject"] == s and not t["hold"]]
        codes = [k for k in base.CODES if (s, k) != ("U1", "T3")]
        original = read(base.DATA / (s + "_contacts.json"))
        for level in (0, 1, 2):
            folder = R / "pads/private" / f"{s}_L{level}"
            ready = read(folder / "ready.json")
            for name in ("pads", "support", "geometry"):
                file = folder / (name + (".json" if name == "geometry" else ".mat"))
                stamp(file, ready[name + "_sha"], "contact " + name)
            need(
                ready["subject"] == s
                and ready["level"] == level
                and ready["leads"] == codes
                and ready["roles"] == ["I+", "V+", "V−", "I−"]
                and all(
                    ready[k + "_sha"] == files[s][key]["sha"]
                    for k, key in [
                        ("reference_pads", "pads"),
                        ("reference_support", "support"),
                        ("parent", "mesh"),
                    ]
                )
                and ready["placement"] == original["contacts_source"]["placement_sha256"]
                and ready["contacts_sha"] == sha(base.DATA / (s + "_contacts.json"))
                and ready["flags"]
                == ({} if s == "U1" else {"R100": "posterior_contour", "R200": "posterior_contour"}),
                "pad origins",
            )
            for name, stamp_value in ready["series_code"].items():
                need(
                    [v for k, v in plan["program"].items() if Path(k).name == name] == [stamp_value],
                    "contact code identity",
                )
            labels = read(folder / "geometry.json")
            rows = {(r["lead"], r["role"]): r for r in labels["rows"]}
            need(len(rows) == len(labels["rows"]) == len(labels["contacts"]) == 4 * len(codes), "pad scope")
            arms, other = (loadmat(folder / (name + ".mat")) for name in ("pads", "support"))
            need(arms["zc"].item() == 0.01, "contact impedance")
            groups = {}
            for code in codes:
                nodes = set()
                for j, role in enumerate(ready["roles"], 1):
                    key = f"{code}_{j}"
                    r = rows[code, role]
                    src = original["leads"][code][j - 1]
                    patch_data = labels["contacts"][key]
                    need(
                        r["subject"] == s
                        and r["level"] == level
                        and src["role"] == role
                        and r["flag"] == (posterior([code]) if s == "U2" else "")
                        and r["projection_error_mm"] < 1e-7
                        and r["centre_change_mm"] < 1e-8
                        and abs(r["delta_area_mm2"]) < 1e-8
                        and r["offset_mm"] < 0.75
                        and patch_data["raw"] == src["raw"]
                        and patch_data["model"] == src["model"]
                        and np.linalg.norm(np.subtract(patch_data["centre"], src["centre"])) < 1e-8,
                        "contact moved or mislabeled",
                    )
                    if code == "A":
                        ids = np.unique(arms["face" + str(j)])
                    else:
                        ids = other["nodes" + key].ravel()
                        mass = other["mass" + key]
                        need(
                            np.all(np.diff(ids.astype(int)) > 0)
                            and r["mass_error"] < 1e-12
                            and mass.shape == (len(ids), len(ids))
                            and abs(mass.sum() * 0.01 * 1e6 - r["area_mm2"]) < 1e-8,
                            "pad mass",
                        )
                    need(len(ids) == r["nodes"] and ids.min() > 0 and nodes.isdisjoint(ids), "contact nodes")
                    nodes.update(ids)
                    counts["contacts"] += 1
                groups[code] = nodes
            need(len(labels["sets"]) == len(expected), "physical sets")
            for q, record in zip(expected, labels["sets"], strict=True):
                selected = [groups[k] for k in q["leads"]]
                need(
                    record["leads"] == q["leads"]
                    and record["flag"] == q["flag"]
                    and sum(map(len, selected)) == record["nodes"] == len(set.union(*selected)),
                    "overlap or physical set mismatch",
                )
                counts["sets"] += 1
    need(counts == {"contacts": 108, "sets": 93}, "contact coverage")
    return dict(counts)


def provenance(frozen):
    import psutil

    need(psutil.virtual_memory().available > 30 * 2**30, "memory reserve 25 GiB plus 5 GiB")
    for path, wanted in PINS.items():
        stamp(path, wanted, "source " + path.name)
    two, one, queue, contrasts, baseline, grids = load_modules()
    plan, inputs, initial, files = readonly_protocol(two, one)
    need(
        plan == frozen
        and queue.validate_plan(plan) == VERSION
        and queue.encode(plan) == (OUT / "plan.json").read_bytes(),
        "II reconstructed protocol",
    )
    need(
        plan["origin"] == read(R / "private/checked_I.json")
        and len(initial) == 151
        and tuple(one.base.PARTS) == PARTS,
        "series I evidence",
    )
    expected = [
        dict(
            id=t["id"],
            level=t["level"],
            variant=t["variant"],
            reference=t["source"],
            flag=t["flag"],
            after=" ".join(t["after"]),
        )
        for t in plan["tasks"]
    ]
    need(one.first.table(expected) == (R / "tasks.csv").read_bytes(), "task table")
    need(one.first.table(baseline.summary(initial)) == (R / "L0.csv").read_bytes(), "L0 deltas")
    check_bases(plan["tasks"])
    checks = dict(
        controls=controls(one, two, queue, files, inputs, initial),
        geometry=geometry_inputs(one.base, queue, grids, plan),
        contacts=contact_inputs(one.base, plan, files),
        origin=plan["origin"],
    )
    return inputs, initial, checks, one, queue, contrasts
