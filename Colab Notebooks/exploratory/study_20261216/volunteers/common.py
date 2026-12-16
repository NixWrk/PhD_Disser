"""Read-only inventory access. Never put source paths or aliases in output."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
NB = EXP.parent
ROOT = NB.parent
HIDDEN = EXP / "hidden_ct_20261215"
REGISTRY = ROOT / "configs/scorpion_canonical_stl.json"
SESSIONS = EXP / "electrode_search_20261215/sessions"
OCT = ROOT / "Experiments/scorpion_20261022"


def require(condition, code):
    if not condition:
        raise ValueError(code)


def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, subjects=None):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return [r for r in csv.DictReader(src) if subjects is None or r["subject"] in subjects]


def unique(rows, key):
    out = {}
    for row in rows:
        k = key(row)
        require(k not in out, "duplicate key")
        out[k] = row
    return out


def registry():
    audit = js(EXP / "scorpion_20261214/ct_fem/result.json")
    require(audit["registry_sha256"] == sha(REGISTRY), "static registry changed")
    by_version = {"v5": "U1", "v2": "U2", "v4": "U3"}
    cases = {}
    for entry in js(REGISTRY)["subjects"]:
        version = Path(entry["FEM_preparation_directory"]).name.split("_")[-1]
        require(version in by_version, "unknown static case")
        subject = by_version.pop(version)
        check = audit["cases"]["У" + subject[-1]]
        require(check["pipeline"] == version, "pipeline identity")
        cases[subject] = entry, version
    require(not by_version and len({e["subject_alias"] for e, v in cases.values()}) == 3,
            "incomplete registry")
    return cases
