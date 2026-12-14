"""Scorpion, 100 kHz. Explicit modelling limits, never patient reference intervals."""
import hashlib
import json
from pathlib import Path
import math

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
MATLAB = PROJECT / "MATLAB_TRKG4_real_subjects"
REGISTRY = MATLAB / "configs/tissue_literature_v2.json"
SHA = "faf79c08cdf83a0717ed56ab88751b7cfeccbdf1167226ac363c08bd943936f3"
PROFILE = "itis_v5_lf_gabriel_screening_100000hz_v2"
MATERIALS = ("soft_background", "lung", "bone", "heart", "fat")
REF_TISSUES = ("Muscle", "Lung (Inflated)", "Bone (Cortical)", "Heart Muscle", "Fat")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


require(digest(REGISTRY) == SHA, "Review the tissue registry before changing versions")
db = read(REGISTRY)
profile = db["screening_profiles"]["100000"]
require(profile["id"] == PROFILE and profile["frequency_hz"] == 100000, "Frequency/profile mismatch")
ref = {t: row["gabriel_at_frequency"]["100000"]["rho_ohm_m"] for t, row in db["tissues"].items()}
anchor = tuple(ref[k] for k in REF_TISSUES)
screen = {k: tuple(row["rho_bounds_ohm_m"]) for k, row in profile["compartments"].items()}


def bounds(mode="primary"):
    """Main five-region partition. Lung state is not independently labelled."""
    require(mode in ("primary", "trend"), "Use a named calculation mode")
    return ((2., 3.), (screen["lung_unspecified"][0], 17. if mode == "primary" else 30.),
            (anchor[2], anchor[2]), (1.35, anchor[3]), screen["fat"])


def classify(vector, *, mode, frequency_hz, device):
    require(device == "Scorpion" and frequency_hz == 100000, "Outside Scorpion 100 kHz protocol")
    require(len(vector) == len(MATERIALS), "Wrong material count")
    edges = []
    for key, x, (lo, hi) in zip(MATERIALS, vector, bounds(mode)):
        require(math.isfinite(x) and lo <= x <= hi, f"{key} outside {mode} range")
        if lo != hi and (math.isclose(x, lo, rel_tol=1.e-7) or math.isclose(x, hi, rel_tol=1.e-7)):
            edges.append(key)
    status = "trend_only" if mode == "trend" else ("bound_active" if edges else "interior_candidate")
    return status, edges
