"""Only frozen, de-identified tables and the October paired-cycle archive."""

import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from exchange import require

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SK = PROJECT / "hidden_ct_20261215"
KR = PROJECT / "critical_review_20261216"
ES = PROJECT / "electrode_search_20261215"
WINDOWS = ES / "holdout"
PAIRS = PROJECT.parent / ".notebook-runs" / ES.name / "holdout"
LABELS = PAIRS / "labels_v1"
SCORE = PAIRS / "forecast_v1" / "score"
STATUS = "exploratory_hypothesis_not_validated"

PINS = {
    "phases": (
        SK / "cardiac/phases.csv",
        "4a30e75b93bb3c6764ba80e9e6e573ee8311788dd051c8f237a0ec0c600b958b",
    ),
    "changes": (
        SK / "exchange/changes.csv",
        "d9254c0817b7efa8407865780c84abde10e5862335ad60eea1a25d4ae7018df7",
    ),
    "fractions": (
        SK / "motion_series/fractions.csv",
        "c84344de94a92eefe55ce8f0a9b0e5a067fd26fe030127cd4df19cc9e66b3238",
    ),
    "boundary": (
        SK / "motion_series/boundary.csv",
        "d2a623a3be073dde55b584c3c3bc1ef0d0d1cc623a1af3d444f5a2c44ff2642d",
    ),
    "channels": (
        KR / "channels.csv",
        "4de7c4f2e3023e821a0b1a837408bb256703b4b9e5614415fc89d8803a385fdf",
    ),
    "pulse": (KR / "pulse.csv", "58bcf19c79f646c12445adc720b7f6239acc909f558e3c86469f6e84639225e4"),
    "limits": (
        ES / "paired/scalar_limit.csv",
        "d51e8ef91c9235c4e9025d071a9c426747c4104380e0139f4a47e1cba35fae25",
    ),
    "windows": (
        WINDOWS / "windows.csv",
        "e63ecfa360fb861c23405f060ab8a7ce1ea50cfb13eb3bb9c16d7a1a1a4f7c3a",
    ),
    "provenance": (
        WINDOWS / "provenance.json",
        "e241139757b02e4a898f12ee4f1c5ce704d48aa6919ace72af9fcdb5ca0fd520",
    ),
    "labels": (
        LABELS / "labels.json",
        "630671cc690497b3db85443f1d1b25a4c0ee79b949366716c58071cf2e256d75",
    ),
    "lock": (
        LABELS / "arm_lock.json",
        "fd6679e09c72c6af8a99fbce92a0dce5d51db565a42de22c80f9bb8eeda2867e",
    ),
    "receipt": (
        SCORE / "receipt.json",
        "1cf08d1df1797f90bb3de47ea785eb4f0b0a2bec0c8de214667ec9d0a0f57558",
    ),
    "arms": (
        LABELS / "arms.npz",
        "8aca8f66cf39571c9e826178d66738e2d5b986306f260857355417473051d791",
    ),
    "chest": (
        SCORE / "observations.npz",
        "57531b040eb24c8bef751d445fbdd7b09c23fd23cd67420513d6dd8a51a77de2",
    ),
}


def read(name):
    path, pin = PINS[name]
    if not path.is_file():
        raise ValueError(f"{name}: missing input")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == pin, f"{name}: SHA-256 mismatch")
    return data


def table(name):
    rows = list(csv.DictReader(StringIO(read(name).decode("utf-8-sig"))))
    require(
        rows and (name == "windows" or all(r.get("status", STATUS) == STATUS for r in rows)),
        f"{name}: unexpected status",
    )
    return rows


def meta(name):
    return json.loads(read(name).decode("utf-8-sig"))


def unique(rows, *columns):
    idx = {tuple(r[k] for k in columns): r for r in rows}
    require(len(idx) == len(rows), "duplicate key")
    return idx
