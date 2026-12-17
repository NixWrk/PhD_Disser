"""СКТ3.1. Идентификаторы и проверка целостности. Чтение без запуска решателя."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2]
ROOT = EXP.parents[1]
PRIVATE = HERE / "private"
CT = EXP / "hidden_ct_20261215"
II = "19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36"
STEPS = (0, -3, 3, -6, 6, -12, 12, -24, 24)
POLICIES = ("soft", "nearest")
POINTS = (1024, 4096)
# Порядковый номер кадра, процент внутри R–R, длительность в мс.
ANCHORS = {"U1_R1": (0, 14, 822), "U1_R2": (9, 1, 787),
           "U2_R1": (0, 23, 491), "U2_R2": (8, 3, 1159),
           "U3_static": (None, None, None)}
STATUS = "exploratory_hypothesis_not_validated"
CORE = ROOT / "MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m"
CORE_SHA = "3ec838f002014fd8f813d40c4ddeaec85f724c391d08354d1ba36b01c47d43b4"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def pinned(path, expected):
    check(sha(path) == expected, "sha_mismatch:" + Path(path).name)
    return read(path)


def geom_version():
    return {f: sha(HERE / f) for f in ("protocol6.py", "inputs6.py", "geometry6.py")}
