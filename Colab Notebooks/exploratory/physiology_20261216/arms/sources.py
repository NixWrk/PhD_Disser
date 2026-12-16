"""Read completed inputs only. No imports from calculation or queue modules."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
ES = EXP / "electrode_search_20261215"
ARM = ES / "arm_series"
EL = ARM / "electric"
III = EL / "private/runs/b811bed3d7a3c024d6b0cb9e490fb55dd83bcfd5c83e420720426171cdad2fd8"
I = ES / "series/private/runs/33a951b3ebe19fbf22df80770667cddccecdfbc709595c185d6eeca083b997bc"
tracked = {}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path, binary=False):
    data = path.read_bytes()
    return hashlib.sha256(data if binary else data.replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_bytes())


def source(path, alias, expected=None, binary=False):
    key = digest(path, binary)
    check(not expected or key == expected, "Source mismatch " + alias)
    check(tracked.setdefault(alias, key) == key, "Source collision " + alias)
    return path


def save(name, table):
    check(Path(name).name == name and name.endswith(".csv") and table, "table")
    def fmt(x):
        return f"{x:.11g}" if isinstance(x, float) else x
    with (HERE/name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        for row in table:
            check(row.keys() == table[0].keys(), "columns")
            writer.writerow({k:fmt(x) for k,x in row.items()})
