"""Read the pinned round 2 inputs without changing the research packages."""
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent / "round2"
PRIVATE = HERE.parents[2] / ".notebook-runs" / HERE.parent.name / "round2"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def verify(*tasks):
    index = {x["task"]: x for x in rows(R / "versions.csv")}
    for k in tasks:
        for folder, prefix in [(R / k, ""), (PRIVATE / k, "private_")]:
            if k == "H5" and prefix:
                folder = folder / "private"
            manifest = folder / "SHA256SUMS.txt"
            require(sha(manifest) == index[k][prefix+"manifest_sha256"], k+" version")
            entries = manifest.read_text(encoding="utf-8-sig").splitlines()
            require(len(entries) == int(index[k][prefix+"files"]), k+" size")
            for line in entries:
                h, f = line.split("  ", 1)
                require((folder/f).resolve().is_relative_to(folder.resolve()), "path")
                require(sha(folder/f) == h, k+" hash "+f)


def save(name, table, write):
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            require(np.isfinite(x), "nonfinite")
            return format(x, ".10g")
        return x
    buf = io.StringIO(newline="")
    out = csv.DictWriter(buf, list(table[0]), lineterminator="\n")
    out.writeheader()
    for row in table:
        require(row.keys() == table[0].keys(), "columns")
        out.writerow({k:fmt(v) for k,v in row.items()})
    dest = HERE / name
    if write and not dest.exists():
        with dest.open("x", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
    require(dest.read_text(encoding="utf-8") == buf.getvalue(), "output mismatch "+name)
    print(name, len(table), sha(dest))
