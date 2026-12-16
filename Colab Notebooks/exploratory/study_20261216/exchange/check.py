"""Reproduce the de-identified tables. Default mode verifies, never rewrites."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
import os
import sys

import ct
from exchange import require
from inputs import HERE, PINS, STATUS

CT_KEYS = ("phases", "changes", "fractions", "boundary")


def fmt(v):
    if isinstance(v, float):
        require(isfinite(v), "invalid output")
        return f"{v:.9f}"
    return v


def encode(rows):
    out = StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        require(r.keys() == rows[0].keys(), "missing field")
        writer.writerow({k: fmt(v) for k, v in r.items()})
    return out.getvalue().encode("utf-8")


def generate(ct_only=False):
    data = ct.analyse()
    if not ct_only:
        from curves import factors, measurements

        data["factors"] = factors()
        data["curves"] = measurements({r["setup"]: r for r in data["factors"]})
    return data


def package(data, ct_only=False):
    files = {k + ".csv": encode(r) for k, r in data.items()}
    keys = CT_KEYS if ct_only else tuple(PINS)
    code = ["check.py", "exchange.py", "ct.py", "inputs.py"] + ([] if ct_only else ["curves.py"])
    manifest = dict(
        stage="СКТ2.3б",
        date="2026-12-16",
        status=STATUS,
        inputs={k: PINS[k][1] for k in keys},
        programs={k: sha256((HERE / k).read_bytes()).hexdigest() for k in code},
        outputs={k: sha256(v).hexdigest() for k, v in files.items()},
        rows={k: len(v) for k, v in data.items()},
    )
    if not ct_only:
        files["manifest.json"] = (
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode()
    return files


def main():
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ct-only", action="store_true", help="Verify public CT tables only")
    mode.add_argument("--write", action="store_true", help="Regenerate all aggregate tables")
    args = parser.parse_args()
    try:
        data = generate(args.ct_only)
        files = package(data, args.ct_only)
        if args.write:
            # Write only after checking every input and computing every table.
            for name, blob in files.items():
                (HERE / name).write_bytes(blob)
        for name, blob in files.items():
            require((HERE / name).read_bytes() == blob, name + ": output mismatch")
    except (ValueError, KeyError, OSError, ArithmeticError, IndexError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        print(json.dumps({"ok": False, "reason": reason}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(
        json.dumps(
            dict(
                ok=True,
                scope="ct" if args.ct_only else "full",
                rows={k: len(v) for k, v in data.items()},
            )
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
