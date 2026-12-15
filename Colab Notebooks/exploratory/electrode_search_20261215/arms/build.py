"""Build sealed local geometry and deidentified tables. Run with python -B."""
import argparse
import csv
import importlib.metadata
import json
import platform
from collections import defaultdict

import numpy as np

from sources import HERE, OUTPUT, STATUS, load, sha, stage
from sections import geometry, sections
from evaluate import calculate, SCALE


def tables(rows, folder):
    def value(x):
        return f"{x:.9f}" if isinstance(x, (float, np.floating)) else x

    for name, records in rows.items():
        with (folder/(name+".csv")).open("x", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, list(records[0])+["status"], lineterminator="\n")
            writer.writeheader()
            for row in records:
                writer.writerow(dict({k: value(v) for k, v in row.items()}, status=STATUS))


def run(tag, figures=True):
    stage()
    if not tag.isalnum():
        raise ValueError("use a new alphanumeric tag")
    out = OUTPUT/tag
    out.mkdir(parents=True, exist_ok=False)
    summary = out/"tables"
    summary.mkdir()
    info = dict(status=STATUS, python=platform.python_version(), plan="1ec3a9d",
                electric_solutions=0, scale=SCALE, inputs={}, versions={
                    k: importlib.metadata.version(k) for k in
                    ("numpy", "scipy", "nibabel", "pyvista", "trimesh", "Pillow", "plotly", "vtk")})
    scripts = [*(HERE/f for f in ("build.py", "sections.py", "sources.py", "evaluate.py",
                                  "scenarios.py", "figures.py")), *(HERE.parent/"geometry"/f for f in
                ("landmarks.py", "prepare_view.py", "arm_materials.py", "arm_materials.csv"))]
    info["scripts"] = {str(f.relative_to(HERE.parent)): sha(f) for f in scripts}
    rows = defaultdict(list)
    for code in ("U1", "U2"):
        d = load(code)
        rows["masks"].append(geometry(d))
        info["inputs"][code] = dict(files=d.inventory, breath=d.breath, segmentation=d.seg)
        print(code, "CT verified", flush=True)
        for a in d.arms:
            rows["sections"].extend(sections(d, a))
            folder = out/code/a.side
            folder.mkdir(parents=True)
            calculate(d, a, folder, rows)
            print(code, a.side, "geometry verified", flush=True)
        if figures:
            from figures import sheet
            sheet(d, out/code)
        del d
    tables(rows, summary)
    info["products"] = {str(f.relative_to(out)): sha(f) for f in out.rglob("*") if f.is_file()}
    (out/"manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ok", {k: len(v) for k, v in rows.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--no-figures", action="store_true")
    args = cli.parse_args()
    run(args.tag, not args.no_figures)
