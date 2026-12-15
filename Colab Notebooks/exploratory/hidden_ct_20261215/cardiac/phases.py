"""СКТ2.1. Original chamber labels on the same independent whole-heart mask."""
import csv
import hashlib
import json
from pathlib import Path
import platform

import nibabel as nib
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "run"
NB = HERE.parents[2]
PRIVATE = HERE / "private"
STATUS = "exploratory_hypothesis_not_validated"
LABELS = dict(LV="ventricle_left", RV="ventricle_right", LA="atrium_left",
              RA="atrium_right", M="myocardium")
CHAMBERS = tuple(LABELS)[:4]
NOMINAL = (14, 23, 33, 43, 53, 62, 72, 82, 92, 101, 111, 121)
# Fixed local crop; containment is checked before any spatial comparison.
ROI = np.s_[110:400, 110:402, 0:256]
N = np.count_nonzero


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    """The handoff only appears after all rows have passed the checks."""
    PRIVATE.mkdir(exist_ok=True)
    tmp = PRIVATE / (name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in rows:
            require(row.keys() == rows[0].keys(), name)
            w.writerow({k: format(x, ".12g") if isinstance(x, float) else x
                        for k, x in row.items()})
    tmp.replace(HERE / name)


def sources():
    """Only CT inputs. Local paths are locators, not authentication."""
    pinned = {filename: digest for digest, filename in
              (s.split() for s in (RUN / "SHA256SUMS.txt").read_text().splitlines())}
    files = {}

    def add(key, path, expected=None):
        value = sha(path)
        require(key not in files and (not expected or value == expected), key)
        files[key] = dict(path=str(path), sha256=value)
        return path

    for name in ("inputs.json", "coverage.csv", "transitions.csv"):
        add(name, RUN / name, pinned[name])
    pins = js(RUN / "inputs.json")
    loc = js(NB / ".notebook-runs" / RUN.parent.name / "paths.json")
    root = Path(loc["H0"]["path"]).parents[2]
    add("timing", Path(loc["timing"]["path"]), pins["timing"])
    add("conversion", root / "phases/conversion_manifest.json", pins["conversion"])
    for version, m, q, k in (("v1", "automatic_masks", "products", "old"),
                             ("v2", "automatic_masks_v2", "products_v2", "LV")):
        add(version + "_model", root / m / "segmentation_manifest_gpu0_p0_12.json",
            pins["segmentation"] if version == "v2" else None)
        add(version + "_qc", root / q / "qc_manifest.json",
            pins["definitions"] if version == "v2" else None)
        for i in range(len(NOMINAL)):
            phase = f"phase_{i:02d}"
            directory = root / m / phase
            if version == "v2":
                directory /= "heartchambers_highres"
                add(f"H{i}", root / q / phase / "whole_heart.nii.gz", pins[f"H{i}"])
            for label, name in LABELS.items():
                add(f"{version}_{label}{i}", directory / f"heart_{name}.nii.gz",
                    pins[f"{k}{i}"] if label == "LV" else None)
    manifest = PRIVATE / "sources.json"
    if manifest.exists():
        require(js(manifest) == files, "Local source provenance changed")
    else:
        manifest.write_text(json.dumps(files, ensure_ascii=False, indent=2), encoding="utf-8")
    return {k: Path(v["path"]) for k, v in files.items()}


def load_mask(path, reference, phase):
    image = nib.load(path)
    require(image.shape == tuple(phase["shape"]) == (512, 512, 256), "Grid")
    for affine in (image.affine, image.get_sform(), image.get_qform()):
        np.testing.assert_allclose(affine, reference, atol=1e-5, rtol=0)
    require(phase["affine_coordinate_system"] == "NIfTI RAS+", "Orientation")
    np.testing.assert_allclose(nib.affines.voxel_sizes(image.affine),
                               phase["voxel_spacing_mm"], rtol=0, atol=1e-7)
    a = np.asarray(image.dataobj)
    require(a.dtype.kind in "biu" and a.min() == 0 and a.max() == 1, "Binary mask")
    b = a[ROI].astype(bool)
    require(N(b) == N(a) and not any(b.take([0, -1], axis=j).any() for j in (0, 1)),
            "Crop truncation")
    return b


def balance(masks, voxel_ml):
    h, m = masks["H"], masks["M"]
    mult = sum((masks[k].astype(np.uint8) for k in CHAMBERS))
    blood = mult > 0
    uncovered = h & ~(blood | m)
    x = dict(masks, B=blood)
    counts = {k: N(a) for k, a in x.items()}
    for k in (*CHAMBERS, "M", "B"):
        counts[k + "_in"] = N(x[k] & h)
        counts[k + "_out"] = counts[k] - counts[k + "_in"]
    counts.update(residual=N(uncovered), H_minus_B=counts["H"] - counts["B_in"],
                  chambers_overlap=N(mult > 1),
                  chambers_excess=sum(counts[k] for k in CHAMBERS) - counts["B"],
                  BM_overlap=N(m & blood), BM_overlap_in=N(h & m & blood))
    require(counts["H"] == counts["B_in"] + counts["M_in"] - counts["BM_overlap_in"]
            + counts["residual"], "Partition")
    return {k + "_ml": v * voxel_ml for k, v in counts.items()}


def timeline(files):
    phases = js(files["conversion"])["phases"]
    timing = read(files["timing"])
    coverage = read(RUN / "coverage.csv")
    require(len(phases) == len(coverage) == len(NOMINAL), "Phase count")
    result = []
    for i, nominal in enumerate(NOMINAL):
        ph, ref = phases[i], coverage[i]
        rr, pct = divmod(nominal, 100)
        rr += 1
        require(ph["phase_id"] == f"phase_{i:02d}" and
                ph["dicom_phase_keyword"] == "NominalPercentageOfCardiacPhase"
                and float(ph["dicom_phase_value"]) == nominal, "Conversion")
        require((int(ref["rr"]), int(ref["pct"])) == (rr, pct), "R–R")
        (t,) = [t for t in timing if t["phase_id"] == ph["phase_id"]
                and float(t["rr_percent"]) == nominal
                and abs(float(t["rr_interval_ms"]) - float(ref["rr_ms"])) < 1e-5]
        dur = float(t["rr_interval_ms"])
        resolution = float(t["temporal_resolution_ms"])
        ms = float(t["time_after_cycle_r_ms"])
        require(int(t["cycle_index"]) + 1 == rr and float(t["phase_percent_within_cycle"])
                == pct, "Phase in R–R")
        np.testing.assert_allclose([ms, resolution, dur], [dur * pct / 100,
            float(ref["resolution_ms"]), 1000*(float(t["rpeak_end_s"])-float(t["rpeak_start_s"]))],
            atol=1e-5, rtol=0)
        if result:
            require(t["subject"] == result[0][2]["subject"], "Identity")
        result.append((dict(rr=rr, pct=pct, t_ms=ms, rr_ms=dur, resolution_ms=resolution),
                       ph, t))
    return result


def compare_prior(rows):
    for ref in read(RUN / "transitions.csv"):
        for version in ("v1", "v2"):
            a, b = [next(x for x in rows if x["version"] == version
                         and x["rr"] == int(ref["rr"]) and x["pct"] == int(ref[tag]))
                    for tag in ("start", "stop")]
            np.testing.assert_allclose(
                [b["LV_ml"]-a["LV_ml"], b["H_ml"]-a["H_ml"]],
                [float(ref["LV_ml" if version == "v2" else "alternate_LV_ml"]),
                 float(ref["external_ml"])], atol=1e-8, rtol=0)


def main():
    PRIVATE.mkdir(exist_ok=True)
    files = sources()
    times = timeline(files)
    models = {v: js(files[v + "_model"]) for v in ("v1", "v2")}
    qc = {v: js(files[v + "_qc"]) for v in models}
    affine = nib.load(files["H0"]).affine
    voxel_ml = abs(np.linalg.det(affine[:3, :3])) / 1000
    rows = []
    for i, (stamp, phase, t) in enumerate(times):
        h = load_mask(files[f"H{i}"], affine, phase)
        for v, model in models.items():
            run = model["runs"][i]
            q = qc[v]["phases"][i]
            require(run["phase_id"] == q["phase_id"] == phase["phase_id"], "Stage order")
            masks = {k: load_mask(files[f"{v}_{k}{i}"], affine, phase) for k in LABELS}
            masks["H"] = h
            b = balance(masks, voxel_ml)
            if v == "v2":
                for k, name in dict(H="whole_heart", **LABELS).items():
                    col = ("heart_" + name if k != "H" else name) + "_ml"
                    if k != "M":
                        np.testing.assert_allclose(b[k + "_ml"], float(t[col]), atol=1e-7, rtol=0)
            for key, name in (("B", "blood_pool"), ("M", "myocardium")):
                b[key + "_minus_product_ml"] = b[key + "_ml"] - q["products"][name][
                    "metrics"]["voxel_count"] * voxel_ml
            rows.append(dict(version=v, **stamp, **b, H_version="v2",
                             backend_version=model["backend_version"],
                             labels_status=model["status"], labels_run=run["status"],
                             H_status=qc["v2"]["status"], status=STATUS))
        print("checked", stamp["rr"], stamp["pct"], flush=True)
    compare_prior(rows)
    write("phases.csv", rows)
    print(platform.python_version(), np.__version__, scipy.__version__, nib.__version__,
          len(files), "sources", sha(HERE / "phases.csv"))


if __name__ == "__main__":
    main()
