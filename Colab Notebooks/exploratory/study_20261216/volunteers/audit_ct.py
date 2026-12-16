"""Inventory of the three static models and the measured CT series only."""
from dataclasses import dataclass
from math import isclose, prod
from pathlib import Path
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import nibabel as nib
import numpy as np
from common import HIDDEN, NB, ROOT, js, read, require, sha, unique

RR = NB / "cardiac_4d_segmentation/heart_rr_analysis"
PCT = {"U1": ((14, 23, 33, 43, 53, 62, 72, 82, 92), (1, 11, 21)),
       "U2": ((23, 33, 43, 53, 63, 73, 83, 93), (3, 13, 23, 34, 44, 54, 64))}
LENGTH = {"U1": (822, 787), "U2": (491, 1159)}
LV = "heart_ventricle_left.nii.gz"
KEYWORD = "NominalPercentageOfCardiacPhase"
LABELS = ("atrium_left", "atrium_right", "ventricle_left", "ventricle_right", "myocardium")


@dataclass(frozen=True)
class Frame:
    subject: str
    rr: int
    pct: int
    t: float
    h: float
    lv: float
    old: float
    edge_h: bool
    edge_lv: bool
    outside: float
    uncovered: float


def near(x, y, tol=1e-5):
    return isclose(float(x), float(y), abs_tol=tol, rel_tol=0)


def static(entry, subject):
    source = ROOT / entry["source_passport"]
    require(sha(source) == entry["source_passport_sha256"], "static passport")
    passport = js(source)
    pipeline = js(ROOT / entry["FEM_preparation_directory"] / "pipeline.local.json")
    require(passport["subject_alias"] == entry["subject_alias"] and
            passport["segmentation_version"] == "2.18.0" and
            pipeline["segmentation_complete"] and pipeline["geometry_and_shape_QC_passed"] and
            not passport["independent_anatomical_validation"], "static scope")
    ct = [Path(k) for k, v in pipeline["sources"].items() if v == passport["ct_sha256"]]
    require(len(ct) == 1 and sha(ct[0]) == passport["ct_sha256"], "static CT digest")
    shape = nib.load(ct[0]).shape
    require(shape == (512, 512, {"U1": 241, "U2": 280, "U3": 265}[subject]), "static volume shape")
    require(set(entry["files"]) == {k + ".stl" for k in ("body", "lung", "heart", "bone", "fat")},
            "static tissue list")
    for name, info in entry["files"].items():
        path = ROOT / entry["directory"] / name
        require(path.stat().st_size == info["bytes"] and sha(path) == info["sha256"],
                "static model digest")
    return len(entry["files"]), shape[2]


def single(data):
    require(len(data["series"]) == 1, "scope of single CT changed")
    series = data["series"][0]
    attrs = unique(series["phase_candidates"], lambda r: r["keyword"])
    n = series["instances"]
    require(series["modality"] == "CT" and n == data["parsed_objects"] ==
            series["unique_slice_positions_0_001mm"] == 265 and
            all(attrs[k]["missing_instances"] == n for k in
                (KEYWORD, "TemporalPositionIdentifier", "TriggerTime")) and
            not any(x["usable_complete_partition"] for x in attrs.values()) and
            attrs["AcquisitionNumber"]["group_count"] == 1 and
            data["dicm_signatures"] == n + len(data["rejected_candidates"]),
            "single series needs review")
    return n, len(data["rejected_candidates"])


def mask(path, phase, affine):
    image = nib.load(path)
    require(image.shape == tuple(phase["shape"]) == (512, 512, 256)
            and image.get_data_dtype() == np.uint8 and phase["affine_coordinate_system"] == "NIfTI RAS+"
            and np.allclose(image.header.get_zooms(), phase["voxel_spacing_mm"], rtol=0, atol=1e-7)
            and (affine is None or np.allclose(image.affine, affine, rtol=0, atol=1e-6)),
            "mask grid")
    data = np.asanyarray(image.dataobj)
    require(data.dtype == np.uint8 and data.max() == 1, "empty or nonbinary mask")
    edge = any(v.any() for i in range(3) for v in (data.swapaxes(0, i)[0], data.swapaxes(0, i)[-1]))
    return np.count_nonzero(data) * prod(map(float, image.header.get_zooms())) / 1000, edge, image.affine


def qc_rows(folder, n, suffix, version):
    seg = folder / ("automatic_masks" + suffix)
    report = js(seg / f"segmentation_manifest_gpu0_p0_{n}.json")
    qc = js(folder / ("products" + suffix) / "qc_manifest.json")
    ids = [f"phase_{i:02}" for i in range(n)]
    require(report["backend_version"] == version and
            report["status"] == "automatic_segmentation_pending_manual_review" and
            [r["phase_id"] for r in report["runs"]] == ids and
            [r["phase_id"] for r in qc["phases"]] == ids and
            all(r["qc_status"] == "pending_manual_review" for r in qc["phases"]), "mask provenance")
    for ident in ids:
        base = seg / ident
        if suffix:
            base /= "heartchambers_highres"
        require(all((base / f"heart_{k}.nii.gz").stat().st_size > 0 for k in LABELS),
                "missing chamber or myocardium")
    return qc["phases"]


def measure(folder, participant, meta, gates, timing, pins, prior, sources):
    conv = js(folder / "phases/conversion_manifest.json")
    n = sum(map(len, PCT[participant]))
    require(conv["phase_keyword"] == KEYWORD and n == len(timing) == len(conv["phases"]) ==
            conv["phase_count"] and conv["source_series_folder_name"] == meta["source_series_folder_name"]
            and near(float(meta["ge_temporal_resolution_s"]) * 1000, 140)
            and int(meta["dicom_files_read"]) == 256 * n, "4D inventory")
    old = qc_rows(folder, n, "", "1.5.7")
    new = qc_rows(folder, n, "_v2", "2.18.0")
    result, affine = [], None
    require(set(gates) == {1, 2} and near(gates[1]["rpeak_end_s"], gates[2]["rpeak_start_s"]),
            "R timestamps")
    for j, points in enumerate(PCT[participant]):
        gate = gates[j + 1]
        duration = (float(gate["rpeak_end_s"]) - float(gate["rpeak_start_s"])) * 1000
        require(near(duration, gate["rr_interval_ms"]) and near(duration, LENGTH[participant][j], 0.0001)
                and gate["source_series_folder_name"] == conv["source_series_folder_name"], "R-R")
        for pct in points:
            i = len(result)
            ident = f"phase_{i:02}"
            row, phase = timing[ident], conv["phases"][i]
            nominal = 100 * j + pct
            require(phase["phase_id"] == ident and phase["dicom_phase_keyword"] == KEYWORD
                    and float(phase["dicom_phase_value"]) == float(row["rr_percent"]) == nominal
                    and int(row["cycle_index"]) == j and float(row["phase_percent_within_cycle"]) == pct
                    and near(row["rr_interval_ms"], duration) and near(row["temporal_resolution_ms"], 140)
                    and near(row["time_after_cycle_r_ms"], duration * pct / 100)
                    and near(row["rpeak_start_s"], gate["rpeak_start_s"])
                    and near(row["rpeak_end_s"], gate["rpeak_end_s"]), "phase or time mismatch")
            ids = set(phase["source_sop_uid_sha256"])
            require(len(ids) == len(phase["source_sop_uid_sha256"]) == phase["slice_count"] == 256
                    and not ids.intersection(sources) and phase["nifti"] == ident + ".nii.gz"
                    and (folder / "phases" / phase["nifti"]).stat().st_size > 0, "source partition")
            sources.update(ids)
            hp = folder / "products_v2" / ident / "whole_heart.nii.gz"
            lp = folder / "automatic_masks_v2" / ident / "heartchambers_highres" / LV
            op = folder / "automatic_masks" / ident / LV
            if participant == "U1":
                for tag, path in (("H", hp), ("LV", lp), ("old", op)):
                    require(sha(path) == pins[tag + str(i)], "U1 mask identity")
            h, edge_h, affine = mask(hp, phase, affine)
            lv, edge_new, _ = mask(lp, phase, affine)
            lv1, edge_old, _ = mask(op, phase, affine)
            products = new[i]["products"]
            outside = float(row["blood_outside_whole_heart_ml"])
            covered = float(new[i]["cross_model_qc"]["whole_heart_covered_by_blood_plus_myocardium_fraction"])
            b = products["blood_pool"]["metrics"]["volume_ml"]
            require(near(h, row["whole_heart_ml"]) and near(lv, row["heart_ventricle_left_ml"])
                    and near(h, products["whole_heart"]["metrics"]["volume_ml"])
                    and near(h - float(row["heart_minus_blood_ml"]) + outside, b)
                    and near(sum(float(row["heart_" + k + "_ml"]) for k in LABELS[:4]), b)
                    and old[i]["products"]["blood_pool"]["metrics"]["volume_ml"] > 0
                    and 0 <= covered <= 1 and 0 <= outside <= b, "mask volume mismatch")
            if participant == "U1":
                for version, v in (("v1", lv1), ("v2", lv)):
                    base = prior[version, j + 1, pct]
                    require(near(v, base["LV_ml"]) and near(h, base["H_ml"]), "U1 published volumes")
            result.append(Frame(participant, j + 1, pct, float(row["time_after_cycle_r_ms"]),
                                h, lv, lv1, edge_h, edge_new or edge_old, outside, h * (1 - covered)))
    return result


def collect(cases):
    pins = js(HIDDEN / "run/inputs.json")
    loc = js(NB / ".notebook-runs" / HIDDEN.name / "paths.json")
    first = Path(loc["H0"]["path"]).parents[2]
    chamber = RR / "chamber_volumes_by_rr.csv"
    require(sha(chamber) == pins["timing"] and sha(first / "phases/conversion_manifest.json") ==
            pins["conversion"], "U1 reference")
    # The historical U1 label differs from the static registry. Use the verified CT source.
    folders = {"U1": first, **{k: first.parent / cases[k][0]["subject_alias"] for k in ("U2", "U3")}}
    scope = {x.name for x in folders.values()}
    require(len(scope) == 3, "case overlap")
    metadata = unique(read(RR / "cardiac_dicom_metadata_by_subject.csv", scope), lambda r: r["subject"])
    clocks = read(RR / "cardiac_gating_source_data.csv", scope)
    phases = read(chamber, scope)
    expected = {folders[k].name for k in PCT}
    require(set(metadata) == {r["subject"] for r in phases} == {r["subject"] for r in clocks} == expected,
            "dynamic cohort changed")
    prior = unique(read(HIDDEN / "cardiac/phases.csv"),
                   lambda r: (r["version"], int(r["rr"]), int(r["pct"])))
    sources, groups, roster = set(), [], []
    for u in sorted(cases):
        entry, version = cases[u]
        count, slices = static(entry, u)
        folder = folders[u]
        n_static, rejected = "", ""
        frames = []
        if u == "U3":
            require(not (folder / "phases/conversion_manifest.json").exists(), "review additional 4D")
            n_static, rejected = single(js(folder / "spj_embedded_dicom_inventory.json"))
        else:
            gate = unique([r for r in clocks if r["subject"] == folder.name], lambda r: int(r["cycle_index"]))
            timing = unique([r for r in phases if r["subject"] == folder.name], lambda r: r["phase_id"])
            frames = measure(folder, u, metadata[folder.name], gate, timing, pins, prior, sources)
            groups.extend([r for r in frames if r.rr == j] for j in (1, 2))
        # The two final fields are protocol-level classifications for this frozen cohort.
        roster.append(dict(subject=u, static_version=version, static_slices=slices,
                           static_ct_sha_ok=1, stl_sha_ok=count,
                           single_series_positions=n_static, rejected_signatures=rejected,
                           dynamic_frames=len(frames), dynamic_instances=256 * len(frames),
                           paired_mask_versions=len(frames), rr_segments=len(PCT.get(u, ())),
                           confirmed_ED_ES_pairs=0, confirmed_CT_signal_sync=0))
    return roster, groups
