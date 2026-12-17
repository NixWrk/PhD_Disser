"""VII. Чтение первичных масок и сверка с сериями 21, СКТ2, VI. Только КТ."""
# ruff: noqa: E402
import os
import sys
import hashlib
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
PRIVATE = HERE / "private"
SIZE = HERE.parent / "size"
EXP = HERE.parents[2]
NB = EXP.parent
CARD = EXP / "hidden_ct_20261215/cardiac"
VOL = EXP / "study_20261216/volunteers"
sys.path[:0] = [str(SIZE), str(CARD), str(VOL)]
import audit_ct as audit
import common
import motion
import phases as ph
from protocol6 import ANCHORS, STATUS, sha, check, encode, read

for module, file in [(common, VOL / "common.py"), (audit, VOL / "audit_ct.py"),
                     (motion, CARD / "motion.py"), (ph, CARD / "phases.py"),
                     (sys.modules["protocol6"], SIZE / "protocol6.py"),
                     (sys.modules["heart_reduced_geometry"], NB / "cardiac_4d_segmentation/heart_reduced_geometry.py")]:
    check(Path(module.__file__).resolve() == file, "module_origin")

LPS = np.diag([-1., -1., 1., 1.])
VERSIONS = {"v1": ("", "1.5.7", "automatic_segmentation_pending_manual_review"),
            "v2": ("_v2", "2.18.0", "reused_existing_output")}
PRIOR = {
    SIZE / "anchors6.csv": "2d56b4f06a413f44434a50a642be81d8e89649d6f329c7122bf359abbffce874",
    SIZE / "protocol6.py": "fe74c82c3d2456f53b800179fa0d5c8fcddd5727e291b4ce4123b75cf4dcb1cd",
    VOL / "transitions.csv": "3dff2510f002d884fda550e9c24b630c829dd49d14c973e468f4c57694f935e6",
    VOL / "audit_ct.py": "e721acd7da67794cd3607cdd0a40e5f80dc0799913753cc41cdbc68f57f8c3a0",
    VOL / "common.py": "3ed529fce2df52026eb9dc2436cfac6a7390be9d0082e598b76b1db93276cb3e",
    CARD / "phases.py": "5f10bcc5ae9f1e3ab10792d63fee9fe60bf241a7bb1e9c4e649e4983f1c532d8",
    CARD / "phases.csv": "4a30e75b93bb3c6764ba80e9e6e573ee8311788dd051c8f237a0ec0c600b958b",
    CARD / "motion.py": "e4c572b200754c2bc676074524be1a2c3501650cb3a6e0dfaa5eae6cf7a04f3c",
    CARD / "motion.csv": "267bfa638f97d5b426a3003c074f5d52f2fe7085e63f16152c6db82164d73995",
    CARD / "shape.csv": "6b9e51cd0c21a63a079f476290982ef3119a5782cee78dad0f1b87f1c58b5548",
    NB / "cardiac_4d_segmentation/heart_reduced_geometry.py":
        "a9a4417d653011104bce44a35ca89ec5efc0a84b17004d639b6d4d0eb41cfd16"
}


def close(a, b, tol=1e-7):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def verify_prior():
    check(all(sha(p) == h for p, h in PRIOR.items()), "prior_version")
    return {str(p.relative_to(NB).as_posix()): h for p, h in PRIOR.items()}


def angle(matrix):
    close(matrix.T @ matrix, np.eye(3))
    close(np.linalg.det(matrix), 1)
    return float(np.degrees(Rotation.from_matrix(matrix).magnitude()))


def reduced(mask, affine):
    fit = motion.fit_reduced_models(mask, affine)
    e = fit["ellipsoid_volume_scaled"]
    check(not e["orientation_degenerate"], "unresolved_orientation")
    lam = e["eigenvalues_mm2"]
    return dict(H_ml=fit["moments"]["volume_ml"], center=e["center_mm"].tolist(),
                axes=e["axes_matrix"].tolist(), radius=fit["sphere"]["radius_mm"],
                radii=e["semi_axes_mm"].tolist(), gap=float(min(-np.diff(lam)/lam[:-1])))


def local_affine(affine, start):
    matrix = affine.copy()
    matrix[:3, 3] = nib.affines.apply_affine(affine, start)
    return matrix


def load(path, frame, affine):
    image = nib.load(path)
    check(image.shape == tuple(frame["shape"]) == (512, 512, 256)
          and frame["affine_coordinate_system"] == "NIfTI RAS+"
          and image.header.get_xyzt_units()[0] in ("mm", "unknown"), "grid")
    close(nib.affines.voxel_sizes(image.affine), frame["voxel_spacing_mm"])
    for form in (image.get_sform(), image.get_qform(), image.affine):
        close(LPS @ form, affine, 1.e-5)
    raw = np.asanyarray(image.dataobj)
    check(raw.dtype == np.uint8 and raw.max() == 1 and raw.min() == 0, "binary_mask")
    box = motion.box(raw)
    origin = np.array([s.start for s in box])
    return origin, raw[box].astype(bool, order="C")


def mask_data(meta):
    path = Path(meta["mask"])
    check(sha(path) == meta["sha"], "phase_checksum")
    origin, mask = load(path, meta["grid"], np.array(meta["affine"]))
    check(origin.tolist() == meta["origin"] and list(mask.shape) == meta["shape"]
          and int(ph.N(mask)) == meta["voxels"], "crop")
    aff = local_affine(np.array(meta["affine"]), origin)
    return mask, aff


def anchor_info(name, entry):
    row, = [r for r in ph.read(SIZE / "anchors6.csv") if r["anchor"] == name]
    root = SIZE / "private" / name
    index = read(root / "index.json")
    path = root / index["key"] / "geometry.json"
    check(sha(path) == row["geometry_sha256"] == index["sha"], "VI_version")
    data = read(path)
    info = data["info"]
    check(info["anchor"] == name and info["subject"] == name[:2]
          and data["key"] == digest(info) == index["key"] and data["status"] == STATUS, "VI_source")
    zero, = [s for s in data["steps"] if s["step_ml"] == 0]
    check(not zero["reasons"], "VI_refusal")
    path = common.ROOT / entry["FEM_preparation_directory"] / "heart_within_domain.nii.gz"
    check(sha(path) == info["static"]["masks"]["heart"], "static_heart")
    img = nib.load(path)
    raw = np.asarray(img.dataobj)
    check(img.header.get_xyzt_units()[0] == "mm" and raw.min() == 0 and raw.max() == 1, "static_grid")
    center = nib.affines.apply_affine(LPS @ img.affine, ndimage.center_of_mass(raw))
    return dict(center=center.tolist(), phase=info["phase"], transform=zero["transform"],
                static=info["static"]["masks"], zero_ml=zero["target_ml"], sha=index["sha"])


def timeline(root, subject, anchors, sources, sop):
    files = [root / "phases/conversion_manifest.json",
             audit.RR / "cardiac_gating_source_data.csv", audit.RR / "chamber_volumes_by_rr.csv"]
    conv = read(files[0])
    clocks = common.unique(common.read(files[1], {root.name}), lambda r: int(r["cycle_index"]))
    times = common.unique(common.read(files[2], {root.name}), lambda r: r["phase_id"])
    n = sum(map(len, audit.PCT[subject]))
    check(conv["phase_keyword"] == audit.KEYWORD and len(times) == len(conv["phases"]) ==
          conv["phase_count"] == n and set(clocks) == {1, 2}, "time_inventory")
    close(float(clocks[1]["rpeak_end_s"]), float(clocks[2]["rpeak_start_s"]))
    for label, p in zip(("conversion", "gates", "times"), files):
        sources[subject + "_" + label] = sha(p)
        check(all(a["phase"][label] == sha(p) for a in anchors.values()), "time_source")
    i = 0
    for rr, points in enumerate(audit.PCT[subject], 1):
        clock = clocks[rr]
        t0, t1 = (float(clock[k]) for k in ("rpeak_start_s", "rpeak_end_s"))
        duration = (t1 - t0) * 1000
        check(clock["source_series_folder_name"] == conv["source_series_folder_name"], "gate_series")
        close([duration, float(clock["rr_interval_ms"])], audit.LENGTH[subject][rr - 1], 1.e-4)
        for pct in points:
            phase = conv["phases"][i]
            ident = f"phase_{i:02}"
            row = times[ident]
            nominal = 100 * (rr-1) + pct
            ids = phase["source_sop_uid_sha256"]
            check(ident == phase["phase_id"] and phase["dicom_phase_keyword"] == audit.KEYWORD
                  and float(phase["dicom_phase_value"]) == float(row["rr_percent"]) == nominal
                  and int(row["cycle_index"]) + 1 == rr and float(row["phase_percent_within_cycle"]) == pct
                  and len(set(ids)) == len(ids) == phase["slice_count"] == 256
                  and not sop.intersection(ids), "phase_identity")
            sop.update(ids)
            close([float(row[k]) for k in ("rpeak_start_s", "rpeak_end_s", "rr_interval_ms",
                                           "time_after_cycle_r_ms", "temporal_resolution_ms")],
                  [t0, t1, duration, duration * pct/100, 140], 1.e-5)
            yield dict(subject=subject, rr=rr, pct=pct, index=i, t_ms=float(row["time_after_cycle_r_ms"]),
                       rr_ms=float(row["rr_interval_ms"])), phase, row
            i += 1


def label_qc(root, subject, anchors, sources):
    n = sum(map(len, audit.PCT[subject]))
    qc = {}
    for version, (suffix, backend, status) in VERSIONS.items():
        seg = root / ("automatic_masks" + suffix) / f"segmentation_manifest_gpu0_p0_{n}.json"
        q = root / ("products" + suffix) / "qc_manifest.json"
        sources[subject + version + "_seg"] = sha(seg)
        sources[subject + version + "_qc"] = sha(q)
        qc[version] = audit.qc_rows(root, n, suffix, backend)
        check(read(q)["status"] == "automatic_products_pending_manual_review"
              and all(r["status"] == status for r in read(seg)["runs"]), "segmentation_status")
        check(all(("whole_heart" in r["products"]) == (version == "v2")
                  for r in qc[version]), "outer_mask_version")
        if version == "v2":
            check(all(a["phase"]["qc"] == sha(q) for a in anchors.values()), "qc_version")
    return qc


def align(parts):
    low = np.min([x for x, _ in parts.values()], axis=0)
    high = np.max([x + a.shape for x, a in parts.values()], axis=0)
    masks = {}
    for key, (x, a) in parts.items():
        m = np.zeros(high - low, bool)
        m[tuple(slice(i, i+n) for i, n in zip(x-low, a.shape))] = a
        masks[key] = m
    return masks, low


def labels(root, stamp, frame, row, qc, aff, h, record, prior):
    i = stamp["index"]
    parts = {"H": h}
    for v, (suffix, _, _) in VERSIONS.items():
        folder = root / ("automatic_masks" + suffix) / frame["phase_id"]
        if suffix:
            folder /= "heartchambers_highres"
        for label, name in ph.LABELS.items():
            path = folder / ("heart_" + name + ".nii.gz")
            record(v+"_"+label, path)
            parts[v+label] = load(path, frame, aff)
    arrays, low = align(parts)
    del parts
    voxel = abs(np.linalg.det(aff[:3, :3]))/1000
    local = local_affine(aff, low)
    results, oriented, agreement = {}, {}, {}
    for v in VERSIONS:
        masks = {k: arrays[v+k] for k in ph.LABELS}
        masks["H"] = arrays["H"]
        b = ph.balance(masks, voxel)
        q = qc[v][i]
        for k, kind in (("B", "blood_pool"), ("M", "myocardium")):
            close(b[k+"_ml"], q["products"][kind]["metrics"]["voxel_count"]*voxel)
        check(not b["chambers_excess_ml"] and not b["BM_overlap_ml"], "overlap")
        if v == "v2":
            for k in ph.CHAMBERS:
                close(b[k+"_ml"], float(row["heart_" + ph.LABELS[k] + "_ml"]), 1.e-5)
            close(b["B_out_ml"], float(row["blood_outside_whole_heart_ml"]), 1.e-5)
            close(b["H_ml"], float(row["whole_heart_ml"]), 1.e-5)
        if stamp["subject"] == "U1":
            base = prior[v, stamp["rr"], stamp["pct"]]
            for k in b:
                close(b[k], float(base[k]))
        results[v] = b
        arrays[v+"B"] = np.logical_or.reduce([masks[k] for k in ph.CHAMBERS])
        oriented[v] = reduced(arrays[v+"B"], local)
    for k in (*ph.LABELS, "B"):
        a, b = arrays["v1"+k], arrays["v2"+k]
        agreement[k+"_dice"] = 2*ph.N(a & b)/(ph.N(a) + ph.N(b))
        agreement[k+"_diff_ml"] = ph.N(a ^ b)*voxel
    u, w = oriented.values()
    agreement["B_angle_deg"] = angle(motion.frame_rotation(np.array(u["axes"]), np.array(w["axes"])))
    agreement["B_center_mm"] = float(np.linalg.norm(np.subtract(u["center"], w["center"])))
    return results, oriented, agreement


def prepare():
    deps = verify_prior()
    cases = common.registry()
    first = Path(read(NB / ".notebook-runs/hidden_ct_20261215/paths.json")["H0"]["path"]).parents[2]
    roots = {"U1": first, "U2": first.parent / cases["U2"][0]["subject_alias"]}
    check(len(set(roots.values())) == 2 and all(r.resolve().drive == HERE.drive for r in roots.values()),
          "local_series")
    prior = common.unique(ph.read(CARD / "phases.csv"), lambda r: (r["version"], int(r["rr"]), int(r["pct"])))
    old = read(CARD / "private/sources.json")
    sources, frames, anchors, sop = {}, [], {}, set()
    for subject, root in roots.items():
        own = {rr: anchor_info(f"{subject}_R{rr}", cases[subject][0]) for rr in (1, 2)}
        close(own[1]["center"], own[2]["center"])
        anchors.update({f"{subject}_R{k}": v for k, v in own.items()})
        qc = label_qc(root, subject, own, sources)
        aff = LPS @ nib.load(root / "products_v2/phase_00/whole_heart.nii.gz").affine
        for stamp, frame, row in timeline(root, subject, own, sources, sop):
            i, rr = stamp["index"], stamp["rr"]

            def record(key, path):
                value = sha(path)
                if subject == "U1":
                    check(old[key+str(i)]["sha256"] == value, "SKT2_label")
                sources[f"{subject}_{i}_{key}"] = value
                return value

            path = root / "products_v2" / frame["phase_id"] / "whole_heart.nii.gz"
            identity = record("H", path)
            start, mask = load(path, frame, aff)
            local = local_affine(aff, start)
            shape = reduced(mask, local)
            metrics = qc["v2"][i]["products"]["whole_heart"]["metrics"]
            check(ph.N(mask) == metrics["voxel_count"], "H_count")
            close(shape["H_ml"], metrics["volume_ml"], 1.e-5)
            faces = [int(ph.N(np.take(mask, j, axis=k))) if hit else 0
                     for k in range(3) for j, hit in [(0, start[k] == 0),
                                                      (-1, start[k]+mask.shape[k] == frame["shape"][k])]]
            if stamp["pct"] == audit.PCT[subject][rr-1][0]:
                a = own[rr]
                check(a["phase"]["mask"] == identity and ANCHORS[f"{subject}_R{rr}"][:2] ==
                      (i, stamp["pct"]), "VI_phase")
                close(shape["H_ml"], a["zero_ml"])
                crop = [s.start for s in ph.ROI] if subject == "U1" else start
                matrix = local_affine(aff, crop)
                matrix[:3, 3] += np.subtract(a["center"], shape["center"])
                close(matrix, a["transform"])
            b, blood, agreement = labels(root, stamp, frame, row, qc, aff, (start, mask), record, prior)
            # Два разных способа изменить границу без использования соседней фазы.
            eroded = ndimage.binary_erosion(mask)
            trimmed = mask.copy()
            trimmed[:, :, -1] = False
            perturb = {k: reduced(m, local) for k, m in (("erosion", eroded), ("top", trimmed))}
            grid = {k: frame[k] for k in ("shape", "affine_coordinate_system", "voxel_spacing_mm")}
            frames.append(dict(**stamp, **shape, mask=str(path), sha=identity, affine=aff.tolist(),
                               origin=start.tolist(), shape=list(mask.shape), voxels=int(ph.N(mask)),
                               grid=grid, faces=faces, labels=b, blood=blood, agreement=agreement,
                               perturb=perturb))
            print(subject, rr, stamp["pct"], flush=True)
    check(len(frames) == 27 and len(sop) == 27*256 and len(sources) == 311, "input_count")
    data = dict(status=STATUS, frames=frames, anchors=anchors, sources=sources,
                dependencies=deps, input_digest=digest(sources), reader=sha(__file__))
    PRIVATE.mkdir(exist_ok=True)
    target = PRIVATE / "frames.json"
    if target.exists():
        check(read(target)["sources"] == sources, "primary_inputs_changed")
    target.write_bytes(encode(data))
    check(read(target) == data, "readback")
    print("CT", data["input_digest"], flush=True)


if __name__ == "__main__":
    prepare()
