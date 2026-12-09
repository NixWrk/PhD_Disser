"""Recount the disjoint CT labels and check the hypothesized variable cardiac resistivity.

Run after ct_reference.py and forward_residual.py with --derived pointing to the
participant's directory of phase volumes and products_v2 masks. No phase label
from the holdout is used to infer a tissue parameter.
"""
import argparse
import hashlib
import io
import math
from pathlib import Path

import nibabel as nib
from nibabel.openers import DeterministicGzipFile, ImageOpener
import numpy as np

from ct_reference import mask
from heart_mixture import cardiac_fractions, mixture_rho
from phase_direction import BASE, HERE, phase, write_table


RHO_BLOOD, RHO_OTHER = 1.35, 4.0
LAWS = ("parallel", "series")
QC_SHA = "0a7026e23233aadd753536d9cc5599162c991a369836851ba3779081735a3bce"


def recover_blood(derived, pid, whole, affine, shape, expected_hash):
    """Reassemble the exact archived product from its saved set difference and exterior."""
    split = derived/"heart_minus_blood"/pid
    remainder, _ = mask(split/"heart_minus_blood.nii.gz", affine, shape)
    exterior, _ = mask(split/"blood_outside_whole_heart.nii.gz", affine, shape)
    if np.any(remainder & ~whole) or np.any(exterior & whole):
        raise ValueError(f"{pid}: complementary labels are inconsistent")
    blood = (whole & ~remainder) | exterior
    source = nib.load(derived/"automatic_masks_v2"/pid/"total_heart/heart.nii.gz")
    np.testing.assert_allclose(source.affine, affine, rtol=0, atol=1e-5)
    original = nib.Nifti1Image(blood.astype(np.uint8), source.affine, source.header)
    original.set_data_dtype(np.uint8)
    with io.BytesIO() as data:
        with DeterministicGzipFile(fileobj=data, mode="wb", compresslevel=ImageOpener.default_compresslevel) as gz:
            original.to_file_map({"image":nib.FileHolder(fileobj=gz)})
        if hashlib.sha256(data.getvalue()).hexdigest() != expected_hash:
            raise ValueError(f"{pid}: recovered NIfTI bytes differ from the original manifest")
    return blood


def read_composition(derived):
    qc_path = derived / "products_v2/qc_manifest.json"
    if phase.digest(qc_path) != QC_SHA:
        raise ValueError("The segmentation QC manifest differs from the verified study version")
    qc = {r["phase_id"]: r for r in phase.read_json(qc_path)["phases"]}
    first, second = phase.load_ct()
    geometry, properties = [], []
    for frame in [*first, *second]:
        pid = frame["phase_id"]
        provenance = frame["provenance"]
        whole_source = provenance["whole_heart"]
        affine = np.array(whole_source["source_affine_ras_mm"])
        shape = tuple(whole_source["source_shape"])
        voxel_ml = abs(np.linalg.det(affine[:3, :3])) / 1000
        arrays, hashes = {}, {}
        blood_source = "archived_product"
        for label in ("whole_heart", "blood_pool", "myocardium", "LV"):
            path = (derived / "products_v2" / pid / f"{label}.nii.gz" if label == "myocardium"
                    else derived.joinpath(*Path(provenance[label]["mask_relative_path"]).parts[1:]))
            digest = phase.digest(path)
            if label == "blood_pool":
                blood_disk_hash = digest
            if label != "myocardium" and digest != provenance[label]["mask_sha256"]:
                if label != "blood_pool":
                    raise ValueError(f"{pid}/{label} does not match the CT source")
                digest = provenance[label]["mask_sha256"]
                arrays[label] = recover_blood(derived, pid, arrays["whole_heart"], affine, shape, digest)
                blood_source = "recovered_in_memory_exact_original_sha256"
            else:
                arrays[label], _ = mask(path, affine, shape)
            hashes[label] = digest
            expected = (provenance[label]["voxel_count"] if label == "LV"
                        else qc[pid]["products"][label]["metrics"]["voxel_count"])
            if int(arrays[label].sum()) != expected:
                raise ValueError(f"Voxel count mismatch for {pid}/{label}")
        whole, blood, myo, lv = (arrays[k] for k in ("whole_heart", "blood_pool", "myocardium", "LV"))
        if np.any(blood & myo):
            raise ValueError(f"Duplicate blood and myocardium labels in {pid}")
        h = int(whole.sum()) * voxel_ml
        b = int((whole & blood).sum()) * voxel_ml
        m = int((whole & myo).sum()) * voxel_ml
        u = int((whole & ~(blood | myo)).sum()) * voxel_ml
        left = int((whole & blood & lv).sum()) * voxel_ml
        comparison = qc[pid]["cross_model_qc"]
        np.testing.assert_allclose([b + m + u, h, (b + m) / h, b / (blood.sum()*voxel_ml),
                                    m / (myo.sum()*voxel_ml), lv.sum()*voxel_ml],
                                   [h, frame["whole_heart_volume_mL"],
                                    comparison["whole_heart_covered_by_blood_plus_myocardium_fraction"],
                                    comparison["blood_pool_inside_whole_heart_fraction"],
                                    comparison["myocardium_inside_whole_heart_fraction"], frame["LV_volume_mL"]],
                                   atol=1e-8, rtol=0)
        if not geometry:
            anchor_m = m
        fractions = cardiac_fractions(b, m, h, anchor_m)
        key = dict(phase_id=pid, rr=int(frame["cycle_index"])+1, pct=int(frame["phase_percent"]))
        geometry.append(dict(**key, whole_ml=h, blood_in_heart_ml=b, myocardium_label_in_heart_ml=m,
                             unclassified_ml=u, unclassified_pct=100*u/h, lv_in_blood_in_heart_ml=left,
                             lv_fraction_of_blood=left/b, blood_over_labelled_myocardium=b/m,
                             blood_source=blood_source, blood_disk_sha256=blood_disk_hash,
                             **fractions, **{k+"_sha256":v for k,v in hashes.items()}))
        for definition, fraction in fractions.items():
            for law in LAWS:
                rho = mixture_rho(fraction, RHO_BLOOD, RHO_OTHER, law)
                properties.append(dict(**key, definition=definition, law=law, fraction=fraction,
                                       rho_blood_ohm_m=RHO_BLOOD, rho_other_ohm_m=RHO_OTHER,
                                       scenario_rho_ohm_m=rho))
    return geometry, properties


def electrical_test(properties):
    """Linearize in log-resistivity at the reference; keep the prior nonlinear volume curve."""
    data = {(r["pct"], r["definition"], r["law"]): r for r in properties}
    definitions = sorted({r["definition"] for r in properties})
    jacobian = {(r["set_id"], r["lead"]): float(r["j_heart_ohm"])
                for r in phase.table(BASE/"lead_weights.csv") if r["geometry"] == "STL"}
    states = {r["set_id"]: r for r in phase.table(BASE/"matched_sensitivity.csv")}
    outcomes = []
    for row in phase.table(HERE/"forward_residuals.csv"):
        start, end = int(row["from_pct"]), int(row["to_pct"])
        state = row["set_id"]
        for channel, lead in (("arm","arm"), ("posterior","rear_100")):
            baseline = row[channel+"_predicted_mohm"]
            if baseline == "NA":
                continue  # Volume at an endpoint is outside the original forward curve.
            obs = float(row[channel+"_observed_mohm"])
            for definition in definitions:
                for law in LAWS:
                    a = data[start, definition, law]
                    b = data[end, definition, law]
                    delta_log = math.log(b["scenario_rho_ohm_m"] / a["scenario_rho_ohm_m"])
                    contribution = 1000*jacobian[state, lead]*delta_log
                    combined = float(baseline) + contribution
                    outcomes.append(dict(set_id=state, lead=lead, from_pct=start, to_pct=end,
                                         definition=definition, law=law, ct_fraction_change=b["fraction"]-a["fraction"],
                                         delta_logrho=delta_log, reference_heart_rho_ohm_m=states[state]["rho_heart_ohm_m"],
                                         volume_only_mohm=float(baseline), composition_term_mohm=contribution,
                                         combined_prediction_mohm=combined, observed_mohm=obs,
                                         observed_minus_prediction_mohm=obs-combined))
    angles = []
    for name in sorted({r["set_id"] for r in outcomes}):
        state = states[name]
        v = np.array([float(state[k]) for k in ("kv_mohm_per_ml","kv_rear_mohm_per_ml")])
        h = np.array([jacobian[name, lead] for lead in ("arm","rear_100")])
        joint = np.column_stack((v / np.linalg.norm(v), h / np.linalg.norm(h)))
        singular = np.linalg.svd(joint, compute_uv=False)
        angles.append(dict(set_id=name, kv_arm_mohm_per_ml=v[0], kv_rear_mohm_per_ml=v[1],
                           j_heart_arm_ohm=h[0], j_heart_rear_ohm=h[1],
                           acute_angle_deg=np.degrees(math.asin(min(1., abs(np.linalg.det(joint))))),
                           normalized_condition_equal_channel_weights=singular[0]/singular[-1]))
    return outcomes, angles


def check_previous_study(geometry, properties):
    prior = phase.REPORT/"pulmovista_check_20261028/local"
    first = {r["phase_id"]:r for r in phase.table(prior/"heart_composition_check/composition_phases.csv")}
    spatial = {r["phase_id"]:r for r in phase.table(prior/"chamber_composition_audit_v1/spatial_volumes.csv")}
    if set(first) != set(spatial) or set(spatial) != {r["phase_id"] for r in geometry}:
        raise ValueError("Phase sets differ between the current and earlier composition studies")
    for r in geometry:
        earlier = spatial[r["phase_id"]]
        for current, old in (("whole_ml","whole_ml"), ("blood_in_heart_ml","blood_inside_ml"),
                             ("myocardium_label_in_heart_ml","myocardium_inside_residual_ml"),
                             ("unclassified_ml","residual_uncovered_by_myocardium_ml")):
            np.testing.assert_allclose(r[current], float(earlier[old]), rtol=0, atol=1e-8)
    for r in properties:
        if r["definition"] == "full_heart_with_effective_remainder":
            earlier = first[r["phase_id"]]
            np.testing.assert_allclose([r["fraction"],r["scenario_rho_ohm_m"]],
                                       [float(earlier["blood_mask_fraction"]),
                                        float(earlier["conditional_"+r["law"]+"_rho_ohm_m"])], rtol=0, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    geometry, properties = read_composition(args.derived)
    check_previous_study(geometry, properties)
    signals, angles = electrical_test(properties)
    for name, rows in (("composition_volumes",geometry), ("composition_resistivity",properties),
                       ("composition_signals",signals), ("composition_sensitivity",angles)):
        write_table(name+".csv", rows, args.check)
    print(f"{len(geometry)} CT frames, {len(properties)} mixture scenarios, "
          f"{len(signals)} conditional predictions, {len(angles)} port-pair comparisons.")


if __name__ == "__main__":
    main()
