"""Nix: fixed, cross-session CT phase transfer. Read existing fields only.

Run with --help. Without arguments, verifies inputs without scoring. See
phase_protocol.md for signs, windows, joint model and input CSV contracts.
"""
import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
COLAB = HERE.parents[1]
REPORT = COLAB / "Отчёт_ГПХ_РНЦХ"
CT = REPORT / "execution_20261026/single_phase"
BACK = HERE.parent / "back_measurement_20261123"
WAVES = COLAB.parent / "MATLAB_TRKG4_real_subjects/output/exploratory" / BACK.name / "ttrkg_transfer"
OCT_FIELDS = REPORT / "calculation_20261109_fem_sv/baseline_and_sensitivities.csv"
TRAIN = (14, 23, 33, 43, 53, 62, 72, 82, 92)
TEST = (1, 11, 21)
SAMPLE = (TRAIN[0], *TEST)
SAMPLE_BINS = np.array(SAMPLE) * 2
POSTURES = ("seated", "lying")
SIZES = (100, 140, 200)
GRID = np.arange(200) / 200
HYPOTHESES = {"X1": ("soft_fat_common",), "X2": ("lung",), "X3": ("soft_fat_common", "lung")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    result = float(value)
    check(np.isfinite(result), f"Nonfinite value: {value!r}")
    return result


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_ct():
    path = CT / "ct_dataset/dataset.json"
    check(digest(path) == "e10c7c8378a2ec572f5a0d8b6652655f94fe6b1c40f285e5d61ea8b4b4b2c6e6",
          "CT dataset differs from the frozen source")
    rows = sorted((r for r in read_json(path)["rows"] if r["subject_id"] == "nix"),
                  key=lambda r: r["phase_id"])
    expected = [(0, p) for p in TRAIN] + [(1, p) for p in TEST]
    check([(r["cycle_index"], r["phase_percent"]) for r in rows] == expected
          and [r["phase_id"] for r in rows] == [f"phase_{i:02}" for i in range(12)]
          and [i for i, r in enumerate(rows) if r["is_subject_anchor"]] == [0],
          "Unexpected subject, split, phase order or CT anchor")
    return rows[:len(TRAIN)], rows[len(TRAIN):]


@dataclass(frozen=True)
class ChamberMap:
    whole0: float
    lv0: float
    slope: float


def fit_map(training):
    check(tuple(r["phase_percent"] for r in training) == TRAIN
          and all(r["cycle_index"] == 0 for r in training), "Training split changed")
    whole, lv = np.array([[number(r["whole_heart_volume_mL"]), number(r["LV_volume_mL"])]
                          for r in training]).T
    dh, dl = whole - whole[0], lv - lv[0]
    check(dh @ dh > 0, "Degenerate training geometry")
    return ChamberMap(whole[0], lv[0], (dh @ dl) / (dh @ dh))


@dataclass
class Signal:
    record: str
    posture: str
    size: int
    n: int
    bounds: str
    sha: str
    arm: np.ndarray
    rear: np.ndarray | None


def checked_wave(grid, wave):
    check(grid.shape == GRID.shape and np.allclose(grid, GRID, rtol=0, atol=1e-12)
          and wave.shape == grid.shape and np.isfinite(wave).all(),
          "Expected a complete finite 200-bin QRS-to-QRS ensemble")
    return wave


def november_signals():
    index = BACK / "ttrkg_transfer/paired_arm_waves.csv"
    strict = BACK / "pulse_levels_20261119.csv"
    check(digest(index) == "c337545134e7cb2df231987e37420dd27f42dc99cba8ca7587302c7a68ade3c9"
          and digest(strict) == "5c0a9f18f442190dd537ac1c3f0c24b43fa3baebf1b13d56fa5024d907adf16d",
          "November source windows or QC table changed")
    window = "inspiration_candidate"
    counts = {(r["posture"], int(r["size_mm"])): int(r["common_cycles"]) for r in table(strict)
              if (r["participant"], r["pair"], r["window"]) == ("U1", "back_arm", window)}
    signals = []
    for r in table(index):
        size = int(r["size_mm"])
        if (r["participant"], r["pair"], r["window"]) != ("U1", "back_arm", window) or size not in SIZES:
            continue
        key = (r["posture"], size)
        n = int(r["N"])
        check(n >= 5 and counts[key] >= 5 and r["timing_qc"] == "pass_ecg_only"
              and (r["timing_emg"], r["back_channel"], r["arm_channel"]) == ("EMG2", "BEI1", "BEI2")
              and (float(r["fs_hz"]), float(r["probe_khz"])) == (1000, 100),
              f"Unqualified source window: {key}")
        path = WAVES / r["npz_filename"]
        check(digest(path) == r["npz_sha256"], f"Paired waveform changed: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"]))
            check(meta["cycle_set_sha256"] == r["cycle_set_sha256"] and meta["record_id"] == r["record_id"]
                  and list(data["channel"]) == ["BEI1", "BEI2"] and str(data["unit"]) == "mOhm"
                  and data["median_mohm"].shape == (2, 200), f"Invalid paired NPZ: {key}")
            rear, arm = [checked_wave(data["phase_rr"], wave) for wave in data["median_mohm"]]
        signals.append(Signal(r["record_id"], *key, n, f'{r["start_s"]}..{r["stop_s"]}',
                              r["npz_sha256"], arm, rear))
    check(sorted((s.posture, s.size) for s in signals) == sorted((p, z) for p in POSTURES for z in SIZES),
          "Missing or duplicate November window")
    return signals


def october_signal():
    path = CT / "ecg_timing_audit/exploratory/SCV2-N-001_timing.local.npz"
    manifest = CT / "signals/empirical_signal_manifest.json"
    sha = digest(path)
    check(sha == "9af25ca625e219c493d732da156e26ef52e4316d011b1403068d0bd6b64ebb5d"
          and digest(manifest) == "1f9fde561120a2b1abc2f595cce52a29be466e29c4a56e0c897445e0fa28b2c4",
          "October signal or manifest changed")
    block, = [b for b in read_json(manifest)["blocks"] if b["record_id"] == "SCV2-N-001"]
    check(block["subject_id"] == "nix" and block["montages"][0] == "ttrkg_2x2"
          and block["impedance_unit"] == "ohm" and block["probe_frequency_hz"] == 100000
          and block["temporal_synchrony_with_CT"] is False, "Unexpected October channel")
    with np.load(path, allow_pickle=False) as data:
        pulses = data["tt_per_cycle_demeaned_ohm"]
        check(pulses.shape == (11, 200) and block["n_complete_cycles"] == 11, "Unexpected October cycles")
        arm = checked_wave(data["phase_qrs_to_qrs"], 1000 * np.median(pulses, axis=0))
    return Signal(block["record_id"], "october_diagnostic", 0, len(pulses), block["block_id"], sha, arm, None)


def october_sets():
    check(digest(OCT_FIELDS) == "b747a33bfa58077871f5b66042c86bb1cea09f9d2f9452f0b500fff768c9d3c9",
          "Archived October fields changed")
    sets = []
    for r in table(OCT_FIELDS):
        if (r["subject"], r["record_id"], r["case_id"]) == ("nik", "SCV2-N-001", "L140_TT2x2"):
            lo, hi = json.loads(r["tested_volume_range_ml"])
            sets.append(dict(set_id=r["job_id"], posture="october_diagnostic",
                             kv_mohm_per_ml=1000 * number(r["Kv_t_ohm_per_ml"]),
                             v0_ml=r["V0_ml"], v_min_ml=lo, v_max_ml=hi))
    return sets


def november_sets(path):
    rows = table(path)
    keys = [(r["set_id"], r["posture"]) for r in rows]
    check(keys and len(keys) == len(set(keys)) and all(s.strip() and p in POSTURES for s, p in keys),
          "Expected one signed arm Kv per (set_id, posture)")
    for r in rows:
        number(r["kv_mohm_per_ml"])
        for primary, represented in (("kv_mohm_per_ml", "kv_represented_mohm_per_ml"),
                                     ("kv_rear_mohm_per_ml", "kv_rear_represented_mohm_per_ml"),
                                     ("v0_ml", "v0_fem_ml")):
            if r.get(represented) not in (None, ""):
                check(np.isclose(number(r[primary]), number(r[represented]), rtol=1e-8, atol=1e-12),
                      f"{primary} must use the integrated FEM volume")
    return rows


def attach_probe_ranges(path, sets):
    """Reproduce signed Kv from the solved Z and integrated q4096 heart volume."""
    probes = table(path)
    for r in sets:
        for lead, prefix in (("arm", "kv_"), ("posterior", "kv_rear_")):
            selected = sorted((p for p in probes if (p["set_id"], p["posture"], p["lead"], p["q"]) ==
                               (r["set_id"], r["posture"], lead, "4096")), key=lambda p: number(p["factor"]))
            check([number(p["factor"]) for p in selected] == [.95, .975, 1., 1.025, 1.05],
                  f'Incomplete FEM probes for {r["set_id"]} {lead}')
            volume = np.array([number(p["represented_ml"]) for p in selected])
            z = np.array([number(p["Z_ohm"]) for p in selected])
            check(volume[0] > 0 and np.all(np.diff(volume) > 0), "Invalid integrated FEM volumes")
            for name, value in (("v_min_ml", volume[0]), ("v0_ml", volume[2]), ("v_max_ml", volume[4]),
                                ("delta_v_step2p5_ml", volume[3]-volume[1]),
                                ("delta_v_step5_ml", volume[4]-volume[0])):
                if r.get(name) not in (None, ""):
                    check(np.isclose(number(r[name]), value, atol=1e-9, rtol=1e-10),
                          f'Integrated FEM volume mismatch: {r["set_id"]} {lead} {name}')
                r[name] = value
            for lo, hi, col in ((1, 3, "mohm_per_ml"), (0, 4, "step5_mohm_per_ml")):
                slope = 1000 * (z[hi]-z[lo]) / (volume[hi]-volume[lo])
                field = prefix + col
                if r.get(field) not in (None, ""):
                    check(np.isclose(number(r[field]), slope, atol=1e-12, rtol=1e-8),
                          f'Kv differs from signed ΔZ / integrated ΔV: {r["set_id"]} {lead} {col}')
                r[field] = slope


def crosscheck_sets(sets, matched):
    """The two independent exports must describe the same cases when compared."""
    by_key = {(r["set_id"], r["posture"]): r for r in matched}
    check(set(by_key) == {(r["set_id"], r["posture"]) for r in sets},
          "Different case lists in volume_results and matched_sensitivity")
    for r in sets:
        other = by_key[r["set_id"], r["posture"]]
        columns = ["kv_mohm_per_ml", "kv_rear_mohm_per_ml", "v0_ml", "v_min_ml", "v_max_ml"]
        columns += [k for k in r if k.startswith("rho_") and k in other]
        for k in columns:
            check(np.isclose(number(r[k]), number(other[k]), rtol=1e-8, atol=1e-12),
                  f'Independent exports disagree for {r["set_id"]} {k}')


def joint_fields(path, sets):
    """One same-state row per tissue mode and rear geometry, for both channels."""
    groups = defaultdict(dict)
    # Harvey's native bundle uses the same STL for the arm and right_L100.
    # These are baseline analytic J, not the voxel diagnostics or other sizes.
    for r in sets:
        if not all(r.get(name) not in ("", None) for name in
                   ("kv_rear_mohm_per_ml", "J_soft_ohm", "J_fat_ohm", "J_lung_ohm",
                    "J_rear_soft_ohm", "J_rear_fat_ohm", "J_rear_lung_ohm")):
            continue
        key = (r["set_id"], r["posture"], 100)
        for mode, tissues in (("soft_fat_common", ("soft", "fat")), ("lung", ("lung",))):
            groups[key][mode] = dict(mode=mode, kv_rear_mohm_per_ml=number(r["kv_rear_mohm_per_ml"]),
                                     j_arm_ohm_per_dlogrho=sum(number(r[f"J_{t}_ohm"]) for t in tissues),
                                     j_rear_ohm_per_dlogrho=sum(number(r[f"J_rear_{t}_ohm"]) for t in tissues))
    if path:
        allowed = {(r["set_id"], r["posture"]) for r in sets}
        seen = set()
        for r in table(path):
            key = (r["set_id"], r["posture"], int(r["size_mm"]))
            mode = r["mode"]
            check(key[:2] in allowed and key[2] in SIZES and mode in HYPOTHESES["X3"],
                  f"Unknown joint key or mode: {key} {mode}")
            check((key, mode) not in seen, f"Duplicate joint mode: {key} {mode}")
            seen.add((key, mode))
            if key[2] == 100:
                state = next(v for v in sets if (v["set_id"], v["posture"]) == key[:2])
                if state.get("kv_rear_mohm_per_ml") not in (None, ""):
                    check(np.isclose(number(r["kv_rear_mohm_per_ml"]), number(state["kv_rear_mohm_per_ml"]),
                                     rtol=1e-8, atol=1e-12), f"Rear Kv and matched state disagree: {key}")
            if mode in groups[key]:
                for col in ("kv_rear_mohm_per_ml", "j_arm_ohm_per_dlogrho", "j_rear_ohm_per_dlogrho"):
                    check(np.isclose(number(r[col]), groups[key][mode][col], rtol=1e-8, atol=1e-12),
                          f"Native and long-format joint fields disagree: {key} {mode} {col}")
            groups[key][mode] = r
        for key, modes in groups.items():
            check(len({number(r["kv_rear_mohm_per_ml"]) for r in modes.values()}) == 1,
                  f"Rear Kv differs between hypotheses: {key}")
    return groups


def joint_weights(arm_kv, rows):
    rear_kv = {number(r["kv_rear_mohm_per_ml"]) for r in rows}
    check(len(rear_kv) == 1 and len({r["mode"] for r in rows}) == len(rows),
          "Inconsistent rear Kv or duplicate tissue mode")
    kv = np.array([arm_kv, rear_kv.pop()])
    tissue = np.array([[number(r[k]) for r in rows] for k in ("j_arm_ohm_per_dlogrho", "j_rear_ohm_per_dlogrho")])
    # Only the tissue column space matters. Scaling a mode cannot change rank.
    norms = np.linalg.norm(tissue, axis=0)
    directions = tissue[:, norms > 0] / norms[norms > 0]
    u, singular, _ = np.linalg.svd(directions, full_matrices=True)
    rank = int(np.sum(singular > 1e-12 * (singular[0] if singular.size else 1)))
    free = u[:, rank:]
    projected = free @ (free.T @ kv)
    info = dict(kv_rear_mohm_per_ml=kv[1], tissue_rank=rank,
                projected_kv_norm_mohm_per_ml=np.linalg.norm(projected))
    if np.linalg.norm(projected) <= 1e-12 * np.linalg.norm(kv):
        # A specific local ambiguity: +1 mL cancelled by tissue changes.
        # Solve in normalized coordinates, then undo normalization and Ohm -> mOhm.
        coeff = np.zeros(len(rows))
        if rank:
            scaled = np.linalg.lstsq(directions, -kv, rcond=1e-12)[0]
            coeff[norms > 0] = scaled / (1000 * norms[norms > 0])
        residual = kv + 1000 * tissue @ coeff
        info.update(null_delta_whole_ml=1, null_arm_residual_mohm=residual[0],
                    null_rear_residual_mohm=residual[1])
        for row, value in zip(rows, coeff):
            info[f'null_dlogrho_{row["mode"]}'] = value
        return None, info
    # w @ tissue = 0, w @ kv = 1. Channel order: arm, rear (mOhm).
    return projected / (projected @ projected), info


def predict(signal, weights, mapping, arm_sign):
    anchor = SAMPLE_BINS[0]
    dz = [arm_sign * (signal.arm - signal.arm[anchor])]
    if len(weights) == 2:
        dz.append(signal.rear - signal.rear[anchor])
    delta_h = weights @ np.array(dz)
    return delta_h, mapping.slope * delta_h


def fem_span(row):
    v0 = number(row["v0_ml"]) if row.get("v0_ml") not in (None, "") else None
    check(v0 is None or v0 > 0, "FEM reference volume must be positive")
    bounds = [row.get(k) not in (None, "") for k in ("v_min_ml", "v_max_ml")]
    check(all(bounds) or not any(bounds), "Supply both volume limits in mL")
    if not any(bounds):
        return v0, None
    lo, hi = number(row["v_min_ml"]), number(row["v_max_ml"])
    check(v0 is not None and 0 < lo < v0 < hi, "Invalid FEM volume span")
    return v0, (lo, hi)


def volume_flags(dh, dl, mapping, v0, bounds):
    vh, vl = mapping.whole0 + dh, mapping.lv0 + dl
    flags = dict(pred_delta_whole_min_ml=np.min(dh), pred_delta_whole_max_ml=np.max(dh),
                 pred_delta_lv_min_ml=np.min(dl), pred_delta_lv_max_ml=np.max(dl),
                 pred_equivalent_whole_min_ml=np.min(vh), pred_equivalent_whole_max_ml=np.max(vh),
                 pred_lv_min_ml=np.min(vl), pred_lv_max_ml=np.max(vl),
                 nonpositive_equivalent_whole=bool(np.any(vh <= 0)), nonpositive_lv=bool(np.any(vl <= 0)),
                 nonpositive_ct_anchored_volume=bool(np.any(vh <= 0) or np.any(vl <= 0)),
                 lv_exceeds_equivalent_whole=bool(np.any(vl > vh)))
    if v0 is not None:
        vf = v0 + dh
        flags.update(fem_centered_whole_min_ml=np.min(vf), fem_centered_whole_max_ml=np.max(vf),
                     nonpositive_fem_centered_volume=bool(np.any(vf <= 0)))
    if bounds is not None:
        lo, hi = bounds
        flags.update(outside_fem_span_if_centered_at_v0=bool(np.any((vf < lo) | (vf > hi))),
                     outside_fem_span_if_ct_anchor_is_absolute=bool(np.any((vh < lo) | (vh > hi))))
    return flags


def score_frames(delta_h, delta_lv, mapping, heldout, v0=None, bounds=None):
    check(delta_h.shape == delta_lv.shape == (len(SAMPLE),)
          and delta_h[0] == delta_lv[0] == 0, "Invalid single-anchor prediction")
    reference = np.array([number(r["LV_volume_mL"]) for r in heldout]) - mapping.lv0
    error = delta_lv[1:] - reference
    rows = []
    for i, p in enumerate(TEST, start=1):
        rows.append(dict(metric="frame", rr_from=0, from_pct=TRAIN[0], rr_to=1, to_pct=p,
                         equivalent_whole_ml=mapping.whole0 + delta_h[i], delta_whole_ml=delta_h[i],
                         delta_lv_pred_ml=delta_lv[i], delta_lv_ct_ml=reference[i-1],
                         error_pred_minus_ct_ml=error[i-1],
                         **volume_flags(delta_h[i], delta_lv[i], mapping, v0, bounds)))
    rows.append(dict(metric="pair", rr_from=1, from_pct=1, rr_to=1, to_pct=21,
                     delta_whole_ml=delta_h[-1]-delta_h[1], delta_lv_pred_ml=delta_lv[-1]-delta_lv[1],
                     delta_lv_ct_ml=reference[-1]-reference[0], error_pred_minus_ct_ml=error[-1]-error[0],
                     range_scope="three_sampled_phases",
                     **volume_flags(delta_h[1:], delta_lv[1:], mapping, v0, bounds)))
    rows.append(dict(metric="rmse", n_heldout=3, rmse_anchor_delta_lv_ml=np.sqrt(np.mean(error**2)),
                     bias_anchor_delta_lv_ml=np.mean(error),
                     heldout_pred_delta_lv_min_ml=np.min(delta_lv[1:]),
                     heldout_pred_delta_lv_max_ml=np.max(delta_lv[1:]),
                     heldout_pred_lv_range_ml=np.ptp(delta_lv[1:]), heldout_ct_lv_range_ml=np.ptp(reference),
                     heldout_lv_range_error_ml=np.ptp(delta_lv[1:])-np.ptp(reference),
                     **volume_flags(delta_h[1:], delta_lv[1:], mapping, v0, bounds)))
    return rows


def score(whole_curve, lv_curve, mapping, heldout, v0, bounds):
    rows = score_frames(whole_curve[SAMPLE_BINS], lv_curve[SAMPLE_BINS], mapping, heldout, v0, bounds)
    span = slice(SAMPLE_BINS[1], SAMPLE_BINS[-1]+1)
    pair, = (r for r in rows if r["metric"] == "pair")
    pair.update(range_scope="electrical_bins_1_through_21_percent",
                **volume_flags(whole_curve[span], lv_curve[span], mapping, v0, bounds))
    rows.append(dict(metric="electrical_RR_range", pred_lv_range_ml=np.ptp(lv_curve),
                     pred_whole_range_ml=np.ptp(whole_curve),
                     **volume_flags(whole_curve, lv_curve, mapping, v0, bounds)))
    return rows


def ct_controls(mapping, heldout):
    """Diagnostics only. Measured held-out whole-heart volumes never enter predict()."""
    zeros = np.zeros(len(SAMPLE))
    control = score_frames(zeros, zeros, mapping, heldout)
    oracle_dh = np.array([0., *(number(r["whole_heart_volume_mL"]) - mapping.whole0 for r in heldout)])
    oracle = score_frames(oracle_dh, mapping.slope * oracle_dh, mapping, heldout)
    for label, rows in (("fixed_single_CT_no_volume_change", control),
                        ("oracle_CT_whole_to_LV_only", oracle)):
        for r in rows:
            r.update(method=label, b_ct=mapping.slope, electrical_input=False,
                     heldout_whole_as_input=rows is oracle)
    return control, oracle


def evaluate(sets, signals, groups, mapping, heldout, mirrored):
    rows = []
    for r in sets:
        kv = number(r["kv_mohm_per_ml"])
        v0, bounds = fem_span(r)
        for s in signals:
            if s.posture != r["posture"]:
                continue
            modes = groups.get((r["set_id"], s.posture, s.size), {})
            methods = {"arm_only": (np.array([1 / kv]) if kv else None, {})}
            if s.rear is not None:
                for name, needed in HYPOTHESES.items():
                    methods[name] = (joint_weights(kv, [modes[m] for m in needed])
                                     if all(m in modes for m in needed) else (None, {}))
            for method, (weights, info) in methods.items():
                scope = ("october_2x2_diagnostic" if s.rear is None else "primary_paired_100mm_inspiration"
                         if s.size == 100 else "supplementary_waveform_transfer")
                common = dict(set_id=r["set_id"], posture=s.posture, record=s.record, rear_mm=s.size or "",
                              comparison_scope=scope,
                              kv_volume_basis="archived_october" if s.rear is None else "integrated_fem_q4096",
                              n_ecg=s.n, window=s.bounds, waveform_sha256=s.sha, method=method,
                              tissue_modes="|".join(HYPOTHESES.get(method, ())),
                              kv_arm_mohm_per_ml=kv, b_ct=mapping.slope, sessions_simultaneous=False,
                              fem_v0_ml=v0, fem_min_ml=bounds[0] if bounds else None,
                              fem_max_ml=bounds[1] if bounds else None, **info)
                for field in ("kv_central_sign_agrees", "kv_halves_sign_agrees",
                              "kv_rear_central_sign_agrees", "kv_rear_halves_sign_agrees",
                              "delta_v_step2p5_ml", "delta_v_step5_ml"):
                    if field in r:
                        common[field] = r[field]
                if weights is None:
                    reason = ("zero_arm_kv" if method == "arm_only" else
                              "volume_not_identifiable" if info else "missing_matched_joint_fields")
                    rows.append(dict(common, metric="status", status=reason))
                    continue
                for sign in ((1, -1) if mirrored else (1,)):
                    dh, dl = predict(s, weights, mapping, sign)
                    extra = dict(arm_sign=sign, polarity_case="as_exported" if sign == 1 else "mirrored_arm_diagnostic",
                                 status="conditional_cross_session",
                                 noise_gain_ml_per_mohm=np.linalg.norm(weights),
                                 w_arm_ml_per_mohm=weights[0],
                                 w_rear_ml_per_mohm=weights[1] if len(weights) == 2 else "")
                    for row in score(dh, dl, mapping, heldout, v0, bounds):
                        rows.append(dict(common, **extra, **row))
    return rows


def save(name, rows):
    # Individual phase tables stay under a project-wide *.local.csv ignore rule.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=HERE,
                                     prefix="phase_tmp_", suffix=".local.csv", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, HERE / name)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume-results", type=Path, help="Harvey's signed arm sensitivities, mOhm/mL")
    parser.add_argument("--matched-sensitivity", type=Path,
                        help="Independent integrated-volume export, standalone or to verify --volume-results")
    parser.add_argument("--joint-fields", type=Path, help="Matched rear Kv and paired tissue derivatives")
    parser.add_argument("--october", action="store_true", help="Separate diagnostic with archived 2x2 fields")
    parser.add_argument("--ct-controls", action="store_true", help="Score only the two CT controls if no other run is selected")
    parser.add_argument("--mirrored-arm", action="store_true", help="Also report inverted arm readout, rear unchanged")
    args = parser.parse_args()
    source = args.volume_results or args.matched_sensitivity
    if args.joint_fields and not source:
        parser.error("--joint-fields requires --volume-results or --matched-sensitivity")
    training, heldout = load_ct()
    mapping = fit_map(training)
    if source or not (args.october or args.ct_controls):
        signals = november_signals()
        print(f"November: {len(signals)} qualified paired waveforms. CT: 9 training, 3 held out.")
        if source:
            volume_hash = digest(source)
            matched_hash = digest(args.matched_sensitivity) if args.matched_sensitivity else ""
            joint_hash = digest(args.joint_fields) if args.joint_fields else ""
            sets = november_sets(source)
            probe_path = source.with_name("volume_probes.csv")
            probe_hash = digest(probe_path) if probe_path.is_file() else ""
            if probe_hash:
                attach_probe_ranges(probe_path, sets)
            if args.volume_results and args.matched_sensitivity:
                crosscheck_sets(sets, november_sets(args.matched_sensitivity))
            for r in sets:
                check(fem_span(r)[1] is not None, f'Missing integrated FEM bounds for {r["set_id"]}')
            groups = joint_fields(args.joint_fields, sets)
            results = evaluate(sets, signals, groups, mapping, heldout, args.mirrored_arm)
            check(digest(source) == volume_hash
                  and (not matched_hash or digest(args.matched_sensitivity) == matched_hash)
                  and (not probe_hash or digest(probe_path) == probe_hash)
                  and (not args.joint_fields or digest(args.joint_fields) == joint_hash),
                  "Input FEM table changed during phase transfer")
            for r in results:
                r["volume_table_sha256"] = volume_hash
                r["matched_sensitivity_sha256"] = matched_hash
                r["joint_table_sha256"] = joint_hash
                r["volume_probes_sha256"] = probe_hash
            november_results = results
    if args.october:
        results = evaluate(october_sets(), [october_signal()], {}, mapping, heldout, args.mirrored_arm)
        for r in results:
            r["volume_table_sha256"] = digest(OCT_FIELDS)
        save("phase_october.local.csv", results)
    if args.october or source or args.ct_controls:
        control, oracle = ct_controls(mapping, heldout)
        save("phase_control.local.csv", control)
        save("phase_oracle.local.csv", oracle)
        if source:
            for r in november_results:
                if r["metric"] == "rmse":
                    r["oracle_known_delta_h_rmse_ml"] = oracle[-1]["rmse_anchor_delta_lv_ml"]
                    r["constant_ct_anchor_rmse_ml"] = control[-1]["rmse_anchor_delta_lv_ml"]
            save("phase_november.local.csv", november_results)
    if not (source or args.october or args.ct_controls):
        october_signal()
        print("October: separate 2x2 diagnostic available. No phase errors scored.")


if __name__ == "__main__":
    main()
