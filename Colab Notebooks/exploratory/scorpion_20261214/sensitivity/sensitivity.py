"""Scorpion, 19.11.2026. Сравнение локальных производных и линейных комбинаций."""
import csv
import hashlib
import itertools as it
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parents[1] / "posterior_lv_20261209"
B = HERE.parents[1] / "back_measurement_20261123"
WEIGHTS = P / "lead_weights.csv"
STATES = P / "matched_sensitivity.csv"
VOLUME = P / "volume_probes.csv"
WAVES = B / "ttrkg_transfer/paired_arm_waves.csv"
ARM = B / "ttrkg_transfer/arm_fields.csv"
BACK = B / "small_arrays/tissue_fields.csv"
PAIRS = B / "inspiration_rho/model_families/array_pairs/fem_pairs_fields.csv"
SOURCES = [WEIGHTS, STATES, VOLUME, WAVES, ARM, BACK, PAIRS]
TISSUES = ("soft", "lung", "fat", "heart", "bone")
TARGETS = {"fixed": ("soft", "lung"), "linked": ("wall", "lung"),
           "free": ("soft", "lung", "fat")}
SIZES = ("R100", "R140", "R200")
LEADS = ("A", *SIZES)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def field(row, z="Z_ohm"):
    j = {t: float(row[f"j_{t}_ohm"]) for t in TISSUES}
    j["wall"] = j["soft"] + j["fat"]
    j["Z"] = float(row[z])
    if not np.isfinite(list(j.values())).all() or j["Z"] <= 0:
        raise ValueError("Недопустимое поле")
    return j


def inputs():
    states = {r["set_id"]: r for r in read(STATES)}
    voxel, stl = defaultdict(dict), defaultdict(dict)
    for r in read(WEIGHTS):
        d = {"original_voxel": voxel, "STL": stl}[r["geometry"]][r["set_id"]]
        lead = r["lead"].replace("rear_", "R").replace("arm", "A")
        assert lead not in d and r["posture"] == states[r["set_id"]]["posture"]
        d[lead] = field(r)
    assert len(states) == 12 and states.keys() == voxel.keys() == stl.keys()
    for key, r in states.items():
        assert set(voxel[key]) == {*LEADS, "R60"} and set(stl[key]) == {"A", "R100"}
        ref = voxel[r["posture"] + "_ref"]
        delta = max(abs(voxel[key][k]["Z"] - ref[k]["Z"]) for k in ("R60", "R140", "R200"))
        assert (delta <= .03) == (r["matches_ref_0p03_ohm"] == "True")
    return states, voxel, stl


def comparison_fields():
    # Только общий для всех отведений профиль 100 кГц, без переноса ρ между участниками.
    data, rho = defaultdict(dict), {}
    for path in (ARM, BACK):
        for r in read(path):
            if r["scenario"] != "gabriel100_proxy" or r["role"] != "primary":
                continue
            assert float(r["frequency_hz"]) == 100000
            u = r["participant"]
            lead = "A" if path == ARM else {"back_right": "R", "back_left": "L"}[r["placement"]] + r["size_mm"]
            t = r["tissue"].replace("soft_background", "soft")
            d = data[u].setdefault(lead, {"Z_ohm": r["Z_ohm"]})
            assert float(d["Z_ohm"]) == float(r["Z_ohm"]) and f"j_{t}_ohm" not in d
            assert rho.setdefault(t, float(r["rho_ohm_m"])) == float(r["rho_ohm_m"])
            d[f"j_{t}_ohm"] = r["J_logrho_ohm"]
    assert set(data) == {"U1", "U2"} and all(len(v) == 9 for v in data.values())
    return {u: {k: field(v) for k, v in leads.items()} for u, leads in data.items()}


def calibrated_rear(voxel):
    out = defaultdict(dict)
    for r in read(PAIRS):
        if (r["model"], r["train_a_mm"], r["train_b_mm"]) != ("pure_fem_separate_q", "140", "200"):
            continue
        lead = "R" + r["size_mm"]
        value = field(r, "predicted_Z_ohm")
        if r["participant"] == "U1":
            base = voxel[r["posture"] + "_ref"][lead]
            np.testing.assert_allclose(list(value.values()), list(base.values()), atol=1e-8, rtol=0)
        else:
            assert r["participant"] == "U2" and float(r["rho_lung_ohm_m"]) == 17
            out[r["posture"]][lead] = value
    assert len(out) == 2 and all(set(x) == set(SIZES) for x in out.values())
    return out


def design(d, leads, mode, scale):
    # Отклик на Δlnρ = 0,01 в единицах выбранного масштаба ошибки.
    m = np.array([[d[k][t] for t in TARGETS[mode]] for k in leads])
    z = np.array([d[k]["Z"] for k in leads])
    a = 10 * m if scale == "mOhm" else 100 * m / z[:, None]
    s = np.linalg.svd(a, compute_uv=False)
    rank = int(np.linalg.matrix_rank(a))
    least = s[-1] if rank == a.shape[1] else 0.
    # Различие направлений в плоскости двух первых параметров.
    theta = np.degrees(np.arctan2(m[:, 1], m[:, 0]))
    return dict(rank=rank, sigma_min=least, sigma_max=s[0],
                kappa=s[0]/least if least else None, span_deg=np.ptp(theta),
                min_pair_deg=min(abs(x-y) for x, y in it.combinations(theta, 2)))


def synchrony(leads):
    if any(k.endswith("60") for k in leads):
        return "base_only"
    if len(leads) == 2:
        if "A" in leads and any(k.startswith("R") for k in leads):
            return "arms_right"
        if leads[0][1:] == leads[1][1:]:
            return "bilateral_seated"
    return "design_only"


def designs(states, voxel):
    detail = []
    def add(group, state, d, choices):
        for leads in choices:
            for mode, scale in it.product(TARGETS, ("mOhm", "relative")):
                detail.append(dict(group=group, state=state, leads="+".join(leads),
                                   status=synchrony(leads), mode=mode, scale=scale,
                                   **design(d, leads, mode, scale)))

    def combos(keys):
        return [s for n in (2, 3) for s in it.combinations(keys, n)]

    for key, d in voxel.items():
        group = "U1_main" if states[key]["matches_ref_0p03_ohm"] == "True" else "U1_extra"
        add(group, key, d, combos((*LEADS, "R60")))
    for u, d in comparison_fields().items():
        add(u + "_proxy", "fixed_CT", d, combos((*LEADS, "L100", "L140", "L200")))
    for pos, d in calibrated_rear(voxel).items():
        add("U2_rear", pos, d, combos(SIZES))

    grouped = defaultdict(list)
    for row in detail:
        for group in ([row["group"], "U1_all"] if row["group"] in ("U1_main", "U1_extra") else [row["group"]]):
            grouped[group, row["mode"], row["scale"], row["leads"], row["status"]].append(row)
    summary = []
    for (group, mode, scale, leads, status), rows in grouped.items():
        worst = min(rows, key=lambda r: r["sigma_min"])
        summary.append(dict(group=group, mode=mode, scale=scale, n=len(leads.split("+")),
                            leads=leads, status=status, states=len(rows), worst_state=worst["state"],
                            floor=worst["sigma_min"], peak=max(r["sigma_min"] for r in rows),
                            max_kappa=max(r["kappa"] for r in rows) if worst["sigma_min"] else None,
                            min_span_deg=min(r["span_deg"] for r in rows),
                            min_pair_deg=min(r["min_pair_deg"] for r in rows)))
    summary.sort(key=lambda r: (r["group"], r["mode"], r["scale"], r["n"], -r["floor"]))
    return detail, summary


def volume_slopes():
    probes = defaultdict(dict)
    for r in read(VOLUME):
        assert abs(float(r["residual"])) < 1e-7 and abs(float(r["reciprocity_ohm"])) < 1e-7
        key = r["set_id"], r["lead"]
        ix = int(r["q"]), float(r["factor"])
        assert ix not in probes[key]
        probes[key][ix] = float(r["represented_ml"]), float(r["Z_ohm"])
    def slope(d, q, step):
        v1, z1 = d[q, 1-step]
        v2, z2 = d[q, 1+step]
        return 1000*(z2-z1)/(v2-v1)
    assert len(probes) == 24 and all(len(d) == 7 for d in probes.values())
    return {k: np.array([slope(d, 4096, .025), slope(d, 4096, .05), slope(d, 1024, .025)])
            for k, d in probes.items()}


def transfer(d, rear, gains):
    row = {}
    for t in (*TISSUES, "wall"):
        a = d["A"][t]
        b = np.array([d[k][t] for k in rear])
        j = a - gains @ b
        row[t+"_mOhm_per_0p01"] = 10*j
        row[t+"_retained"] = j/a if a else None
    row["noise_gain"] = math.sqrt(1 + gains @ gains)
    return row


def minimax(states, stl, kv):
    """Один коэффициент на обе позы и все восемь основных наборов."""
    keys = [k for k, r in states.items() if r["matches_ref_0p03_ohm"] == "True"]
    assert len(keys) == 8
    result = []
    for mode, terms in TARGETS.items():
        ratios = [stl[k]["R100"][t]/stl[k]["A"][t] for k in keys for t in terms]
        assert min(ratios) > 0
        g = 2/(min(ratios)+max(ratios))
        for key in keys:
            tr = transfer(stl[key], ("R100",), np.array([g]))
            result.append(dict(mode=mode, state=key, gain=g,
                               max_abs_residual=max(abs(tr[t+"_retained"]) for t in terms),
                               kv_retained=1-g*kv[key, "posterior"][0]/kv[key, "arm"][0], **tr))
    return result


def diagnostics(states, voxel, stl):
    kv = volume_slopes()
    waves = {r["posture"]: r for r in read(WAVES) if r["participant"] == "U1"
             and r["pair"] == "back_arm" and r["size_mm"] == "100"
             and r["window"] == "inspiration_candidate"}
    out, multi = [], []
    for key, state in states.items():
        pos = state["posture"]
        wave = waves[pos]
        assert (wave["back_channel"], wave["arm_channel"], wave["probe_khz"]) == ("BEI1", "BEI2", "100")
        a, b = kv[key, "arm"], kv[key, "posterior"]
        np.testing.assert_allclose([a[0], b[0]], [float(state[s]) for s in
                                   ("kv_mohm_per_ml", "kv_rear_mohm_per_ml")], atol=1e-10, rtol=0)
        info = dict(state=key, posture=pos, main=state["matches_ref_0p03_ohm"])
        for policy, source in [("local", key), ("frozen", pos+"_ref")]:
            for t in ("soft", "fat", "wall", "lung"):
                g = stl[source]["A"][t] / stl[source]["R100"][t]
                k = a-g*b
                tr = transfer(stl[key], ("R100",), np.array([g]))
                ca, cb = (float(wave[c+"_contrast_mohm"]) for c in ("arm", "back"))
                out.append(dict(**info, policy=policy, target=t, gain=g,
                                kv_arm=a[0], kv_rear=b[0], kv_eff=k[0], kv_retained=k[0]/a[0],
                                kv_loss_pct=100*g*b[0]/a[0], kv_zero_gain=a[0]/b[0],
                                kv_eff_step5=k[1], kv_eff_q1024=k[2],
                                kv_snr_ratio=abs(k[0]/a[0])/tr["noise_gain"], **tr,
                                cycles=wave["N"], arm_contrast_mOhm=ca, rear_contrast_mOhm=cb,
                                combination_mOhm=ca-g*cb))
            # Проектные комбинации. K_V для 140 и 200 мм не задан.
            for mode, terms in TARGETS.items():
                for rear in it.combinations(SIZES, len(terms)):
                    src = voxel[source]
                    mat = [[src[k][t] for k in rear] for t in terms]
                    weights = np.linalg.solve(mat, [src["A"][t] for t in terms])
                    multi.append(dict(**info, policy=policy, mode=mode, rear="+".join(rear),
                                      **{k: dict(zip(rear, weights)).get(k, 0.) for k in SIZES},
                                      **transfer(voxel[key], rear, weights)))
    return out, multi, minimax(states, stl, kv)


def build():
    states, voxel, stl = inputs()
    detail, summary = designs(states, voxel)
    pair, multi, bounds = diagnostics(states, voxel, stl)
    return {"design.csv": detail, "robust.csv": summary, "arm100.csv": pair,
            "hypothetical.csv": multi, "minimax.csv": bounds, "sources.csv": [
                dict(file=p.relative_to(HERE.parents[1]).as_posix(), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                for p in SOURCES]}


if __name__ == "__main__":
    for name, rows in build().items():
        with (HERE/name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))
