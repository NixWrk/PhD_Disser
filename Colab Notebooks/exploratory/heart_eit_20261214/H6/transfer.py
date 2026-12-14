"""H6. Transfer of signed lead sensitivities. No field solve or inverse fit."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXPLORE = HERE.parents[1]
ROOT = EXPLORE.parents[1]
RUN = EXPLORE.parent / ".notebook-runs" / HERE.parent.name / HERE.name
SESSION = next((ROOT / "Experiments").glob("scorpion_20261022"))
SMART = SESSION / "derived/exploratory/fem_smart_20261026"
SC = EXPLORE / "scorpion_20261214"
sys.path.insert(0, str(SC))
import limits

SOURCES = {}
CASES = ("L140_TT2x2", "L100_TT2x2", "L60_TT2x2", "L60_TT1x1")
LABELS = ("140", "100", "60", "60u")
PORTS = ["TT_drive", "TT_measure", "lateral_drive", "lateral_measure"]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    SOURCES[str(path)] = digest
    return digest


def read(path):
    sha(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path, rows, check=False):
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(row.keys() == rows[0].keys(), "missing field")
        writer.writerow({k: format(v, ".11g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    if check:
        require(path.read_text(encoding="utf-8-sig") == buf.getvalue(), path.name)
    else:
        path.write_bytes(buf.getvalue().encode("utf-8"))


def geometry(ab_mm, mn_mm):
    a, b = ab_mm / 2000, mn_mm / 2000
    require(a > b > 0, "AMNB order")
    return 2*b / (np.pi*(a*a - b*b))


def original():
    rows = []
    for ab, mn, ref, span in [(100, 50, 120, 60), (100, 50, 100, 50), (100, 40, 120, 60)]:
        a, b = geometry(ab, mn), geometry(ref, span)
        for method, k in [("eq35", a/b), ("eq37_ratio", ab/ref), ("reverse_ratio", ref/ab)]:
            rows.append(dict(rad_AB_mm=ab, rad_MN_mm=mn, tor_AB_mm=ref, tor_MN_mm=span,
                             method=method, k=k, rad_mohm=a, tor_mohm=b, residual_mohm=a-k*b,
                             tissue_fraction=1-k*b/a, heart_fraction=1, noise=np.hypot(1, k)))
    return rows


def subjects():
    # Match the audited CT mesh, never the order of the subject directories.
    cases = read(SC / "ct_fem/result.json")["cases"]
    for uid in ("У1", "У3"):
        mesh = cases[uid]["mesh_sha256"]
        for folder in SMART.iterdir():
            path = folder / "electrical/forward.local.json"
            if path.exists() and json.loads(path.read_text(encoding="utf-8-sig"))["identity"]["mesh_sha256"] == mesh:
                yield uid, folder, cases[uid]
                break
        else:
            raise FileNotFoundError(uid)


def load_model(folder, audit):
    obs = folder / "electrical_inputs.local.json"
    d = read(folder / "electrical/forward.local.json")
    ref = folder / "reference_materials.local.json"
    sig = d["identity"]
    require(sig["mesh_sha256"] == audit["mesh_sha256"] and sig["registry_sha256"] == limits.SHA
            and sig["reference_sha256"] == sha(ref) and sig["inputs_sha256"] == sha(obs)
            and tuple(sig["material_order"]) == limits.MATERIALS, "model passport")
    inputs = read(obs)
    require(inputs["subject_alias"] == folder.name and not inputs["individual_fitted"]
            and not inputs["fitted_gain"] and inputs["own_drive_is_working_source_rule"], "inputs")
    for item in inputs["source_files"]:
        path = Path(item["path"])
        require((path.resolve().is_relative_to(SESSION.resolve()) or path.resolve() == limits.REGISTRY)
                and sha(path) == item["sha256"],
                "source outside session or changed")
    scan = read(folder / "material_range/scan/results/forward.local.json")
    for data in (d, scan):
        require(data["subject_alias"] == folder.name and data["frequency_hz"] == 100000
                and data["active_material_indices"] == [1, 2, 4, 5] and data["FEM_was_run"]
                and not data["individual_fitted"] and not data["fitted_gain"], "FEM provenance")
        for key in ("mesh_sha256", "cem_sha256", "registry_sha256", "reference_sha256"):
            require(sig[key] == data["identity"][key], key)
    require(not scan["tissue_parameters_fitted"] and max(d["derivative_checks"]["relative_errors"]) < 1e-4,
            "derivative control")
    pilot = read(folder / "heart_pilot_summary.local.json")
    for source in pilot["sources"]:
        require(sha(Path(source["path"])) == source["sha256"], "heart pilot source changed")
    require(pilot["subject_alias"] == folder.name and all(
        r["baseline_reproduction_passed"] for r in pilot["comparisons"] if r["geometry"] == "wholeheart_ct"
    ), "heart reference")
    secants = {r["q"]: np.asarray(r["secant_ohm_per_integrated_ml"])*1000
               for r in pilot["volume_secants"] if r["case_id"] == CASES[0]}
    for r in pilot["volume_secants"]:
        q = r["q"]
        z = []
        for size in ("095", "105"):
            result = read(folder / f"heart_pilot/solve_sphere_v{size}_q{q}/report.local.json")
            require(result["identity"]["mesh_sha256"] == sig["mesh_sha256"]
                    and result["identity"]["cem_sha256"] == sig["cem_sha256"]
                    and result["answers"]["case_id"] == CASES[0], "sphere configuration")
            np.testing.assert_array_equal(result["answers"]["rho_ohm_m"], limits.anchor)
            z.append(np.array(result["answers"]["transfer_matrix_ohm"]))
        np.testing.assert_allclose(secants[q], 1000*(z[1]-z[0])/r["integrated_delta_volume_ml"],
                                   atol=1e-10, rtol=0)
    groups = {}
    for r in d["answers"] + scan["answers"]:
        scenario = r.get("point_id", r.get("state"))
        if scenario == "exhale" or (scenario != "inhale" and
                                  (r["rho_ohm_m"][1] < limits.anchor[1] or r["rule"] != 4096)):
            continue
        rho = r["rho_ohm_m"]
        status, edges = limits.classify(rho, mode="primary", device="Scorpion", frequency_hz=100000)
        require(status == "bound_active" and "heart" in edges and r["port_order"] == PORTS
                and r["active_material_indices"] == [1, 2, 4, 5], "case")
        if scenario == "inhale":
            np.testing.assert_array_equal(rho, limits.anchor)
        else:
            require(r["geometry"] == "wholeheart_ct", "shape")
        key = (scenario, r["rule"])
        g = groups.setdefault(key, {})
        require(r["case_id"] not in g, "duplicate case")
        g[r["case_id"]] = r
    require(len(groups) == 8 and all(set(g) == set(CASES) for g in groups.values()), "incomplete grid")
    for g in groups.values():
        require(len({tuple(r["rho_ohm_m"]) for r in g.values()}) == 1, "mixed materials")
    return groups, secants, inputs


def port_values(matrix, mode=0):
    # mode +1/-1: ideal coherent drive superposition, not measured source phase.
    m = np.asarray(matrix)
    return m[[1, 3], [0, 2]] + mode*m[[1, 3], [2, 0]]


def pair(r, mode=0):
    jac = np.asarray(r["jacobian_logrho"])
    np.testing.assert_allclose(jac, jac.swapaxes(0, 1), atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(port_values(r["transfer_matrix_ohm"]),
                               [r["ttrkg_Z_ohm"], r["lateral_Z_ohm"]], atol=1e-8, rtol=0)
    require(np.min(port_values(r["transfer_matrix_ohm"], mode)) > 0, "magnitude sign")
    return port_values(jac, mode)[:, [0, 1, 3, 2]]


def weights(matrix):
    target, refs = matrix[0, :3], matrix[1:, :3]
    if len(refs) == 1:
        yield "raw", np.zeros(1)
        for j, name in enumerate(("soft", "lung", "fat")):
            yield name, target[j] / refs[:, j]
        yield "shared_log", target.sum() / refs.sum(axis=1)
        ratio = refs[0] / target
        require(np.min(ratio)>0, "positive slopes required for minimax")
        yield "minimax", np.array([2/(ratio.min()+ratio.max())])
    else:
        yield "cancel_SL", np.linalg.lstsq(refs[:, :2].T, target[:2], rcond=None)[0]
    yield "LS", np.linalg.lstsq(refs.T, target, rcond=None)[0]


def metrics(matrix, k):
    w = np.r_[1., -k]
    diff = w @ matrix
    retained = diff / matrix[0]
    gain = np.linalg.norm(w)
    return dict(soft=retained[0], lung=retained[1], fat=retained[2], heart=retained[3],
                worst_fraction=np.max(np.abs(retained[:3])),
                residual_norm=np.linalg.norm(diff[:3])/np.linalg.norm(matrix[0, :3]),
                residual_mohm_1e3=np.linalg.norm(diff[:3]), noise=gain,
                heart_snr_ratio=abs(retained[3])/gain,
                unit_arm_only=float(w[0]), unit_arm_vs_heart=1/abs(retained[3]))


def model(uid, groups, secants):
    base = groups["inhale", 4096]
    rows, robustness, leads, coeffs = [], [], [], {}
    for lab, case in zip(LABELS, CASES):
        r = base[case]
        for role, z, j in zip(("T", "L"), port_values(r["transfer_matrix_ohm"]), pair(r)):
            leads.append(dict(uid=uid, lead=lab, role=role, Z_ohm=z,
                              S_ohm=j[0], L_ohm=j[1], F_ohm=j[2], H_ohm=j[3]))
    for idx in [(0,), (1,), (2,), (3,), *itertools.combinations(range(3), 2), (0, 1, 2)]:
        label = "+".join(LABELS[i] for i in idx)

        def design(g, mode=0):
            p = [pair(g[CASES[i]], mode) for i in idx]
            # One TT lead, from the first configuration, not three replicas.
            return np.vstack([p[0][0]] + [v[1] for v in p])

        a = design(base)
        b = a[:, :3]
        for method, k in weights(a):
            if len(idx) == 1:
                coeffs[label, method] = float(k[0])
            iv = dict(uid=uid, lead=label, method=method)
            extra = {}
            for q in (4096, 1024):
                if idx == (0,):
                    vol = port_values(secants[q])
                    extra[f"V0_{q}_mohm_ml"] = vol[0]
                    extra[f"V_{q}_fraction"] = (vol[0] - k[0]*vol[1])/vol[0]
                else:
                    extra[f"V0_{q}_mohm_ml"] = extra[f"V_{q}_fraction"] = ""
            rows.append(dict(**iv, k1=k[0], k2=k[1] if len(k)>1 else "", k3=k[2] if len(k)>2 else "",
                             rank_refs=np.linalg.matrix_rank(b[1:]), rank_tissue=np.linalg.matrix_rank(b),
                             cond_refs=np.linalg.cond(b[1:]), cond_tissue=np.linalg.cond(b),
                             cond_all=np.linalg.cond(a), **metrics(a, k), **extra))
            if method not in ("LS", "soft", "cancel_SL", "minimax"):
                continue
            for (name, q), g in groups.items():
                for mode in ((-1, 0, 1) if name=="inhale" and q==4096 and len(idx)==1 else (0,)):
                    mat = design(g, mode)
                    edges = limits.classify(g[CASES[0]]["rho_ohm_m"], mode="primary",
                                            device="Scorpion", frequency_hz=100000)[1]
                    robustness.append(dict(**iv, state=name, q=q, drive=mode, bounds="+".join(edges),
                                           **metrics(mat, k)))
    return rows, robustness, leads, coeffs
