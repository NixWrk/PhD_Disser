"""ЭС1.5. Диагностический повтор одной пары 002. Без ключей выполняется только проверка наличия."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

import numpy as np
from scipy.io import whosmat

from evidence import (HERE, M, X, E, PRIVATE, RID, STATUS, archived_scene, check, csv_text,
                      historical, limits, mesh_rows, metric, obj, raw_record, sha, single)

CT = "georg_ct_model_20261011"
PAIR = "georg_paired_montages_20261012"
LEVELS = (6, 4, 3)
NEEDED = ("plan.local.json", "mesh.mat", "fractions_q256.mat", "fractions_q1024.mat",
          "reference_materials.local.json")
# Git blob 22ae75665064947a18f375afa4b3d9a678503939, 12 октября.
BLOBS = {
    "src/run_georg_paired_montages.m": "ccb44775d3a199e0356a4ab70452e32b368f61b9",
    "src/trkg4_lateral_cem_response.m": "df99208d2d8d4e929e3f2a040c7156458857e453",
    "src/trkg4_cem_contact_matrix.m": "6f8a5e9245c85ce79896e84e7049607f2c603758",
    "src/trkg4_scale_fmdl_to_si.m": "a813d66e3ae92ae411b6a2c8c5d0bf0ede0593e4",
    "vendor_stl_eidors/electrode_patch_context.m": "8196e53ee13cb289ada1ddcfe10551ed12c62f18",
    "vendor_stl_eidors/electrode_faces_by_area.m": "5c3c03d626feb6b21b04691e420184eb2a799e11",
    "tools/georg_ct_fem_prepare.py": "3223f3bd31349cd217c1ae3bd9c16e6c0d7deef4",
    "tools/georg_paired_montages_prepare.py": "8f8ca3b615097062e912c198b81e172550ef2a17",
}


def verify_code():
    for path, digest in BLOBS.items():
        data = (M / path).read_bytes().replace(b"\r\n", b"\n")
        oid = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        check(oid == digest, f"Нужна сверка с 22ae756 для {path}")
    return {f: sha(M / f) for f in [*BLOBS, "src/trkg4_georg_lateral_materials.m",
                                    "src/trkg4_georg_material_rules.m", "src/trkg4_prepare_runtime.m"]}


def inventory(root):
    paths = [root / CT / f"fem_h{h}" / name for h in LEVELS for name in NEEDED]
    paths.extend(root / CT / f"mesh_h{h}.msh" for h in LEVELS)
    paths.extend(root / CT / name for name in ("contacts.local.json", "fem_contacts.local.json",
                                               "body_embedded_arms_370mm.stl", "geometry.local.json"))
    paths.extend(root / PAIR / name for name in ("plan.local.json", "observations.local.csv",
                                                "h6/forward_results.local.json"))
    paths.extend(root / PAIR / folder / "002_1x1.local.json"
                 for folder in ("h6", "h6_connected_only", "h4_control", "h3_control"))
    for h in LEVELS:
        paths.extend(sorted((root / CT / f"fem_h{h}").glob("prepared*.mat")))
    return {p.relative_to(root).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) if p.is_file()
            else None for p in paths}


def confirm_pair(plan, scene):
    check(plan["frequency_hz"] == 100000 and plan["subject"] == "georg"
          and plan["schema"] == "georg_paired_montages_v1" and plan["excitation_scenario"] == "own_drive"
          and plan["diameter_mm"] == 5 and abs(plan["nominal_area_mm2"]-np.pi*2.5**2) < 1e-12
          and abs(plan["contact_impedance_ohm_m2"]-2.5e-7*.05/(np.pi*.01**2/4)) < 1e-17,
          "Условия парного расчёта")
    r = single(r for r in plan["scenarios"] if r["id"] == "002_1x1")
    check(r["record_id"] == RID and r["variant"] == "1x1" and r["family"] == "lateral"
          and r["size_mm"] == 140 and r["channel_roles"] == {"1": "ttrkg", "2": "lateral"}
          and r["drive_ports"] == [[1, 4], [2, 3], [5, 8], [6, 7]]
          and r["variant_is_confirmed"] and not r["lateral_pose_is_fitted"] and not r["geometry_is_measured"]
          and r["physical_arm_positions_unchanged"]
          and [len(g) for g in r["groups_mm"]] == [1]*8, "Запись, размер, группа или полярность")
    pts = np.vstack([np.vstack(r["groups_mm"]), r["inactive_arm_contacts_mm"]])
    check(pts.shape == (16, 3) and np.isfinite(pts).all() and len(np.unique(pts, axis=0)) == 16,
          "Число площадок или координаты")
    # Сравнение на уровне точности записи чисел, используются только исходные точки плана.
    np.testing.assert_allclose(pts, scene["centres_mm"], rtol=0, atol=1e-8)
    return pts


def prepare(root, run, info):
    missing = [k for k, v in info.items() if not v and (k.startswith(f"{CT}/fem_h")
                                                       or k == f"{PAIR}/plan.local.json")]
    check(not missing, "Нет входов 33.25. MATLAB не вызван.\n" + "\n".join(missing))
    raw = raw_record()
    code = verify_code()
    scene = archived_scene()
    pair = root / PAIR / "plan.local.json"
    plan = obj(pair)
    points = confirm_pair(plan, scene)
    ref_path = Path(plan["reference_materials_file"])
    check(Path(plan["model_directory"]) == Path("output/exploratory") / CT and
          ref_path in [Path(plan["model_directory"]) / f"fem_h{h}" / NEEDED[-1] for h in LEVELS],
          "Ссылка парного плана на опорную сетку 33.25")
    declared = root / CT / ref_path.parent.name / ref_path.name
    result = dict(record=RID, frequency_hz=100000, mode="replay", status=STATUS, code=code,
                  pair_sha256=sha(pair), txt_sha256=raw["txt_sha256"], centres_mm=points.tolist(),
                  area_mm2=plan["nominal_area_mm2"], z_contact=plan["contact_impedance_ohm_m2"],
                  rho=obj(declared)["rho_ohm_m"], reference_materials_sha256=sha(declared),
                  levels=[], historical_files=info)
    limits.classify(result["rho"], mode="primary", frequency_hz=100000, device="Scorpion")
    # Файлы могут быть восстановлены в другом каталоге. Принимаются только те же байты.
    def source(r):
        old = Path(r["path"])
        candidates = [old]
        if "exploratory" in old.parts:
            candidates.insert(0, root.joinpath(*old.parts[old.parts.index("exploratory")+1:]))
        return next((p for p in candidates if p.is_file() and sha(p) == r["sha256"]), None)
    # Хэш пары в сохранённом ответе, если ответ доступен.
    for path in (root / PAIR).glob("*/002_1x1.local.json"):
        old = obj(path)
        check(old["identity"]["input_sha256"] == sha(pair), "Иной план в сохранённом ответе")
    inputs = {}
    for r in plan["sources"]:
        name = Path(r["path"]).name
        if name in ("fem_contacts.local.json", "contacts.local.json"):
            check(source(r) is not None, f"Нет исходных точек {name}")
            inputs[name] = obj(source(r))
    deps = {Path(r["path"]).name: r["sha256"] for r in plan["sources"]}
    check({"fem_contacts.local.json", "contacts.local.json"} <= deps.keys(), "Источники контактов")
    from scorpion_protocol import arm_groups
    records = {r["id"]: r["groups_mm"] for r in inputs["fem_contacts.local.json"]["scenarios"]}
    arms = np.vstack(records["TTRKG_1x1"])
    np.testing.assert_allclose(arms, np.vstack(arm_groups(inputs["contacts.local.json"], {"variant": "1x1"})),
                               atol=1e-8, rtol=0)
    all_pads = np.unique(np.vstack(records["TTRKG_1x4"] + records["TTRKG_2x2"]), axis=0)
    idle = all_pads[np.linalg.norm(all_pads[:, None]-arms, axis=2).min(axis=1) > 1e-8]
    np.testing.assert_array_equal(points, np.vstack([arms, np.vstack(records["reference_140_lateral"][4:]), idle]))
    result["unavailable_pair_sources"] = [Path(r["path"]).name for r in plan["sources"] if not source(r)]
    original = {}
    for h in LEVELS:
        folder = root / CT / f"fem_h{h}"
        model = obj(folder / NEEDED[0])
        check(model["schema"] == "georg_shared_ct_fem_v1" and model["subject_alias"] == "georg"
              and model["frequency_hz"] == 100000 and model["interior_target_mm"] == h
              and model["integration_rules"] == [256, 1024] and model["contact_edge_target_mm"] == .7
              and tuple(model["material_order"]) == limits.MATERIALS and model["all_tetrahedra_positive"]
              and model["conforming_boundary_verified"] and model["refinement_preserves_total_volume"]
              and model["contact_impedance_ohm_m2"] == result["z_contact"]
              and "parent_directory" not in model and "numerical_quadrature_points" not in model,
              f"Сетка или правила интегрирования h{h}")
        ref = obj(folder / NEEDED[-1])
        check(sha(folder / NEEDED[-1]) == sha(declared) and ref["frequency_hz"] == 100000
              and tuple(ref["materials"]) == limits.MATERIALS
              and tuple(ref["rho_ohm_m"]) == limits.anchor, "Параметры 100 кГц")
        source_map = {Path(r["path"]).name: r["sha256"] for r in model["sources"]}
        check(source_map["fem_contacts.local.json"] == deps["fem_contacts.local.json"], "Версия контактов")
        for key in [NEEDED[-1], "body_embedded_arms_370mm.stl", "geometry.local.json", "fem_contacts.local.json",
                    "lung.nii.gz", "heart.nii.gz", "fat.nii.gz", "bone.nii.gz", "static_ct.nii.gz"]:
            check(original.setdefault(key, source_map[key]) == source_map[key], f"Изменён вход {key}")
        for key in NEEDED[1:]:
            check(sha(folder / key) == source_map[key], f"Не совпала сумма {key}")
        dims = {k: shape for k, shape, _ in whosmat(folder/"mesh.mat")}
        sizes = [model["nodes"], model["tetrahedra"]]
        check(dims["nodes_mm"] == (sizes[0], 3) and dims["elems"] == (sizes[1], 4)
              and dims["boundary"][1] == 3, "Размерность сетки")
        if h != 3:
            check(sizes == scene["size_h6_h4"][LEVELS.index(h)], "Размерность исторической сетки")
        for key in NEEDED[2:4]:
            check(single(dim for k, dim, _ in whosmat(folder / key) if k == "fractions") == (sizes[1], 5),
                  "Размерность долей")
        result["levels"].append(dict(h=h, nodes=sizes[0], tets=sizes[1], plan_sha256=sha(folder/NEEDED[0])))
    # Копии нужны, поскольку штатная сборка матриц пишет кэш рядом с входами.
    for level in result["levels"]:
        tag = "fem_h" + str(level["h"])
        src, dst = root / CT / tag, run / tag
        dst.mkdir()
        for key in NEEDED[1:]:
            shutil.copyfile(src / key, dst / key)
            check(sha(dst / key) == sha(src / key), "Копия изменилась")
        model = obj(src / NEEDED[0])
        for r in model["sources"]:
            resolved = source(r)
            check(resolved is not None, f"Нет исходного файла с требуемой суммой {Path(r['path']).name}")
            key = Path(r["path"]).name
            r["path"] = str(dst / key if key in NEEDED[1:] else resolved)
        write_json(dst / NEEDED[0], model)
        level["staged_plan_sha256"] = sha(dst / NEEDED[0])
    return result


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def matlab_job(run):
    """Отдельная группа процессов Windows. Не подключается к открытым сеансам MATLAB."""
    import win32api
    import win32event
    import win32job
    import win32process
    job = win32job.CreateJobObject(None, "replay002-" + uuid.uuid4().hex)
    kind = win32job.JobObjectExtendedLimitInformation
    cfg = win32job.QueryInformationJobObject(job, kind)
    cfg["BasicLimitInformation"]["LimitFlags"] = (win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
                                                   win32job.JOB_OBJECT_LIMIT_JOB_MEMORY)
    cfg["JobMemoryLimit"] = 10_000_000_000
    win32job.SetInformationJobObject(job, kind, cfg)
    check(0 < win32job.QueryInformationJobObject(job, kind)["JobMemoryLimit"] <= 10_000_000_000,
          "Ограничение памяти не применилось")
    exe = shutil.which("matlab")
    check(exe and os.name == "nt", "Ожидается MATLAB для Windows")
    local = str(HERE).replace("'", "''")
    args = [exe, "-wait", "-nosplash", "-singleCompThread", "-sd", str(run),
            "-logfile", str(run / "matlab.log"), "-batch", f"addpath('{local}'); replay002"]
    env = dict(os.environ, TEMP=str(run), TMP=str(run))
    started = time.monotonic()
    proc, thread, _, _ = win32process.CreateProcess(
        exe, subprocess.list2cmdline(args), None, None, False, 0x08000004, env, str(run),
        win32process.STARTUPINFO())  # CREATE_NO_WINDOW | CREATE_SUSPENDED
    try:
        try:
            win32job.AssignProcessToJobObject(job, proc)
        except Exception:
            win32process.TerminateProcess(proc, 1)
            raise
        win32process.ResumeThread(thread)
        if win32event.WaitForSingleObject(proc, 350000) != win32event.WAIT_OBJECT_0:
            win32job.TerminateJobObject(job, 2)
            raise TimeoutError("Превышено 350 с")
        usage = dict(elapsed_s=time.monotonic()-started, exit_code=win32process.GetExitCodeProcess(proc),
                     peak_job_bytes=win32job.QueryInformationJobObject(job, kind)["PeakJobMemoryUsed"])
        write_json(run/"usage.local.json", usage)
        print(usage)
        check(usage["exit_code"] == 0, "См. журнал отдельного запуска MATLAB")
    finally:
        for handle in (thread, proc, job):
            win32api.CloseHandle(handle)


def summarize(run):
    reference, _ = historical()
    actual, deltas = {}, []
    for h in LEVELS:
        row = obj(run / f"h{h}.local.json")
        check(row["record"] == RID and row["h"] == h and row["frequency_hz"] == 100000
              and row["normalization_A"] == 1 and row["floating"] == 8
              and row["contact_qc_passed"] and not row["quantitative_inversion_allowed"], "Условия повтора")
        for ch, (i, j) in enumerate([(1, 0), (3, 2)], 1):
            t = row["T1024"][i][j]
            check(np.isfinite(t), "Пропуск импеданса")
            actual[h, ch] = t
            q = metric(row["T256"][i][j], t, .001)
            deltas.append(dict(h=h, channel=ch, historical_ohm=reference[h, ch],
                               replay_minus_historical_ohm=t-reference[h, ch], **q))
    for name, rows in [("comparison.csv", mesh_rows(actual)), ("quadrature.csv", deltas)]:
        with (run / name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(csv_text(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=X, help="Каталог output/exploratory из архива 33.25")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--matrices", action="store_true", help="Только тождества матриц 33.29, без решения")
    modes.add_argument("--solve-reviewed-002", action="store_true", help="Повтор показанной пары 002")
    args = parser.parse_args()
    root = args.root.resolve()
    info = inventory(root)
    if not (args.solve_reviewed_002 or args.matrices):
        for file, value in info.items():
            print(value["bytes"] if value else "нет", file)
        return
    if args.solve_reviewed_002 and any(not v for k, v in info.items() if k.startswith(f"{CT}/fem_h")
                                      or k == f"{PAIR}/plan.local.json"):
        raise SystemExit("Нет полного набора входов 33.25. MATLAB не запущен.")
    run = PRIVATE / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True, exist_ok=False)
    check(run.resolve().is_relative_to(PRIVATE.resolve()), "Рабочий каталог")
    if args.matrices:
        from nested import BASE, INHERITED, FINE, caches
        data = [obj(E / f"{n}_selected_v1.local.json") for n in
                ("coarse_forward", "fine_inherited", "fine_remapped")]
        files = caches(data)
        request = dict(mode="matrices", dirs=list(map(str, (BASE, INHERITED, FINE))),
                       caches=[files[f.name] for f in (BASE, INHERITED, FINE)], status=STATUS)
    else:
        request = prepare(root, run, info)
    request["matlab_root"] = str(M)
    request["script_sha256"] = sha(HERE/"replay002.m")
    write_json(run/"request.local.json", request)
    print(run, flush=True)
    matlab_job(run)
    if args.solve_reviewed_002:
        summarize(run)
    else:
        print(obj(run / "matrices.local.json"))


if __name__ == "__main__":
    main()
