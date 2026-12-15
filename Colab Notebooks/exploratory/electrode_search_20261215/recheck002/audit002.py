"""ЭС1.5. Воспроизвести сравнения 002. Запуск MATLAB здесь отсутствует."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import zipfile

import numpy as np

from evidence import (NB, ROOT, PRIVATE, HERE, V, M, X, Q, RID, HASHES, STATUS, archived_scene,
                      array, book, check, csv_text, historical, limits, mesh_rows, metric,
                      obj, plot, raw_record, read, real, save, sha, single, tables, traces)
import nested
from replay002 import inventory, verify_code


def close(a, b, atol=1e-12):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)


def archives():
    root = NB / ".notebook-runs/archive_20261214"
    catalog = root / "results/catalog.csv"
    # Сумма описи Z, проверенная прямым чтением 15.12.
    check(sha(catalog) == "66135cbbe2456f30960b44c64f239059cadef4fb372d352a96d8d3da1620f59f", "Опись Z")
    entries = list(csv.DictReader(io.StringIO(read(catalog))))
    for n in ("33.25", "33.29", "33.30", "33.31"):
        f = book(n, "md")
        check(sha(f) == single(r["sha256"] for r in entries if ROOT / r["repository_path"] == f), n)
    files, copies = [], []
    for path in sorted((root / "additional").glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            files.extend(archive.namelist())
            for n in ("20.20", "33.25", "33.29", "33.30", "33.31"):
                html = book(n, "html")
                member = html.relative_to(ROOT).as_posix()
                if member in archive.namelist():
                    with archive.open(member) as stream:
                        check(hashlib.file_digest(stream, "sha256").hexdigest() == sha(html), n)
                    copies.append(n)
    bitrix = ROOT.parent / "Архив_20261214/final.local.csv"
    old = list(csv.DictReader(io.StringIO(read(bitrix)))) if bitrix.is_file() else []
    paths = files + [i["repository_path"] for i in entries] + [i["rel"] for i in old]
    terms = ["georg_paired_montages_20261012", "georg_ct_model_20261011", "002_1x1.local.json"]
    return dict(catalog_entries=len(entries), archive_members=len(files), html_verified=copies,
                bitrix_paths=len(old), matching_paths=[p for p in paths if any(t in p for t in terms)])


def controls_6mm(z, medians):
    nb = obj(book("33.25"))
    r = obj(V / "reviews/2026-10-13_georg_equipment_and_literature_FEM_review.json")
    check(sha(book("33.27")) == single(i["sha256"] for i in r["reader_artifacts"]
                                     if i["name"] == book("33.27").name), "Версия 33.27")
    # Только две диаграммы прямого сравнения со «Скорпионом». Другие приборы не используются.
    other = {}
    with book("33.27").open(encoding="utf-8-sig") as src:
        for line in src:
            if "Глубокий вдох · ТТРКГ" not in line or "Plotly.newPlot(" not in line:
                continue
            ch = 2 if "Боковая сборка: КТ" in line else 1
            for t in traces(json.loads(line.strip().rstrip(","))):
                if not t.get("name", "").endswith("1×1") or not t.get("customdata"):
                    continue
                for j, info in enumerate(t["customdata"]):
                    if info != ["002", 140]:
                        continue
                    state = "inhale" if "вдох" in t["name"] else "exhale"
                    close(array(t["x"])[j], medians[state][ch-1])
                    check(array(t["y"])[j] == z[6, ch], "Повтор значения 6 мм в 33.27")
                    other[ch, state] = True
    check(len(other) == 4 and r["scientific"]["probe_frequency_hz"] == 100000
          and tuple(r["scientific"]["rho_ohm_m"]) == limits.anchor, "Сопоставление опорной точки")
    main = single(t for t in tables(nb, 4) if "BEI-канал" in t[0])
    pads = single(tables(nb, 6))
    result = []
    for ch in [1, 2]:
        base = single(r for r in main[1:] if r[0].startswith("002 ") and int(r[2]) == ch)
        pad = single(r for r in pads[1:] if r[0].startswith(base[1]))
        start, end = z[6, ch], z[4, ch]
        check(float(f"{start:.5g}") == real(base[5]) == real(pad[1]) and base[7] == "Да",
              "Проверка 6 мм")
        for i, state in enumerate(("inhale", "exhale"), 3):
            check(float(f"{medians[state][ch-1]:.5g}") == real(base[i]), "Таблица измерений 33.25")
        q, dp = real(base[6]), real(pad[3])
        check(float(f"{start+dp:.5g}") == real(pad[2]), "Контроль неподключённых площадок")
        tol = .02 + .001*abs(start)
        result.append(dict(channel=ch, quadrature_abs_ohm_rounded=q, q_tolerance_ohm=tol,
                           quadrature_passed=q <= tol, no_pads_minus_full_ohm_rounded=dp,
                           pads_over_mesh_abs=abs(dp/(end-start)), q_over_mesh_abs=abs(q/(end-start))))
    return result


def same_mesh_30(nb, measurement):
    # В графике хранятся |ΔZ| и допуски без округления. Знаки сверяются по таблице уровней.
    table = single(tables(nb, 60))[1:]
    columns = np.array([[real(x) for x in row[1:]] for row in table]).T
    fit = plot(nb, 57)
    close(np.column_stack([array(fit[k]["y"]) for k in (0, 2)]).ravel(), measurement)
    remapped = np.column_stack([array(fit[k]["y"]) for k in (1, 3)]).ravel()
    close(columns[4], remapped, 5.01e-7)
    num = plot(nb, 74)
    delta = []
    for tr, (left, right) in zip(num[:3], [(2, 3), (3, 4), (2, 4)], strict=True):
        check([r[0] for r in table] == tr["x"], "Порядок наблюдений 33.30")
        ad, tol = array(tr["customdata"]).T
        close(ad/tol, array(tr["y"]))
        approx = columns[right]-columns[left]
        check(np.all(abs(approx) > 1e-6), "Знак неразличим при округлении")
        close(abs(approx), ad, 1.01e-6)
        close(.02+.005*abs(columns[right]), tol, 2.51e-9)
        delta.append(np.sign(approx)*ad)
    close(delta[0]+delta[1], delta[2])
    triple = np.array([remapped-delta[2], remapped-delta[1], remapped])
    for tr, i in zip(num[:3], [1, 2, 2], strict=True):
        close(.02+.005*abs(triple[i]), array(tr["customdata"])[:, 1])
    wire = single(tables(nb, 42))[1:]
    check(all(i[0].startswith("002 ") and i[1] == "Нет" and real(i[4]) == 0 for i in wire[:2]),
          "Проверка 007–010")
    close([real(t[2]) for t in wire[:2]], triple[0, :2], 5.01e-11)
    check(all(r[2:4] == ["16", "16"] for r in single(tables(nb, 76))[1:] if r[1] == "002"),
          "Покрытие 33.30")
    return triple


def later(log, medians, z29):
    rows = []
    exp = np.asarray(obj(nested.E / "coarse_forward_selected_v1.local.json")["target_Z_ohm"])
    def add(series, code, left, right, relative=.005, ratio=None):
        ratio_check = abs(right-left)/(.02+relative*abs(right))
        if ratio is not None:
            if series == "33.29" and code == "patches":
                close((right-left)/(.02+relative*abs(right)), ratio)
            else:
                close(ratio_check, ratio)
        for i, phase in enumerate(["inhale", "exhale"]):
            rows.append(dict(series=series, state=phase, comparison=code, **metric(left[i], right[i], relative)))
        return int(np.sum(ratio_check > 1))

    def separated(series, z, graph):
        pairs = [(0, 1, "space"), (1, 2, "fractions"), (0, 2, "space_fractions"),
                 (2, 3, "patches"), (3, 4, "quadrature"), (4, 5, "seed")]
        counts = {}
        for j, (a, b, what) in enumerate(pairs):
            if b >= len(z):
                break
            counts[what] = add(series, what, z[a], z[b], .001 if j >= 4 else .005,
                               array(graph[j]["y"]))
        if len(z) >= 4:
            counts["space_fractions_patches"] = add(series, "space_fractions_patches", z[0], z[3])
        return counts

    b = obj(book("33.29"))
    log["failed_29"] = separated("33.29", z29, plot(b, 18)[:3]+plot(b, 20)[:1])
    close(np.column_stack([array(plot(b, 26)[k]["y"]) for k in (1, 3)]).ravel(), z29[2])
    full29 = single(tables(b, 22))[1:]
    close([[real(c) for c in r[1:5]] for r in full29],
          np.column_stack([z29[1]-z29[0], z29[2]-z29[1], z29[2]-z29[0], z29[3]-z29[2]]), 5.01e-5)
    b = obj(book("33.30"))
    z30 = same_mesh_30(b, exp)
    log["failed_30"] = separated("33.30", z30, plot(b, 74))
    plot_30, contacts_30 = plot(b, 74)[2], plot(b, 82)[0]
    patch30 = array(contacts_30["y"])
    log["failed_30"]["patches"] = int(np.sum(patch30 > 1))
    log["patch_relative_30"] = patch30[:2].tolist()
    check(list(log["failed_30"].values()) == [4, 4, 24, 6], "Статус 33.30")
    b = obj(book("33.31"))
    num = plot(b, 24)
    levels = plot(b, 27)
    labels = levels[2]["x"]
    check(all(t["x"] == labels for t in levels[2:]+num[:16]) and
          all(t.startswith("002 · 140 мм · продольная") for t in labels[:2]), "Порядок 33.31")
    measured = np.column_stack([array(t["y"]) for t in levels[:2]]).ravel()
    close(measured, exp)
    close(measured[:2], [medians[s][1] for s in ("inhale", "exhale")])
    series = np.array([array(t["y"]) for t in levels[2:]])
    z31 = series[:6]
    log["failed_initial_31"] = separated("33.31_initial", z31, num[:6])
    values = np.vstack((measured, series))
    dif = values[:, 1::2]-values[:, ::2]
    close(dif, np.array([array(t["y"]) for t in plot(b, 30)[:-1]]))
    rmse = np.sqrt(np.mean((values-measured)**2, axis=1))
    signs = np.sum(np.sign(dif) != np.sign(dif[0]), axis=1)
    summary = single(tables(b, 32))[1:]
    close(rmse[-3:], [real(r[1]) for r in summary], 5.01e-10)
    close(signs[-3:], [int(r[-1]) for r in summary])
    coverage = [r for r in single(tables(b, 12))[1:] if r[1] == RID]
    check(len(coverage) == 2 and all(r[2] == "16" and r[4:] == ["0", "100,000000", "Да"]
                                     for r in coverage), "Покрытие 33.31")
    log["late31"] = dict(coverage_faces=[int(r[3]) for r in coverage], rmse_ohm=rmse[-2:].tolist(),
                         mismatched=int(signs[-1]), target_Z_ohm=series[-1, :2].tolist(),
                         target_exhale_minus_inhale_ohm=float(dif[-1, 0]),
                         measured_exhale_minus_inhale_ohm=float(dif[0, 0]))
    # На целевой сетке опубликованы модули отношений. Из них нельзя произвольно выбирать знак.
    ratios = []
    for i, key in enumerate(("space", "fractions", "space_fractions", "patches", "quadrature",
                             "seed", "nested_seed1", "nested_seed2")):
        for pos, condition in [(0, "initial"), (8, "target")]:
            r = array(num[pos+i]["y"])
            check(r.shape == (24,) and np.all((r >= 0) & (r <= 1)), "Допуски 33.31")
            ratios.append(dict(point=condition, comparison=key, inhale_002=r[0],
                               exhale_002=r[1], max_24=r.max(), failures=int((r > 1).sum())))
    bounds = []
    for label, totals, patches in [("33.30", plot_30, contacts_30), ("33.31_target", num[10], num[11])]:
        check(totals["x"] == patches["x"] and all(x.startswith("002 ") for x in totals["x"][:2]),
              "Разные пробы в сравнении площадок")
        # A → B → D, где B и D различаются лишь контактными гранями.
        # |T(B)/T(D) - 1| <= 0.005 v при v = |D-B|/T(D).
        u, v = array(totals["y"]), array(patches["y"])
        low = np.maximum(0, abs(u-v)-.005*u*v)
        high = u+v+.005*u*v
        check(np.all(low[:2]>1) if label=="33.30" else np.all(high<=1), "Границы общего сравнения")
        for i, state in enumerate(("inhale", "exhale")):
            bounds.append(dict(series=label, state=state, space_fractions_ratio=u[i], patches_ratio=v[i],
                               total_ratio_min=low[i], total_ratio_max=high[i]))
    return rows, ratios, bounds


def mask_test(scene):
    import contextlib
    import gzip
    import nibabel as nib
    from scipy import ndimage as ndi
    # Используется только функция выделения маски. Плагины обработки поверхностей не нужны.
    with contextlib.redirect_stdout(io.StringIO()):
        from georg_ct_model import body_mask, SEG
    sha(M / "tools/georg_ct_model.py")
    qc = obj(Q / "geometry_v5/contour_qc.local.json")
    check(sha(M / "tools/georg_quality_contour.py") == qc["producer_sha256"], "Версия замыкания")
    raw = SEG / "static_ct.nii.gz"
    closed = Q / "geometry_v5/body_mask.nii.gz"
    check(sha(raw) == qc["ct_sha256"] and
          sha(closed) == "312029de33d8d9b98a41c193887250631d721c7998a82d497cd55831947e8718", "КТ У2")
    empty = np.full((17, 17, 5), -1000, dtype=np.int16)
    try:
        body_mask(empty)
    except ValueError as exc:
        check("no above-threshold" in str(exc), "Проверка пустого входа")
    else:
        raise AssertionError("Принята полностью пустая КТ")
    empty[3:14, 3:14, 1:4] = empty[8, 8, 0] = 100
    check(body_mask(empty)[0].sum(axis=(0, 1)).tolist() == [0, 109, 109, 109, 0], "Пустые края")
    image = nib.load(raw)
    actual = nib.load(closed)
    close(image.affine, actual.affine)
    before, _ = body_mask(np.asanyarray(image.dataobj))
    areas = before.sum(axis=(0, 1))
    check(len(areas) == 280 and min(areas) > 0, "Пустой срез в КТ У2")
    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb", mtime=0, compresslevel=1) as gz:
        nib.Nifti1Image(before.astype(np.uint8), image.affine).to_stream(gz)
    digest = hashlib.sha256(compressed.getvalue()).hexdigest()
    check(digest == qc["source_body_mask_sha256"], "Не воспроизведена исходная маска")
    after = ndi.binary_closing(np.pad(before, 2), structure=ndi.generate_binary_structure(3, 1))[2:-2, 2:-2, 2:-2]
    cells = np.argwhere(after != before)
    check(np.array_equal(after, np.asanyarray(actual.dataobj)) and (after >= before).all()
          and len(cells) == qc["changed_voxels"] == qc["added_voxels"], "Отличается замыкание")
    xyz = nib.affines.apply_affine(np.diag([-1, -1, 1, 1]) @ image.affine, cells)
    d = np.linalg.norm(xyz[:, None]-np.array(scene["centres_mm"]), axis=2).min(axis=0)
    return dict(nonempty=len(areas), minimum_voxels=int(min(areas)), original=int(before.sum()),
                before_sha256=digest, closed=int(after.sum()), added=len(cells), nearest_mm=d.tolist())


def operators(an):
    # Берётся именно выполненный 15.12 опыт. Чтение протокола не запускает MATLAB.
    run = PRIVATE / "20261215_161946_275899"
    job = obj(run / "request.local.json")
    q = obj(run / "matrices.local.json")
    usage = obj(run / "usage.local.json")
    folders = [nested.BASE, nested.INHERITED, nested.FINE]
    check(job["mode"] == q["mode"] == "matrices" and job["script_sha256"] == sha(HERE/"replay002.m")
          and job["caches"] == [an["caches"][f.name] for f in folders] and q["passed"]
          and q["rules"] == [1024, 4096] and q["node_counts"] == [605573, 829578]
          and not q["system_solved"] and not q["new_electrical_solutions"]
          and usage["exit_code"] == 0 and usage["elapsed_s"] <= 350
          and usage["peak_job_bytes"] <= 10_000_000_000, "Сеанс MATLAB или входы")
    g, remap = [np.asarray(q[k]) for k in ("galerkin_relative", "remapped_relative")]
    check(g.shape == remap.shape == (2, 5) and np.max(g) < 1e-10
          and np.max(q["cancellation_relative"]) < 1e-10 and np.max(remap[:, 1:4]) == 0
          and np.min(remap[:, [0, 4]]) > 0 and q["max_coord_error_mm"] < 1e-9, "Контроль матриц")
    rows = [dict(points=count, material=key, galerkin_relative=g[i, j], remapped_relative=remap[i, j])
            for i, count in enumerate(q["rules"]) for j, key in enumerate(limits.MATERIALS)]
    return dict(control=q, usage=usage), rows


def run(write):
    obs = raw_record()
    medians = obs["medians_ohm"]
    scene = archived_scene()
    history, control = historical()
    primary = mesh_rows(history, control)
    six = controls_6mm(history, medians)
    for r in primary[:4]:
        # Условная нижняя граница при одновременной смене обеих квадратур в пределах их допусков.
        a, b = r["left_ohm"], r["right_ohm"]
        qa, qb = .02+.001*abs(a), .02+.001*abs(b)
        check(abs(b-a)-qa-qb > .02+.005*(abs(b)+qb), "Граница по квадратурам")
    an, out = nested.run(scene, medians)
    log = dict(status=STATUS, observations=obs, scene=scene, archived=archives(), models=inventory(X),
               old_code=verify_code(), nested=an, rho_status=limits.classify(limits.anchor,
                     mode="primary", frequency_hz=100000, device="Scorpion"), new_electrical_solutions=0)
    rows, ratios, bounds = later(log, medians, out)
    log["mask"] = mask_test(scene)
    log["matrix"], matrices = operators(an)
    check(sha(PRIVATE / "002.png") == "238108ee5ab6a80a1ff9bf9eb6ccbb30536ef575a406b3a583f03610c15726e9",
          "Сверить лист с исходными точками")
    for path in [HERE.parent / "geometry" / name for name in ("prepare_view.py", "landmarks.py")]:
        sha(path)
    for f in [*HERE.glob("*.py"), *HERE.glob("*.m"), M/"configs/tissue_literature_v2.json",
              V/"scorpion_protocol.py", V/"scorpion_qc.py", V/"lateral_pilot.py",
              V/"build_georg_paired_preflight_report.py", V/"build_georg_convergence_report.py",
              V/"build_georg_contact_continuation_report.py",
              Path(limits.__file__), M/"tools/georg_quality_comparison.py", M/"tools/georg_quality_contact_variant.py"]:
        sha(f)
    log["versions"] = dict(python=platform.python_version(), numpy=np.__version__)
    log["sha256"] = {str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f): h
                     for f, h in sorted(HASHES.items())}
    for path, data in [("mesh.csv", primary), ("auxiliary.csv", six), ("later.csv", rows),
                       ("ratios31.csv", ratios), ("operators.csv", matrices), ("bounds.csv", bounds)]:
        save(HERE / path, csv_text(data), write)
    save(PRIVATE / "audit.local.json", json.dumps(log, ensure_ascii=False, indent=2,
                                                 sort_keys=True, allow_nan=False)+"\n", write)
    print("002", len(primary), "сравнений с учётом крайних сеток. Отказов по протоколу",
          sum(not r["passed"] for r in primary[:4]), "из 4.")
    print("33.29–33.31", len(rows), "знаковых разностей,", len(ratios), "рядов отношений.")
    print("Файлов с SHA-256", len(HASHES), "Новых электрических решений нет.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="Создать только отсутствующие файлы")
    run(cli.parse_args().write)
