"""E04. Перенос готовой индивидуальной маски жира в две сетки с общим порядком элементов.

Из этой папки: python -B fat_map.py
Зависимости: NumPy, SciPy, NiBabel. Каталог КТ указан в e04fat/source.local.json
(ключ ct_root, каталог с input, anatomy и qc). Для STL сначала проверяется копия
в arc, при её отсутствии используется путь из arc/sources.local.json.
Публичные результаты — только агрегаты. После первого запуска fat.mat читается
и проверяется, но не перезаписывается.

Источник геометрии: replay_mesh.m и pstl_load.m из сохранённого расчёта.
КТ: статическая серия из проекта SPJ. Порядок индексов и преобразование LPS → RAS
описаны в cardiac_4d_segmentation/spj_static_series_to_nifti.py, строки 141–172.
STL не содержит идентификатора пространственной системы. Проверяем соответствие
LPS в мм исходного тома по четырём SHA-256, масштабу, анатомии и плотностям КТ.
Ни оптимизации позы, ни повторной сегментации нет. Контрольные смещения не
входят в преобразование. Исходная автоматическая маска требует экспертной проверки.
"""
import csv
import hashlib
import io
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.io import loadmat, savemat, whosmat

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / ".notebook-runs" / HERE.parent.name
ARC = RUN / "arc"
PRIVATE = RUN / "e04fat"
LABELS = ["background", "blood", "bones", "lungs_ventral", "lungs_dorsal"]
INPUTS = {
    "ct": "input/phase_00.nii.gz",
    "fat": "anatomy/products/fat_in_scan_fov.nii.gz",
    "subcutaneous": "anatomy/raw_tissue_types/subcutaneous_fat.nii.gz",
    "torso": "anatomy/raw_tissue_types/torso_fat.nii.gz",
    "lungs": "anatomy/products/lungs.nii.gz",
    "bones": "anatomy/products/bones_in_scan_fov.nii.gz",
    "body": "anatomy/products/body_in_scan_fov.nii.gz",
    "blood": "cardiac_products/phase_00/blood_pool.nii.gz",
}
M_TO_RAS = np.diag([-1000., -1000., 1000., 1.])


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources():
    root = Path(read_json(PRIVATE / "source.local.json")["ct_root"])
    manifest = read_json(RUN / "inputs.local.json")
    stl_sources = read_json(ARC / "sources.local.json")
    inv = read_json(root / "qc/manual_stl_inventory.json")["items"]
    manual = {r["label"]: r for r in inv}
    hashes = {}
    for key, name in (("torso", "soft_tissue"), ("lungs", "lungs"),
                      ("blood", "blood_pool"), ("bones", "bones")):
        file = key + ".stl"
        path, size, expected = stl_sources[file]
        target = ARC / file
        if not target.is_file():
            target = Path(path)
        check(target.is_file() and target.stat().st_size == size, "STL отсутствует или изменён размер: " + key)
        hashes[file] = digest(target)
        check(hashes[file] == expected == manifest[file]["sha256"] == manual["manual_"+name]["sha256"],
              "Несовпадение поверхности " + key)
    conv = read_json(root / "input/conversion_manifest.json")
    qc = read_json(root / "qc/static_segmentation_qc.json")["source"]
    check(conv["phase_count"] == 1 and conv["status"] == "static_embedded_ct_not_4d"
          and str(conv["source_series_number"]) == str(qc["series_number"]) == "303",
          "Несовпадение исходной серии КТ")
    phase = conv["phases"][0]
    meta = read_json(root / "anatomy/manifest.json")
    product = meta["products"]["fat_in_scan_fov"]
    check(set(product["source_classes"]) == {"subcutaneous_fat", "torso_fat"}
          and product["nifti"] == Path(INPUTS["fat"]).name, "Неожиданный состав маски")
    images = {}
    for key, name in INPUTS.items():
        path = root / name
        hashes[key] = digest(path)
        v = nib.load(path)
        q, qc_code = v.get_qform(coded=True)
        s, sc_code = v.get_sform(coded=True)
        check(qc_code == sc_code == 1 and np.allclose(q, s, atol=1e-5, rtol=0),
              "Несогласованные qform/sform " + key)
        if key == "ct":
            affine = s
            check(nib.aff2axcodes(s) == ("P", "L", "S") and list(v.shape) == [512, 512, 265]
                  and np.allclose(v.header.get_zooms(), phase["voxel_spacing_mm"], atol=1e-6, rtol=0),
                  "Неожиданные оси КТ или шаг в мм")
        check(np.array_equal(affine, s) and list(v.shape) == phase["shape"] == qc["shape"],
              "Иная решётка " + key)
        data = np.asanyarray(v.dataobj)
        if key == "ct":
            check(data.min() == phase["intensity_min_hu"] and data.max() == phase["intensity_max_hu"],
                  "Диапазон КТ не совпал с паспортом")
        else:
            check(data.dtype == np.uint8 and data.max() == 1, "Не бинарная маска " + key)
        images[key] = data
    check(np.array_equal(images["fat"], images["subcutaneous"] | images["torso"])
          and images["fat"].sum() == product["voxel_count"] == 1387158,
          "Маска не совпадает с объединением исходных классов")
    return images, affine, hashes, manual["manual_soft_tissue"]["bounds_mesh_units"]


def mesh(hashes, bounds):
    hashes["regions.mat"] = digest(ARC / "regions.mat")
    fm = loadmat(ARC / "regions.mat", simplify_cells=True)["fm"]
    nodes, elems = fm["nodes"], fm["elems"]
    check(nodes.shape == (95366, 3) and elems.shape == (442470, 4)
          and elems.min() == 1 and elems.max() == len(nodes)
          and list(fm["mat_idx_labels"]) == LABELS, "Неожиданная сетка")
    check(np.allclose(1000*np.stack([nodes.min(0), nodes.max(0)]), bounds, atol=1e-3, rtol=0),
          "Границы сетки в метрах не согласуются с STL в мм")
    labels = np.zeros((len(elems), len(LABELS)), dtype=bool)
    for i, ids in enumerate(fm["mat_idx"]):
        labels[np.asarray(ids, dtype=int)-1, i] = True
    check(np.all(labels.sum(1) == 1) and labels[:, 0].sum() == 408168, "Ошибка разбиения")
    tet = nodes[elems.astype(np.int64)-1]
    weights = np.abs(np.linalg.det(tet[:, 1:] - tet[:, :1]))*1e6/6  # м³ → мл
    check(np.all(weights > 0), "Вырожденные тетраэдры")
    for run in ("06", "08"):
        model, bench = "model"+run+".mat", "bench"+run+".mat"
        hashes[model], hashes[bench] = digest(ARC / model), digest(ARC / bench)
        data = loadmat(ARC / model, simplify_cells=True)
        check(all(np.array_equal(data["fmdl"][k], fm[k]) for k in ("nodes", "elems")),
              "Изменён порядок элементов или узлов " + run)
        op = loadmat(ARC / bench, simplify_cells=True)["op"]
        for cm in (data["cm"], op["cm"]):
            check(list(cm["names"]) == LABELS and np.array_equal(cm["C"].toarray(), labels),
                  "Несовпадение матрицы компартментов " + run)
            np.testing.assert_allclose(np.ravel(cm["volume_m3"])*1e6, weights @ labels,
                                       rtol=1e-9, atol=1e-7)
    return tet.mean(1), weights, labels


def sample(data, continuous):
    # Нулевой индекс обозначает центр первого вокселя. За пределами — отсутствие метки.
    idx = np.floor(continuous + .5).astype(np.int64)
    valid = ((idx >= 0) & (idx < np.array(data.shape))).all(1)
    val = np.zeros(len(idx), dtype=data.dtype)
    val[valid] = data[tuple(idx[valid].T)]
    return val, valid


def dice(x, y, w):
    return 2*w[x & y].sum()/(w[x].sum()+w[y].sum())


def geometry(images, affine, centers, weights, labels):
    # [i,j,k,1]^T = inv(A_NIfTI) diag(-1000,-1000,1000,1) [x,y,z,1]^T.
    transform = np.linalg.inv(affine) @ M_TO_RAS
    ijk = nib.affines.apply_affine(transform, centers)
    xyz = nib.affines.apply_affine(np.linalg.inv(transform), ijk)
    check(abs(centers-xyz).max() < 1e-12, "Ошибка обратного преобразования")
    hu, valid = sample(images["ct"], ijk)
    check(valid.all(), "Часть центров вне КТ")
    lungs = labels[:, 3] | labels[:, 4]
    refs = {"lungs": lungs, "bones": labels[:, 2], "blood": labels[:, 1],
            "body": np.ones(len(centers), bool)}
    # Веса — объёмы тетраэдров. Сравнение ограничено внутренностью сетки.
    rows = []
    for case, points in [("LPS", ijk), ("flip_x", nib.affines.apply_affine(transform, centers*[-1,1,1])),
                         ("flip_y", nib.affines.apply_affine(transform, centers*[1,-1,1])),
                         ("as_RAS", nib.affines.apply_affine(transform, centers*[-1,-1,1])),
                         ("swap_xy", ijk[:, [1,0,2]]), ("reverse_z", ijk*[1,1,-1]+[0,0,264])]:
        row = dict(case=case)
        for key, ref in refs.items():
            val, ok = sample(images[key], points)
            row[key+"_dice_volume"] = dice(val == 1, ref, weights)
        row["centers_outside"] = int((~ok).sum())
        rows.append(row)
    for key in ("lungs", "bones", "blood"):
        col = key+"_dice_volume"
        check(rows[0][col] > max(r[col] for r in rows[1:]), "Контроль ориентации " + key)
    # Регрессионный контроль конкретного набора, не порог медицинской точности.
    check(rows[0]["lungs_dice_volume"] > .96 and rows[0]["bones_dice_volume"] > .81
          and np.median(hu[lungs]) < -500 and np.median(hu[labels[:,2]]) > 150,
          "Недостаточное соответствие анатомических областей")
    return ijk, hu, transform, rows


def project(images, ijk, hu, weights, labels, affine):
    base = labels[:, 0]
    raw = sample(images["fat"], ijk)[0].astype(bool)
    fat = raw & base
    check(fat.sum() == 88442 and np.sum(raw & ~base) == 13, "Изменилось число элементов")
    masks = {"all_centers": np.ones(len(fat), bool), "soft_initial": base,
             "fat_before_exclusions": raw, "excluded_blood": raw & labels[:,1],
             "excluded_bones": raw & labels[:,2], "excluded_lungs": raw & labels[:,3:].any(1),
             "fat": fat, "soft_remaining": base & ~fat}
    for key in ("subcutaneous", "torso"):
        masks[key] = (sample(images[key], ijk)[0] == 1) & base
    check(np.array_equal(fat, masks["subcutaneous"] | masks["torso"]), "Ошибка объединения")
    rows = []
    for key, mask in masks.items():
        q = np.percentile(hu[mask], [10, 50, 90]) if mask.any() else [None]*3
        rows.append(dict(region=key, elements=int(mask.sum()), volume_ml=weights[mask].sum(),
                         hu_p10=q[0], hu_p50=q[1], hu_p90=q[2]))
    shifts = []
    for name, shift in [("none", np.zeros(3))] + [(ax, sign*vec) for ax, vec in zip("ijk", np.eye(3))
                                                 for sign in (-1, 1)]:
        other, ok = sample(images["fat"], ijk + shift)
        candidate = (other == 1) & base
        shifts.append(dict(axis=name, step=int(shift.sum()), distance_mm=np.linalg.norm(affine[:3,:3] @ shift),
                           outside_base_centers=int((base & ~ok).sum()), elements=int(candidate.sum()),
                           volume_ml=weights[candidate].sum(), changed_ml=weights[candidate ^ fat].sum(),
                           dice_volume=dice(candidate, fat, weights)))
    return fat[:,None], rows, shifts


def check_mat(file, fat):
    check(whosmat(file) == [("fat", (442470, 1), "logical")], "Неверная структура fat.mat")
    if hasattr(file, "seek"):
        file.seek(0)
    saved = loadmat(file, mat_dtype=True)["fat"]
    check(saved.dtype == bool and np.array_equal(saved, fat), "Результат не совпал с fat.mat")


def write_csv(name, rows):
    with (HERE/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    images, affine, hashes, bounds = sources()
    centers, weights, labels = mesh(hashes, bounds)
    ijk, hu, transform, alignment = geometry(images, affine, centers, weights, labels)
    fat, stats, shifts = project(images, ijk, hu, weights, labels, affine)
    file = PRIVATE / "fat.mat"
    audit = PRIVATE / "checks.local.json"
    if audit.exists():
        check(read_json(audit)["sha256"] == hashes, "Изменились исходные файлы")
    if not file.exists():
        buf = io.BytesIO()
        savemat(buf, {"fat": fat}, do_compression=True)
        buf.seek(0)
        check_mat(buf, fat)
        with file.open("xb") as stream:
            stream.write(buf.getvalue())
    check_mat(file, fat)
    result = dict(sha256=hashes, fat_mat_sha256=digest(file), source_shape=list(images["ct"].shape),
                  nifti_ras_mm=affine.tolist(), mesh_m_to_ijk0=transform.tolist(),
                  units="m -> RAS mm -> zero-based centers", source_fat_voxels=int(images["fat"].sum()),
                  source_fat_ml=float(images["fat"].sum()*abs(np.linalg.det(affine[:3,:3]))/1000),
                  ijk_min=ijk.min(0).tolist(), ijk_max=ijk.max(0).tolist(),
                  status="preexisting_automatic_mask_pending_expert_review")
    if not audit.exists():
        with audit.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    write_csv("fat_summary.csv", stats)
    write_csv("fat_alignment.csv", alignment)
    write_csv("fat_shift.csv", shifts)
    print("Проверены обе сетки и оба разбиения. Выбрано элементов:", int(fat.sum()))


if __name__ == "__main__":
    main()
