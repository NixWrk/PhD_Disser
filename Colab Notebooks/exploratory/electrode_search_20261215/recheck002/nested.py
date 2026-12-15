"""Чтение контрольных файлов 33.29 и проверка наследования на реальных сетках."""
from collections import Counter
import os
from pathlib import Path
import shutil

import numpy as np
from scipy.io import loadmat

from evidence import E, M, Q, ROOT, RID, check, obj, sha, single, limits
from georg_quality_contact_variant import read_prepared_metadata, contact_difference
from georg_quality_comparison import compare

BASE = E.parent / "base"
FINE = E.parent / "initial_refinement/fine2"
INHERITED = FINE.parent / "fine2_inherited"


def provenance():
    # Сопоставление по байтам. Дубликаты не перемещаются к исходным путям.
    files = [M / "output/georg_current_model.local.json", E / "numerical_audit_selected_v1.local.json",
             E / "contact_discretization_selected.local.json",
             *(folder / "plan.local.json" for folder in (BASE, FINE, INHERITED))]
    receipts = {}
    for f in files:
        manifest = obj(f)
        rows = []
        for source in manifest.get("files", manifest.get("sources")):
            target = (M / source["path"]).resolve()
            check(target.is_relative_to(M), "Источник вне каталога моделей")
            state = "absent" if not target.is_file() else (
                "match" if sha(target) == source["sha256"] else "changed")
            row = dict(path=str(target.relative_to(M)), expected=source["sha256"], state=state)
            if state != "match":
                for directory in (FINE, Q / "geometry_v5", M / "archive/executed_georg_continuation_20261014/src",
                                  ROOT / ".local_restore/archive_versions/workspace" / target.parent.relative_to(ROOT)):
                    alt = directory / target.name
                    if alt.is_file() and sha(alt) == source["sha256"]:
                        row["same_bytes"] = str(alt.relative_to(ROOT))
                        break
            rows.append(row)
        counts = dict(Counter(r["state"] for r in rows))
        counts["matched_elsewhere"] = sum("same_bytes" in r for r in rows)
        receipts[f.parent.name + "/" + f.name] = dict(counts=counts, sources=rows)
    for name in ("numerical_audit_selected_v1", "contact_discretization_selected", "contact_coverage_selected"):
        path = E / f"{name}.local.json"
        pointer = obj(files[0])
        entry = single(t for t in pointer["files"] if M / t["path"] == path)
        check(sha(path) == entry["sha256"], "Сумма сохранённого контроля 33.29")
    return receipts


def caches(rows):
    dll = os.environ.get("HDF5_LIBRARY_PATH")
    if not dll and shutil.which("matlab"):
        dll = Path(shutil.which("matlab")).parent / "win64/hdf5.dll"
    result = {}
    for folder, row in zip((BASE, INHERITED, FINE), rows, strict=True):
        cache = single(p for p in folder.glob("prepared_material_*.mat")
                       if sha(p) == row["identity"]["prepared_sha256"])
        data, homogeneous = read_prepared_metadata(cache, dll)
        mesh = BASE if folder == BASE else FINE
        rules = data["material_rules"]
        check(data["plan_sha256"] == sha(folder / "plan.local.json") == row["identity"]["plan_sha256"]
              and data["mesh_sha256"] == sha(mesh / "mesh.mat")
              and data["quadrature_points"] == rules["quadrature_points"] == [1024, 4096]
              and rules["length_unit"] == "mm" and rules["node_scale_to_si"] == .001
              and 0 <= homogeneous < 1e-12, "Сетка, квадратуры или единицы 33.29")
        sources = obj(folder / "plan.local.json")["sources"]
        for i, count in enumerate([1024, 4096]):
            path = folder / f"fractions_q{count}.mat"
            check(single(r["sha256"] for r in sources if Path(r["path"]) == path)
                  == rules["fractions_sha256"][i], "Версия долей")
            if folder != INHERITED:
                check(sha(path) == rules["fractions_sha256"][i], "Байты долей")
        result[folder.name] = dict(cache=cache.name, sha256=sha(cache), homogeneous=homogeneous)
    return result


def connected(triangles):
    edges = {}
    for i, tri in enumerate(triangles):
        for j in range(3):
            edges.setdefault(tuple(sorted((tri[j], tri[(j+1) % 3]))), set()).add(i)
    adjacency = [set() for _ in triangles]
    for ids in edges.values():
        for i in ids:
            adjacency[i].update(ids)
    seen, todo = set(), {0}
    while todo:
        i = todo.pop()
        seen.add(i)
        todo.update(adjacency[i] - seen)
    return len(seen) == len(triangles)


def geometry(rows, scene):
    coarse, inh, remap = rows
    meshes = [loadmat(folder / "mesh.mat", variable_names=["nodes_mm", "boundary"]) for folder in (BASE, FINE)]
    maps = loadmat(FINE / "parent_maps.mat", variable_names=["boundary_parent", "boundary_child_counts"])
    parent = maps["boundary_parent"].ravel() - 1
    counts = np.bincount(parent)
    proof = obj(E / "contact_coverage_selected.local.json")
    check(proof["coarse_forward_sha256"] == sha(E / "coarse_forward_selected_v1.local.json")
          and proof["coarse_mesh_sha256"] == sha(BASE / "mesh.mat")
          and proof["parent_maps_sha256"] == sha(FINE / "parent_maps.mat")
          and np.array_equal(counts, maps["boundary_child_counts"].ravel()) and counts.min() >= 1
          and len(parent) == len(meshes[1]["boundary"]) and len(counts) == len(meshes[0]["boundary"]),
          "Нарушена связь граней")
    by_key = {(r["record_id"], r["physical_contact"]): r for r in proof["contacts"]}
    coverage, cases = [], []
    for c, a, b in zip(coarse["patches"], inh["patches"], remap["patches"], strict=True):
        check(a["faces"] == b["faces"] and c["xyz"] == a["xyz"] == b["xyz"], "Площадки изменены")
        used = set()
        for i, (face_ids, child_ids) in enumerate(zip(c["faces"], a["faces"], strict=True), 1):
            ids = np.asarray(face_ids).ravel() - 1
            ch = np.asarray(child_ids).ravel() - 1
            check(len(ch) == counts[ids].sum() and len(set(ch)) == len(ch)
                  and np.isin(parent[ch], ids).all(), "Неполное наследование")
            tri = meshes[0]["boundary"][ids] - 1
            pts = meshes[0]["nodes_mm"][tri]
            area = np.linalg.norm(np.cross(pts[:, 1]-pts[:, 0], pts[:, 2]-pts[:, 0]), axis=1)/2
            mask = counts[ids] > 1
            refined = area[mask].sum()/area.sum()
            record = by_key[c["record_id"], i]
            np.testing.assert_allclose([area.sum(), refined],
                                       [record["area_mm2"], record["refined_boundary_area_fraction"]],
                                       rtol=0, atol=1e-9)
            check(bool(mask.all()) == record["all_faces_refined"], "Статус покрытия")
            cases.append(bool(mask.all()))
            if c["record_id"] != RID:
                continue
            centre = np.asarray(c["xyz"][i-1])
            nodes = set(tri.ravel())
            check(not (used & nodes) and connected(tri), "Пересечение или разрыв площадки")
            used |= nodes
            offset = np.linalg.norm(np.average(pts.mean(axis=1), weights=area, axis=0)-centre)
            radius = np.linalg.norm(pts-centre, axis=2).max()
            check(abs(area.sum()/(np.pi*2.5**2)-1) < .12 and offset < 1 and radius < 3.7,
                  "Геометрия 33.29")
            child = meshes[1]["nodes_mm"][meshes[1]["boundary"][ch]-1]
            child_area = np.linalg.norm(np.cross(child[:, 1]-child[:, 0], child[:, 2]-child[:, 0]), axis=1)/2
            check(abs(area.sum()-child_area.sum()) < 1e-9, "Площадь дочерних граней")
            coverage.append(dict(contact=i, area_mm2=float(area.sum()), faces=len(ids),
                                 refined_faces=int(mask.sum()), refined_share=float(refined),
                                 centroid_mm=float(offset), radial_max_mm=float(radius)))
    check(len(cases) == len(by_key) == 168 and len(coverage) == 16, "Число описаний площадок")
    old = np.array(scene["centres_mm"])
    new = np.array(single(r for r in coarse["patches"] if r["record_id"] == RID)["xyz"])
    shift = np.linalg.norm(old[:8]-new[[0, 1, 2, 3, 12, 13, 14, 15]], axis=1)
    return dict(descriptions=len(cases), uncovered=cases.count(False),
                contacts_002=coverage, distances_from_20_20_mm=shift.tolist())


def fraction_check():
    """Восстановление значений унаследованных долей в памяти по индексам родителя."""
    parent = loadmat(FINE / "parent_maps.mat", variable_names=["element_parent"])["element_parent"].ravel()-1
    identity = obj(INHERITED / "inheritance.local.json")
    check(identity["parent_maps_sha256"] == sha(FINE / "parent_maps.mat")
          and identity["parent_mesh_sha256"] == sha(BASE / "mesh.mat")
          and identity["fine_mesh_sha256"] == sha(FINE / "mesh.mat")
          and identity["no_tissue_resampling"], "Происхождение наследования")
    out = {}
    for n in (1024, 4096):
        name = f"fractions_q{n}.mat"
        coarse = loadmat(BASE / name)["fractions"]
        new = loadmat(FINE / name)["fractions"]
        check(len(new) == len(parent) and parent.min() == 0 and parent.max() == len(coarse)-1
              and coarse.shape[1] == new.shape[1] == 5, "Размерность массивов долей")
        count = np.zeros(5, dtype=np.int64)
        max_abs = np.zeros(5)
        any_changed = 0
        for start in range(0, len(parent), 100000):
            cut = slice(start, start+100000)
            taken, mapped = coarse[parent[cut]], new[cut]
            for a in (taken, mapped):
                check(np.all(a >= 0) and np.all(a.sum(axis=1) == 1), "Сумма долей")
            delta = np.abs(mapped-taken)
            any_changed += int(np.any(delta != 0, axis=1).sum())
            count += (delta != 0).sum(axis=0)
            max_abs = np.maximum(max_abs, delta.max(axis=0))
        out[str(n)] = dict(elements=len(parent), changed=any_changed, count=count.tolist(),
                           max_abs=max_abs.tolist())
    return out


def run(scene, medians):
    log = dict(provenance=provenance())
    files = ["coarse_forward", "fine_inherited", "fine_remapped"]
    rows = [obj(E / f"{name}_selected_v1.local.json") for name in files]
    audit = obj(E / "numerical_audit_selected_v1.local.json")
    contact = obj(E / "contact_discretization_selected.local.json")
    for key, value in compare(*rows).items():
        check(audit[key] == value, "Сравнение 33.29 с численным паспортом")
    for key in ("record_ids", "axes", "states", "parameters", "pose"):
        check(contact[key] == rows[2][key], "Сопоставимость контактов")
    check(contact["inherited_Z_ohm"] == rows[2]["fine_Z_ohm"] and contact["compared_rule_points"] == 4096,
          "Неверная исходная точка для контактов")
    for key, value in contact_difference(contact["inherited_Z_ohm"], contact["direct_Z_ohm"]).items():
        check(contact[key] == value, "Контроль площадок")
    for r in rows:
        check(r["source_rule"] == "own_drive" and len(r["record_ids"]) == 24
              and r["record_ids"][:2] == [RID, RID] and r["axes"][:2] == ["longitudinal"]*2
              and r["states"][:2] == ["inhale", "exhale"]
              and r["target_Z_ohm"][:2] == [medians[s][1] for s in r["states"][:2]],
              "Сеанс, ось, фаза или канал")
        a = np.asarray(r["fine_Z_ohm"])
        np.testing.assert_allclose(abs(a-r["coarse_Z_ohm"]), r["difference_ohm"], rtol=0, atol=1e-13)
        np.testing.assert_allclose(.02+.001*abs(a), r["tolerance_ohm"], rtol=0, atol=1e-13)
        check(np.all(np.asarray(r["difference_ohm"]) <= r["tolerance_ohm"]), "Квадратуры")
    ref = obj(BASE / "reference_materials.local.json")
    check(tuple(ref["materials"]) == limits.MATERIALS and tuple(ref["rho_ohm_m"]) == limits.anchor
          and ref["frequency_hz"] == 100000, "Литературная опора")
    checks = [r["check"] for a in rows for r in a["system_checks"] if r["record_id"] == RID]
    check(len(checks) == 12, "Число систем")
    log.update(caches=caches(rows), geometry=geometry(rows, scene), fractions=fraction_check(),
               max_residual=max(x["system_relative_residual"] for x in checks),
               max_reciprocity_ohm=max(x["reciprocity_ohm"] for x in checks),
               max_qdiff_ohm=max(max(r["difference_ohm"][:2]) for r in rows))
    out = np.array([r["fine_Z_ohm"] for r in rows]+[contact["direct_Z_ohm"]])
    return log, out
