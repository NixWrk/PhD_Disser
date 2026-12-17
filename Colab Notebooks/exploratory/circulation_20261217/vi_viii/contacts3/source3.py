"""Входы У3. Чтение существующих паспортов, масок и границ без расчёта поля."""
from pathlib import Path
import csv
import json
import os
import sys
import platform

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
OUT = HERE / "private"
PROJECT = HERE.parents[1]
EXP = PROJECT.parent
ROOT = EXP.parents[1]
ES = EXP / "electrode_search_20261215"
AUDIT = EXP / "scorpion_20261214/ct_fem"
IV = EXP / "hidden_ct_20261215/motion_series"
sys.path[:0] = list(map(str, (AUDIT, ES/"geometry", ES/"paired", ES/"placements", ROOT/"tools", IV)))
import verify as qc
from verify import read, sha, require, loadmat, np, nib
from scipy import ndimage as ndi

LPS = np.diag([-1., -1., 1., 1.])
ROLES = ("I+", "V+", "V-", "I-")
ALL = (("B140", "A22"), ("", "A22"), ("B140", ""), ("B140", "A22"),
       ("B100", "A22"), ("B60", "A22"), ("B60", "A"))
PRIOR = {"A", "A22", "B60", "B100", "B140"}


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_out(file, data):
    with file.open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def save(name, value):
    def plain(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, (np.ndarray, np.generic)):
            return v.tolist()
        raise TypeError(type(v))
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, default=plain,
                                    indent=1) + "\n", encoding="utf-8")


def close(a, b, tol=1e-7):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def roster(alias):
    coverage = [r for r in rows(PROJECT/"coverage.csv") if r["person"] == "U3"]
    trials = [r for r in rows(PROJECT/"records.csv") if r["person"] == "U3"]
    require(len(coverage) == len({r["lead"] for r in coverage}) == 26 and
            len(trials) == len(ALL) and all(r["static"] == "v4" and r["frames"] == "0"
                                           for r in coverage), "Версия покрытия У3")
    for r in coverage:
        require(int(r["records"]) == sum(r["lead"] in row for row in ALL), "Число записей")
    source = qc.EXP.parents[1]
    ident = read(source/"record_identity.json")
    records = [r for r in ident["records"] if r["subject_id"] == alias]
    require(len(records) == 7, "Принадлежность записей")
    for j, (r, link, obs) in enumerate(zip(trials, records, ALL), 1):
        require((r["BEI1"], r["BEI2"]) == obs and r["date"] == "2026-10-22"
                and r["record"] == link["record_id"][-3:] == f"{j:03}"
                and r["comment"] == ("inferred_switch_windows" if j == 4 else "inferred_roles"),
                "Порядок каналов или сеанс изменён")
        path = source/link["raw_relative_path"]
        require(path.is_relative_to(source) and sha(path) == link["sha256"], "SHA записи")
        r.update(record_id=link["record_id"], sha256=link["sha256"], raw=path)
    return coverage, trials


def inputs():
    require(Path(qc.__file__).resolve() == AUDIT/"verify.py", "Модуль контроля")
    audit = read(qc.RESULT)
    require(audit["registry_sha256"] == sha(qc.REG), "Реестр")
    ref = audit["cases"]["У3"]
    require(ref["pipeline"] == "v4", "Версия У3")
    row, = [e for e in read(qc.REG)["subjects"] if e["FEM_preparation_directory"].endswith("_v4")]
    alias = row["subject_alias"]
    p = ROOT/row["FEM_preparation_directory"]
    folder = qc.SMART/alias
    m = folder/"materials"
    z = read(ROOT/row["source_passport"])
    meta = read(p/"pipeline.local.json")
    prep = read(m/"preparation.local.json")
    cem = read(folder/"cem/cem_contacts_manifest.local.json")
    require(meta["segmentation_complete"] and meta["geometry_and_shape_QC_passed"] and
            prep["subject_alias"] == cem["subject_alias"] == z["subject_alias"] == alias, "Паспорта")
    by_hash = {h: Path(f) for f,h in z["sources"].items()}
    ct = by_hash[z["ct_sha256"]]
    require(sha(ct) == meta["sources"][str(ct)] == z["ct_sha256"] and
            nib.load(ct).shape == (512,512,265), "Том У3")
    paths = dict(ct=ct, mesh=m/"mesh.mat", body=p/"computational_body_mask.nii.gz",
                 arms=p/"contact_placement.local.json", config=p/"geometry_configuration.local.json",
                 surface=p/"body_totalsegmentator_LPS.stl", contacts=m/"contacts.local.json",
                 cem=folder/"cem/cem_contacts_qc.local.json", passport=ROOT/row["source_passport"],
                 pipeline=p/"pipeline.local.json", registry=qc.REG, material=m/"material_inventory.local.json",
                 **{n:p/f"{n}_within_domain.nii.gz" for n in ("heart","lung","fat","bone")},
                 **{f"q{k}":m/f"fractions_q{k}.mat" for k in (1024,4096)})
    for n, item in z["products"].items():
        paths["mask_"+n] = by_hash[item["mask_sha256"]]
        paths["stl_"+n] = ROOT/row["directory"]/(n+".stl")
    require(sha(paths["surface"]) == read(paths["config"])["body"]["source_stl_sha256"], "Кожа")
    require(sha(paths["mesh"]) == sha(p/"geometry/mesh/mesh.mat") == ref["mesh_sha256"], "Сетка У3")
    for name, digest in prep["products"].items():
        require(sha(m/name) == digest, "Материалы")
    return row, paths, prep, cem, ref


def audit_inputs():
    from models import static_map
    OUT.mkdir(exist_ok=True)
    row, paths, prep, cem, ref = inputs()
    coverage, trials = roster(row["subject_alias"])
    m = paths["mesh"].parent
    xyz, tet, b, v = qc.mesh(loadmat(paths["mesh"]), read(m/"mesh_quality.local.json"), cem)
    checks = qc.contacts(m.parent, xyz, b, cem, ref["mesh_sha256"])
    require(checks == ref["contacts"], "Физические площадки")
    print("Сетка и площадки", checks, flush=True)
    inv = read(paths["material"])
    labels, affine, masks = qc.anatomy(row, paths["body"].parent, inv, prep)
    require(masks == ref["masks"], "Маски")
    frac = qc.materials(m, inv, xyz, tet, v, labels, affine)
    require(frac == ref["fractions"], "Состав элементов")
    del xyz, tet, b, v
    static = static_map(paths)
    close(static["affine"], LPS@affine)
    require(np.array_equal(labels, np.where(static["labels"]==5, 0, static["labels"])), "Коды тканей")
    h = labels == 3
    count = int(h.sum())
    voxel = abs(np.linalg.det(affine[:3,:3]))/1000
    close(static["center"], nib.affines.apply_affine(LPS@affine, np.argwhere(h).mean(axis=0)))
    require(count == masks["mask_voxels"]["heart"], "Число вокселей сердца")
    # Сохранённая маска не меняет сетку КТ. Индексы трёх осей исходного массива NIfTI.
    ijk = np.argwhere(h)
    span = np.stack((ijk.min(0),ijk.max(0)))
    slab = h[tuple(slice(l,u+1) for l,u in span.T)]
    parts = {}
    for k, neighbours in enumerate((6,18,26), 1):
        labels_cc, _ = ndi.label(slab, ndi.generate_binary_structure(3,k))
        parts[str(neighbours)] = sorted(np.bincount(labels_cc.ravel())[1:].tolist(), reverse=True)
    require(parts == {"6":[624438,4], "18":[count], "26":[count]}, "Связность маски У3")
    surface = read(paths["passport"])["products"]["heart"]
    require(surface["connected_surface_components"] == 1 and surface["watertight"], "STL сердца")
    require(np.min(np.minimum(span[0],np.asarray(h.shape)-1-span[1])) > 0, "Обрезка сердца")
    np.savez_compressed(OUT/"static.npz", **static)
    paths["static"] = OUT/"static.npz"
    report = dict(subject="U3", anchor="U3_static", version="v4", level=0, frame="LPS", units="mm",
                  device="Scorpion", frequency=100000, signal_inputs=[], electrical=False,
                  shown=False, approved=False, verified=False, phase="unknown", dynamic_frames=0,
                  paths=paths, sha256={k:sha(f) for k,f in paths.items()}, affine_lps_mm=LPS@affine,
                  heart_center_lps_mm=static["center"], heart_bbox_ijk=span, voxel_ml=voxel,
                  heart_ml=count*voxel, heart_components=parts, heart_stl=surface,
                  tissue_order=qc.ORDER+["outside"], masks=masks,
                  contacts=checks, mesh_sha=ref["mesh_sha256"], nodes=ref["nodes"],
                  tetrahedra=ref["tetrahedra"], fractions=frac, trials=trials,
                  python=platform.python_version(), numpy=np.__version__, nibabel=nib.__version__)
    save("inputs.json", report)
    print("Проверены маски, опора сердца и 7 записей", count, count*voxel, flush=True)


def checked():
    report = read(OUT/"inputs.json")
    require((report["subject"], report["version"], report["frame"], report["units"], report["level"])
            == ("U3", "v4", "LPS", "mm", 0), "Система координат или принадлежность")
    paths = {k:Path(v) for k,v in report["paths"].items()}
    require(report["sha256"] == {k:sha(f) for k,f in paths.items()}, "Изменение источника")
    require(report["mesh_sha"] == report["sha256"]["mesh"] ==
            read(qc.RESULT)["cases"]["У3"]["mesh_sha256"], "Сетка У3")
    return paths, report


if __name__ == "__main__":
    audit_inputs()
