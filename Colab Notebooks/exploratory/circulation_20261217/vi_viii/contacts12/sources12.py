"""ЭС3.1–2. Только чтение индивидуальной геометрии и паспортов."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.io import loadmat

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE / "private"
PROJECT = HERE.parents[1]
ES = PROJECT.parent / "electrode_search_20261215"
PREV = ES / "placements" / "private"
sys.path[:0] = [str(ES / "placements"), str(PROJECT.parents[2] / "tools")]
from sheets import view, read, require, sha, SAVED, PRIVATE, read_plans, back_points
from landmarks import check_reference, CFG, ROOT, pv, nib, ROLES
from ct_fem_contact_placement import skin_arc

POLES = ("I+", "V+", "V-", "I-")
PEOPLE = ("U1", "U2")
SIZES = (60, 80, 100, 120, 140)
QC = dict(U1="0b06c3f2cf94c3510df33db0b116cb26bbac1502251bd170efcc5dc6cd2b9931",
          U2="abf9f6c79b72b6e8596f2023b40c8cce7cd196ac12e1fcd3706d275a4d3effca")
MANIFEST = "b178ded2c7a3a618748d4adcaf073acea5da4e5cea6a47c5492ccf91e87a0dd1"
PINS = {"records.csv": "4708a5bb73955bb07abf81b6ab8c5f6b145d0b749abaf1f4435dbd5cde957e6e",
        "coverage.csv": "3cebb500abaa9cc21832e578837e136c415565db2a7e7f81262804245e5134e4"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b, tol=1e-8):
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Нечисловые координаты")
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def catalogue():
    for name, digest in PINS.items():
        require(sha(PROJECT / name) == digest, "Изменился реестр " + name)
    records = [r for r in rows(PROJECT / "records.csv") if r["person"] in PEOPLE]
    coverage = [r for r in rows(PROJECT / "coverage.csv") if r["person"] in PEOPLE]
    keys = [(r["person"], r["lead"]) for r in coverage]
    require(len(keys) == len(set(keys)) == 52 and len(records) == 51, "Объём реестра")
    mapping = {k: [] for k in keys}
    for r in records:
        for slot in ("BEI1", "BEI2"):
            lead = r[slot]
            if lead:
                mapping[r["person"], lead.rstrip("?")].append(dict(r, slot=slot, tentative=lead.endswith("?")))
    for r in coverage:
        links = mapping[r["person"], r["lead"]]
        require(sum(not q["tentative"] for q in links) == int(r["records"])
                and sum(q["tentative"] for q in links) == int(r["conditional"]), "Число проб")
    return mapping


def previous():
    require(sha(PREV / "manifest_CT.json") == MANIFEST, "Редакция ЭС2.2")
    m = read(PREV / "manifest_CT.json")
    require(sha(PREV / "manifest.json") == m["products"]["manifest.json"], "Версия листов")
    old = read(PREV / "manifest.json")
    products = {**old["products"], **m["products"]}
    for name, h in products.items():
        require(sha(PREV / name) == h, "Проверка ЭС2.2 " + name)
    require(sha(PREV.parent / "geometry.csv") == old["summary_sha256"], "Сводка ЭС2.2")
    return products


def validate_frame(cfg, subject):
    require(cfg["subject_alias"] == subject and cfg["coordinates"] ==
            dict(nifti_frame="RAS", geometry_frame="LPS", units="mm"), "Участник, оси или единицы")


def load(who):
    old = read(PREV / (who + "_contacts.json"))
    require(old["participant"] == who and old["units"] == "LPS mm, mm2", "Предыдущая привязка")
    source = old["contacts_source"]
    subject, plans, hashes = read_plans(who)
    require(hashes == old["posterior"], "Источник задних отведений")
    folder = SAVED / subject
    cfg = read(folder / "configuration.local.json")
    validate_frame(cfg, subject)
    ct = Path(cfg["inputs"]["ct"])
    require(sha(ct) == source["ct"], "Чужая КТ")
    ct_img = nib.load(ct)
    affine = np.diag([-1., -1., 1., 1.]) @ ct_img.affine
    close(affine, source["affine_lps"])
    entry, = [e for e in read(CFG)["subjects"] if e["subject_alias"] == subject]
    passport = ROOT / entry["source_passport"]
    native = ROOT / entry["directory"] / "body.stl"
    require(sha(passport) == source["mask_passport"] and read(passport)["ct_sha256"] == sha(ct)
            and sha(native) == source["body"], "Наружный контур КТ")
    materials = folder / "materials"
    prior = materials / "preparation.local.json"
    job = read(PRIVATE / "paired" / (who + "_L0") / "pads.json")["job"]
    require(sha(prior) == source["preparation"] and job["subject"] == who, "Паспорт L0")
    skin = ROOT / cfg["body"]["source_stl"]
    placement = skin.parent / "contact_placement.local.json"
    require(sha(placement) == job["placement_file_sha"] and sha(skin) == cfg["body"]["source_stl_sha256"],
            "Индивидуальные правила размещения")
    rules = read(placement)
    require(not rules["measured_positions"] and rules["reconstructed_centres"] ==
            cfg["contacts"]["physical_centres_lps_mm"] and rules["joins"] == old["joins"], "Реконструкция")
    qc = folder / "cem" / "cem_contacts_qc.local.json"
    require(sha(qc) == QC[who], "Паспорт площадок")
    saved = read(qc)
    require(saved["CEM_contacts_QC_passed"] and sha(materials / "mesh.mat") ==
            saved["mesh_sha256"] == source["mesh.mat"] and sha(materials / "contacts.local.json")
            == source["contacts.local.json"], "Версия поверхности или площадок L0")
    mesh = loadmat(materials / "mesh.mat", variable_names=["nodes_mm", "boundary"])
    x, b = mesh["nodes_mm"], mesh["boundary"].astype(int)-1
    require(b.min() == 0 and b.max() < len(x), "Индексы граней")
    boundary = pv.PolyData(x, np.c_[np.full(len(b), 3), b].ravel()).extract_surface().clean()
    meta = read(materials / "contacts.local.json")
    require(meta["frame"] == "LPS" and meta["units"] == "mm" and
            meta["scenarios"] == cfg["contacts"]["scenarios"], "Паспорт полюсов")
    raw = np.vstack([[q["raw"] for q in old["leads"][f"T{i}"]] for i in range(2, 8)])
    close(raw, source["source_lps_mm"])
    require(source["roles"] == ROLES and check_reference(subject, raw, source["arm_lps_mm"], ROLES)
            == source["placement_sha256"], "Разметка ТЕПС")
    for code, items in old["leads"].items():
        require(tuple(q["role"].replace("−", "-") for q in items) == POLES, "Порядок ЭС2.2")
        if code[0] in "LR":
            plan = plans["extended" if code.endswith("200") else "small"]
            close([q["raw"] for q in items], back_points(plan, {"R":"right", "L":"left"}[code[0]], int(code[1:])))
    r = dict(who=who, subject=subject, ct=ct_img, affine=affine, cfg=cfg, old=old,
             plan=rules, catalog=meta, saved=saved, x=x, b=b, boundary=boundary, skin_path=skin,
             native=pv.read(native), hashes=dict(ct=source["ct"], mesh=source["mesh.mat"], surface=sha(skin),
             native=sha(native), rules=sha(placement), config=hashes["configuration"], audit=sha(qc),
             **{"passport":sha(passport), "preparation":sha(prior), "contacts":source["contacts.local.json"]}))
    data, mask, step, origin = view.source_arrays(r)
    r.update(ct_data=data, mask=mask, step=step, origin=origin, lo=origin-step/2,
             hi=origin+step*(np.array(data.shape)-.5))
    return r


def traced(r):
    """Продольные дуги и предложение поперечной дуги через тот же центр."""
    rules = [q for q in r["plan"]["rules"] if q["kind"] == "skin_arc"]
    (y, z), = {(q["y_mm"], q["z_mm"]) for q in rules}
    # Оставляем все треугольники, пересекающие плоскость сечения.
    body = pv.read(r["skin_path"])
    triangles = body.points[body.faces.reshape(-1, 4)[:, 1:]].astype(float)
    pts, centre = {}, None
    for transverse in (False, True):
        axis, level, order = (2, z, [0,2,1]) if transverse else (1, y, [0,1,2])
        select = (triangles[:,:,axis].min(1) <= level+.1) & (triangles[:,:,axis].max(1) >= level-.1)
        strip = triangles[select][:,:,order].reshape(-1, 3)
        surf = trimesh.Trimesh(vertices=strip, faces=np.arange(len(strip)).reshape(-1,3), process=True)
        sizes = (60,140) if transverse else SIZES
        offsets = np.array([-.5, -.25, .25, .5])
        distances = np.unique(np.r_[0., np.outer(sizes, offsets).ravel()])
        xyz = skin_arc(surf, level, y if transverse else z, distances)[:, order]
        if transverse:
            close(centre, xyz[distances == 0], 1e-5)
        else:
            centre = xyz[distances == 0]
        for n in sizes:
            code = ("BV" if transverse else "B") + str(n)
            pts[code] = xyz[np.searchsorted(distances, n*offsets)]
    originals = set()
    for q in rules:
        n = int(q["ids"][0][4:-2])
        code = "B" + str(n)
        require(q["ids"] == [f"side{n}_{tag}" for tag in "AMNB"], "Имена A–M–N–B")
        close(q["offsets_mm"], n*offsets)
        close(pts[code], [r["plan"]["reconstructed_centres"][i]["raw_lps_mm"] for i in q["ids"]], 1e-5)
        originals.add(code)
    return pts, originals
