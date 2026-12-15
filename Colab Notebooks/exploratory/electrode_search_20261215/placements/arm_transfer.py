"""Trace pre-projection changes on TT 1×1 against the independent ES2.1 table."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sheets import (COLORS, HERE, INK, OUT, PAPER, PEOPLE, PRIVATE, SAVED, STATUS,
                    SUB, label, read, require, save, sha, view, write_json)
from contacts import ROLE, rows
from landmarks import ROOT

OTHER = HERE.parent / "arms/tables/contacts.csv"


def compare(who, meta):
    job = read(PRIVATE/"paired"/(who+"_L0")/"pads.json")["job"]
    folder = SAVED / Path(job["mesh"]).parents[1].name / "materials"
    prior = folder / "preparation.local.json"
    data = meta["contacts_source"]
    require(sha(prior) == data["preparation"] and job["subject"] == who, "TT input")
    cfg = read(prior)["completed_geometry_settings"]
    path = (ROOT/cfg["body"]["source_stl"]).parent/"contact_placement.local.json"
    require(sha(path) == job["placement_file_sha"], "TT source version")
    placement = read(path)
    require(placement["measured_positions"] is False, "model coordinates expected")
    controls = [row for row in rows(OTHER) if row["shape"] == "reference" and row["code"] == who]
    require(len(controls) == 4, "ES2.1 control count")
    items, errors = [], []
    for k, key in enumerate(data["arm_ids"]):
        q = meta["leads"]["A"][k]
        side = "R" if k < 2 else "L"
        rule, = [v for v in placement["rules"] if v.get("id") == key and v["kind"] == "cylinder"]
        require(rule["angle_degrees"] == 90 and rule["cylinder_index"] == k//2, "TT upper position")
        a,b = [np.array(placement[v][key]["raw_lps_mm"]) for v in ("input_centres","reconstructed_centres")]
        c,d = np.array(data["arm_lps_mm"][k]),np.array(q["centre"])
        np.testing.assert_array_equal(b,q["raw"])
        np.testing.assert_allclose(c,q["model"],atol=1.e-5,rtol=0)
        ref, = [row for row in controls if row["side"] == side and row["role"] == ROLE[k]]
        check = dict(initial_to_raw_mm=float(np.linalg.norm(a-b)),
                     raw_to_reference_mm=float(np.linalg.norm(b-c)),
                     initial_to_reference_mm=float(np.linalg.norm(a-c)),
                     reference_to_patch_centroid_mm=float(np.linalg.norm(c-d)),
                     actual_mm2=q["area"], faces=len(q["polygons"]))
        for name, val in check.items():
            errors.append(abs(val-float(ref[name])))
        items.append(dict(role=q["role"],side=side,input=a.tolist(),reconstructed=b.tolist(),
                          projected=c.tolist(),centre=d.tolist(),initial_to_centroid_mm=float(np.linalg.norm(a-d)),
                          **check))
    require(max(errors)<1.e-8, "ES2.1 mismatch")
    return dict(participant=who, status=STATUS, units="LPS mm, mm2", items=items,
                source_sha256=sha(path), reference_sha256=sha(OTHER), max_abs_rounding=max(errors))


def arm_sheet(who, data):
    img = Image.new("RGB", (1920,850),PAPER)
    d = ImageDraw.Draw(img)
    label(d,(37,47),f"У{who[1]}   /   Перенос контактов ТТРКГ 1×1 на модели рук",39,INK,True)
    label(d,(38,105),"А   Входной центр     →     Б   После реконструкции руки     →     В   Проекция на сетку L0     →     Г   Центр площади",27,SUB)
    label(d,(38,158),"Оба положения до проекции заданы на модели. На листе рук и срезах показана точка Б. Расстояния в мм.",25,SUB)
    cols = (55,385,642,895,1148,1401,1690)
    for x,s in zip(cols,("Сторона и полюс","А → Б","Б → В","В → Г","А → В","А → Г","Площадь, мм²")):
        label(d,(x,235),s,25,INK,True)
    keys=("initial_to_raw_mm","raw_to_reference_mm","reference_to_patch_centroid_mm",
          "initial_to_reference_mm","initial_to_centroid_mm","actual_mm2")
    for k,q in enumerate(data["items"]):
        y=310+k*95
        d.rounded_rectangle((36,y-39,1884,y+39),12,view.CARD)
        label(d,(55,y),("Правая" if k<2 else "Левая")+"    "+q["role"],28,COLORS[k],True)
        for x,key in zip(cols[1:],keys):
            label(d,(x,y),f"{q[key]:.4f}".replace(".",","),27,INK,key=="initial_to_raw_mm")
    label(d,(38,716),"В столбцах А → В и А → Г приведены прямые расстояния между точками. Сумма длин отдельных перемещений может быть больше.",24,INK)
    label(d,(38,776),"Опорное продолжение рук ЭС2.1. Расстояния характеризуют изменение модели. Погрешность установки на коже неизвестна.",24,SUB)
    save(img,who+"_arm_transfer.png")


def build_transfer(who, meta):
    data = compare(who,meta)
    write_json(OUT/(who+"_arm_transfer.json"),data)
    arm_sheet(who,data)
    return data


if __name__ == "__main__":
    for who in PEOPLE:
        data = build_transfer(who,read(OUT/(who+"_contacts.json")))
        print(who, "max absolute rounding", data["max_abs_rounding"])
