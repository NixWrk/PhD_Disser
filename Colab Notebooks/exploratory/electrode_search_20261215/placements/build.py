"""Build the private atlas and reproduce the public geometry summary."""
import argparse
import csv
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sheets import (COLORS, HERE, INK, OUT, PAPER, PEOPLE, STATUS, SUB, first, freeze,
                    label, load_inputs, project, read, require, save, sha, tile, view, write_json)
from contacts import audit, summary
from arm_transfer import build_transfer
import surface_check
from plates import arm_panel, arms, series, teps_patches, tt_slice


def local_patch(item, tone):
    img = Image.new("RGB", (380, 380), "#0b1720")
    d = ImageDraw.Draw(img)
    if "polygons" not in item:
        label(d, (190, 160), "ТЕПС-3 исключена", 28, INK, True, "mm")
        label(d, (190, 210), "I+ и I− на срезе КТ", 25, SUB, False, "mm")
        return img
    ref = np.asarray(item["model"])
    q = np.vstack(item["polygons"])-ref
    _, _, axes = np.linalg.svd(q, full_matrices=False)
    def screen(coords):
        return np.rint((np.asarray(coords)-ref) @ axes[:2].T*50+[190,180]).astype(int)
    for polygon in item["polygons"]:
        d.polygon([tuple(p) for p in screen(polygon)], fill=tone, outline="#4e7184")
    d.line((166,180,214,180), fill="white", width=4)
    d.line((190,156,190,204), fill="white", width=4)
    x,y = screen(item["centre"])
    d.ellipse((x-6,y-6,x+6,y+6), fill=PAPER)
    d.line((22,352,72,352), INK, 3)
    label(d,(88,350),"1 мм",22)
    label(d,(358,350),f"{item['area']:.3f} мм²".replace(".",","),22,INK,True,"rm")
    return img


def comparisons(r):
    who = r["who"]
    img = Image.new("RGB",(2670, 2120),PAPER)
    d = ImageDraw.Draw(img)
    label(d,(31,44),f"У{who[1]}   /   Сравнения с ТТРКГ 1×1   ·   исходные центры",40,INK,True)
    label(d,(32,97),"Отдельная пара в каждом ряду. На руках сверху, 100 мм между I и V. Фиолетовым показано искусственное продолжение за пределами КТ.",26,SUB)
    view_label = ("У1   ·   гипотеза без подтверждённой записи груди" if who == "U1"
                  else "05.10   ·   проба 014   ·   BEI1 на руках, BEI2 на груди")
    frontal = arm_panel(r, False).crop((0,10,1700,810))
    # Retain exactly the same common scale in both panels of each row.
    for i, code in enumerate(("T4", "R100", "R200")):
        y = 132+646*i
        desc = (view_label if i == 0 else
                "19.11   ·   BEI2 на руках, BEI1 справа на спине   ·   сидя и лёжа в разных пробах")
        tag = "ТЕПС-4   ·   спереди" if i == 0 else f"{code[1:]} мм справа   ·   сзади"
        label(d, (40,y+21), "ТТРКГ   ·   спереди     /     " + desc, 25, INK, True)
        label(d, (1708,y+21), tag, 25, INK, True)
        img.paste(frontal.resize((1275,600), Image.Resampling.LANCZOS), (130,y+45))
        img.paste(tile(r,code,i>0).resize((684,536), Image.Resampling.LANCZOS), (1698,y+74))
    label(d,(31,2090),"Сочетания соответствуют типам отведений. КТ на глубоком вдохе одна. Поза при записи и координаты на коже по КТ не восстанавливались.",25,SUB)
    save(img,who+"_with_arms.png")


def atlas_data(r, meta):
    leads = meta["leads"]
    for code, items in leads.items():
        for k, item in enumerate(items):
            raw = np.array(item["raw"])
            if code == "A":
                sl = tt_slice(r,item)
            else:
                sl = view.axial(r["ct_data"], r["step"], r["origin"], raw, item["role"], COLORS[k])
            item["slice"] = view.encode(sl, "JPEG")
            item["patch"] = view.encode(local_patch(item, COLORS[k]))
    # Split the displayed outer surface at the CT bounds. The measured distances
    # and polygons have already been obtained on full, unmodified surfaces.
    lo, hi = r["lo"][0], r["hi"][0]
    surface = r["boundary"]
    parts = [surface.clip(normal="x", origin=(lo,0,0), invert=True),
             surface.clip(normal="x", origin=(hi,0,0), invert=False)]
    comps = {"arms":view.surf(parts[0]+parts[1], 12000)}
    for key, n in [("body",32000),("heart",9000),("lung",22000),("bone",36000)]:
        comps[key] = view.surf(r["native"][key], n)
    return dict(leads=leads, components=comps, status=STATUS)


def page():
    template = (HERE / "viewer.html").read_text(encoding="utf-8")
    original = (HERE.parent / "geometry/viewer.html").read_text(encoding="utf-8")
    helpers = original[original.index("function mesh("):original.index("function make(")]
    data = {who:read(OUT/(who+"_view.json")) for who in PEOPLE}
    for who, obj in data.items():
        transfer = build_transfer(who, read(OUT/(who+"_contacts.json")))
        for item, steps in zip(obj["leads"]["A"], transfer["items"]):
            require(item["raw"] == steps["reconstructed"], "TT reconstructed centre")
            item["input"] = steps["input"]
            item["pre"] = steps["initial_to_raw_mm"]
    text = template.replace("/*HELPERS*/", helpers).replace("/*PLOTLY*/", view.get_plotlyjs())
    text = text.replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",",":")))
    (OUT / "atlas.html").write_text(text, encoding="utf-8", newline="\n")


def report(aggregates):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(aggregates[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(aggregates)
    freeze(HERE / "geometry.csv", buf.getvalue().encode())
    versions = {k:version(k) for k in ("numpy", "scipy", "shapely", "Pillow", "pyvista", "vtk",
                                       "nibabel", "plotly", "playwright")}
    import cv2
    versions.update(python=platform.python_version(), opencv=cv2.__version__)
    code = [*HERE.glob("*.py"), HERE/"viewer.html", HERE.parent/"geometry/viewer.html"]
    for folder, files in [("geometry", ("prepare_view", "landmarks", "arm_materials")),
                          ("paired", ("pads", "show_contacts", "run"))]:
        code.extend(HERE.parent/folder/(name+".py") for name in files)
    metadata = dict(status=STATUS, software=versions,
                    source={f.parent.name+"/"+f.name:sha(f) for f in code},
                    summary_sha256=sha(HERE/"geometry.csv"), surface_sha256=sha(HERE/"surface.csv"),
                    products={f.name:sha(f) for f in OUT.iterdir()
                              if f.is_file() and (f.name.startswith(PEOPLE) or f.name == "atlas.html")})
    (OUT/"manifest.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--page-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.page_only:
        require(args.archive is not None, "pass --archive")
        for who in PEOPLE:
            r = load_inputs(who, args.archive)
            project(r)
            first(r)
            meta = audit(r)
            for prefix in "TRL":
                series(r, prefix)
            arms(r)
            teps_patches(r)
            comparisons(r)
            write_json(OUT/(who+"_view.json"), atlas_data(r,meta))
            del r, meta
    surface_check.inspect()
    page()
    report([v for who in PEOPLE for v in summary(read(OUT/(who+"_contacts.json")))])
    print("Atlas and summary verified")


if __name__ == "__main__":
    main()
