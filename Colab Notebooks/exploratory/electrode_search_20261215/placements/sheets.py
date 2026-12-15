"""ЭС2.2. Individual views at a common scale. Reads geometry only."""
import argparse
import ast
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE / "private"
SERIES = HERE.parents[1]
BACK = SERIES / "back_measurement_20261123"
STATUS = "exploratory_hypothesis_not_validated"
SIZES = (60, 100, 140, 200)
PEOPLE = ("U1", "U2")
SHOWN = {
    "U1": "162d80d29d5fb7020be157acbf9d7fb24dcadfb35f4e09b66c470039a6b2870b",
    "U2": "28fcfca76628eb8207f2698c5472d5b7d9b57ece45e28bd1a3b40cff6608560f",
}
CENTRES = {
    "U1": "c8077c406a3543eabe05b05bfc3b476eee25b828529fe3bb0996114b2c25f38f",
    "U2": "27217c6278241ea5879780043870f08ec9948b2450cce07f8e5ab3f299221cce",
}
sys.path[:0] = [str(HERE.parent / s) for s in ("geometry", "paired")]
import prepare_view as view
from prepare_view import AMBER, BLUE, COLORS, INK, LABELS, LUNG, PAPER, PINK, SUB, label
from landmarks import HIST, PRIVATE, SAVED, read, require, sha


def read_plans(who):
    # Literal identity pins only. Do not execute code from the earlier study.
    source = BACK / "small_arrays/tissue_fields.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    pins, = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             and getattr(n.targets[0], "id", None) == "PLAN_HASHES"]
    jobs = read(HIST / BACK.name / "small_arrays/fields/manifest.local.json")["jobs"]
    plans, hashes = {}, {}
    for family in ("small", "extended"):
        path, = [Path(j["source_plan"]) for j in jobs
                 if j["participant"] == who and j["family"] == family]
        hashes[family] = sha(path)
        require(hashes[family] == pins[who, family], "posterior plan or participant")
        plans[family] = read(path)
    small, large = plans.values()
    name = small["subject"]
    config = SAVED / name / "configuration.local.json"
    hashes["configuration"] = sha(config)
    for plan in plans.values():
        require(plan["subject"] == name and Path(plan["configuration_path"]) == config,
                "posterior anatomy")
        require(any(s["path"] == str(config) and s["sha256"] == hashes["configuration"]
                    for s in plan["sources"]), "configuration pin")
        require(plan["native_body_sha256"] == small["native_body_sha256"] and
                plan["nominal_diameter_mm"] == 5, "posterior surface")
    hashes["trace_surface"] = sha(Path(small["native_body"]))
    require(hashes["trace_surface"] == small["native_body_sha256"], "posterior STL")
    cfg = read(config)
    require(cfg["coordinates"] == dict(nifti_frame="RAS", geometry_frame="LPS", units="mm"),
            "coordinate system")
    audit = read(PRIVATE / (name + ".local.json"))
    require(sha(Path(cfg["inputs"]["ct"])) == audit["ct"], "posterior CT")
    return name, plans, hashes


def back_points(plan, side, size):
    row, = [r for r in plan["contacts"] if r["id"] == f"{side}_L{size}"]
    require(row["side"] == side and row["size_mm"] == size and
            row["roles"] == ["I+", "U+", "U-", "I-"], "posterior polarity or size")
    offsets = size * np.array([-.5, -.25, .25, .5])
    np.testing.assert_array_equal(row["arc_offsets_mm"], offsets)
    trace = plan["traces"][side]
    xyz = np.asarray(trace["xyz_lps_mm"])
    arc = np.asarray(trace["arc_offset_mm"])
    require(np.all(np.diff(xyz[:, 2]) > 0) and arc[0] <= offsets[0] and arc[-1] >= offsets[-1],
            "posterior trace direction or extent")
    np.testing.assert_allclose(np.diff(arc), np.linalg.norm(np.diff(xyz, axis=0), axis=1),
                               rtol=0, atol=1e-9)
    points = np.column_stack([np.interp(offsets, arc, axis) for axis in xyz.T])
    raw = np.array(row["native_centres_lps_mm"])
    np.testing.assert_allclose(points, raw, atol=1e-9, rtol=0)
    require(np.all(np.diff(raw[:, 2]) > 0), "pole order")
    return raw


def load_inputs(who, archive):
    journal = HERE.parents[2] / "ЖУРНАЛ_РЕШЕНИЙ.md"
    require(any(line.startswith("## ") and "СКТ2 и ЭС2 · Перед" in line
                for line in journal.read_text(encoding="utf-8-sig").splitlines()), "stage record")
    require("/private/" in (HERE/".gitignore").read_text().splitlines(), "private folder policy")
    name, plans, hashes = read_plans(who)
    r = view.load(name, archive)
    require(r["audit"] == read(PRIVATE / (name + ".local.json")), "changed CT reference")
    ct, mask, step, origin = view.source_arrays(r)
    lo, hi = origin - step / 2, origin + step * (np.array(ct.shape) - .5)
    points = {f"T{i}": q for i, q in enumerate(r["raw"].reshape(6, 4, 3), 2)}
    for side, prefix in [("right", "R"), ("left", "L")]:
        for size in SIZES:
            plan = plans["extended" if size == 200 else "small"]
            q = back_points(plan, side, size)
            if size == 140:
                np.testing.assert_array_equal(q, back_points(plans["extended"], side, size))
            require(np.all((q > lo) & (q < hi)), "posterior CT coverage")
            mid = (lo + hi) / 2
            require(np.all((q[:, 0] - mid[0]) * (-1 if side == "right" else 1) > 0)
                    and np.all(q[:, 1] > mid[1]), "posterior side")
            points[prefix + str(size)] = q
    r.update(who=who, ct_data=ct, mask=mask, step=step, origin=origin, lo=lo, hi=hi,
             points=points, posterior_hashes=hashes)
    return r


def project(r):
    ct, mask, spacing = r["ct_data"], r["mask"], r["step"]
    # Back view looks along decreasing LPS y, with anatomical right on screen right.
    r["planes"] = [view.front(ct, mask, spacing),
                   view.front(ct[::-1, ::-1], lambda k: mask(k)[::-1, ::-1], spacing)]


def tile(r, code, back, pts=None):
    lo, hi = r["lo"], r["hi"]
    x = (hi[0], lo[0]) if back else (lo[0], hi[0])
    plane = r["planes"][int(back)].copy()
    if pts is None:
        pts = r["points"][code]
    if r["who"] == "U1" and code == "T3":
        # Both I centres are less than one marker radius from the top of the original CT.
        height = plane.height
        upper = Image.new("RGB", (plane.width, height + 80), "#08111a")
        upper.paste(plane, (0, 40))
        dz = 40 * (hi[2] - lo[2]) / height
        view.annotate(upper, pts, (*x, lo[2]-dz, hi[2]+dz), LABELS, COLORS)
        overlay = ImageDraw.Draw(upper)
        for a, _, z in pts[[0, 3]]:
            u = round(plane.width * (a-x[0])/(x[1]-x[0]))
            v = round(height*(hi[2]-z)/(hi[2]-lo[2]))+40
            overlay.ellipse((u-16, v-16, u+16, v+16), outline=PINK, width=3)
        plane = upper
    else:
        view.annotate(plane, pts, (*x, lo[2], hi[2]), LABELS, COLORS)
    image = Image.new("RGB", (912, 714), "#08111a")
    require(plane.width <= image.width and plane.height <= image.height, "unexpected CT dimensions")
    image.paste(plane, ((image.width-plane.width)//2, (image.height-plane.height)//2))
    draw = ImageDraw.Draw(image)
    for u, t in zip((34, 878), "ЛП" if back else "ПЛ"):
        label(draw, (u, 37), t, 30, SUB, True, "mm")
    draw.line((28, 668, 128, 668), INK, 3)
    for u in (28, 128):
        draw.line((u, 660, u, 676), INK, 3)
    label(draw, (78, 645), "50 мм", 20, INK, True, "mm")
    return image


def freeze(path, payload):
    if path.exists():
        require(path.read_bytes() == payload, f"{path.name} differs, preserve earlier version")
    else:
        with path.open("xb") as file:
            file.write(payload)


def write_json(path, data):
    freeze(path, json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False).encode())


def save(img, name):
    info = PngInfo()
    info.add_text("Status", STATUS)
    info.add_text("Stage", "ES2.2")
    stream = io.BytesIO()
    img.save(stream, format="PNG", pnginfo=info)
    content = stream.getvalue()
    if name in {s + ".png" for s in PEOPLE}:
        require(hashlib.sha256(content).hexdigest() == SHOWN[name[:2]], "first sheet changed")
    freeze(OUT / name, content)
    print(name, "verified", flush=True)


def legend(draw, x, y):
    for col, title, offset in [(AMBER, "I   ток", 0), (BLUE, "V   напряжение", 148),
                               (PINK, "сердце", 412), (LUNG, "лёгкие", 600)]:
        u = x + offset
        draw.ellipse((u-9, y-9, u+9, y+9), fill=col)
        label(draw, (u+19, y), title, 26, INK, True)


def first(r):
    who = r["who"]
    img = Image.new("RGB", (1902, 1820), PAPER)
    draw = ImageDraw.Draw(img)
    label(draw, (30, 43), f"У{who[1]}   /   ТЕПС-4 и задняя сборка справа", 40, INK, True)
    legend(draw, 1092, 46)
    label(draw, (32, 99), "КТ на глубоком вдохе   ·   Две раздельные гипотезы без электродов на руках. Совместной записи груди и спины нет.", 26, SUB)
    for i, size in enumerate((100, 200)):
        y = 138 + 790*i
        draw.rounded_rectangle((24, y, 1878, y+774), 15, fill=view.CARD)
        label(draw, (43, y+28), f"{'АБ'[i]}   /   ТЕПС-4", 28, INK, True)
        label(draw, (926, y+28), "Спереди   ·   правая сторона слева", 24, SUB, False, "rm")
        label(draw, (973, y+28), f"Справа на спине   ·   {size} мм", 28, INK, True)
        label(draw, (1856, y+28), "Сзади   ·   правая сторона справа", 24, SUB, False, "rm")
        img.paste(tile(r, "T4", False), (35, y+52))
        img.paste(tile(r, "R"+str(size), True), (955, y+52))
    source = ("ТЕПС-4 по разметке 40.09, запись не установлена" if who == "U1"
              else "ТЕПС-4 по ручной разметке, 05.10, проба 014, BEI2")
    label(draw, (31, 1741), source + "   ·   Спина по линии КТ, 19.11, BEI1   ·   «Скорпион», 100 кГц", 25, INK)
    label(draw, (31, 1786), "Исходные центры. Размер меток условный. Знаки полюсов взяты из разметки. Точное положение на коже не измерено.", 24, SUB)
    save(img, who + ".png")
    write_json(OUT / (who + "_shown.json"), dict(
        participant=who, status=STATUS, png=SHOWN[who], revision=1, roles=LABELS,
        ct=r["audit"]["ct"], placement=r["audit"]["placement_sha256"],
        posterior=r["posterior_hashes"], variants=[["T4", "R100"], ["T4", "R200"]],
        source_lps_mm={k:r["points"][k].tolist() for k in ("T4", "R100", "R200")}))
    require(sha(OUT / (who + "_shown.json")) == CENTRES[who], "shown coordinates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for who in PEOPLE:
        print(who, flush=True)
        data = load_inputs(who, args.archive)
        project(data)
        first(data)
        del data


if __name__ == "__main__":
    main()
