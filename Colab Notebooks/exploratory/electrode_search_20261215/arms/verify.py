"""Reopen all generated assets and verify the compact geometry against archived sources."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor
from scipy.io import loadmat

from sources import HERE, OUTPUT, STATUS, read, require, sha, stage
from scenarios import MATERIALS, SHAPES
from prepare_view import COLORS


def near(x, y, tol=1e-8):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol)


def rows(root, table):
    with (root/"tables"/(table+".csv")).open(encoding="utf-8") as file:
        data = list(csv.DictReader(file))
    require(data and all(r["status"] == STATUS and r["code"] in ("U1", "U2") for r in data),
            "table scope")
    return data


def verify(tag, with_placements=False, export=False):
    stage()
    require(tag.isalnum(), "local tag")
    root = OUTPUT/tag
    info = read(root/"manifest.json")
    require(info["status"] == STATUS and info["electric_solutions"] == 0, "scope")
    require(len(info["products"]) == 51, "expected 9 tables, 32 arrays and 10 images")
    for path, digest in info["products"].items():
        require(sha(root/path) == digest, "output SHA mismatch")
    for path, digest in info["scripts"].items():
        require(sha(HERE.parent/path) == digest, "program SHA mismatch")
    sizes = dict(contacts=56, forms=28, materials=140, regions=84, sections=20,
                 continuity=56, masks=2, junctions=28, pilot=24)
    tables = {k: rows(root, k) for k in sizes}
    for key in sizes:
        require(len(tables[key]) == sizes[key], "unexpected table length")
    for r in tables["materials"]:
        require(int(r["gaps"]) == int(r["overlap"]) == 0, "material mask gap")
    for r in tables["continuity"]:
        require(int(r["components"]) == 1, "disconnected distal region")
    for code in ("U1", "U2"):
        files = info["inputs"][code]["files"]
        for item in files.values():
            require(sha(Path(item["path"])) == item["sha256"], "input hash")
        mesh = loadmat(files["mesh.mat"]["path"], variable_names=["nodes_mm", "elems"])
        e = mesh["elems"].astype(int)-1
        xyz = mesh["nodes_mm"]
        ref = read(Path(files["reference"]["path"]))
        affine = np.array(ref["affine_lps"])
        raw = np.array(ref["arm_lps_mm"])
        if with_placements:
            data = read(HERE.parent/"placements"/"private"/(code+"_arm_transfer.json"))
            require(data["participant"] == code and data["status"] == STATUS, "foreign participant")
        for img in (root/code).glob("*.png"):
            with Image.open(img) as screen:
                screen.verify()
        with Image.open(root/code/"arms_top.png") as screen:
            require(screen.size == (1920, 2150), "unexpected CT canvas")
            # In both views X increases towards the anatomical left.
            # Posterior direction is up in the top projection.
            import nibabel as nib
            image = nib.load(files["ct"]["path"])
            spacing = np.abs(affine[:3, :3]).sum(1)
            high = affine[:3, 3]+affine[:3, :3] @ (np.array(image.shape)-.5)
            top = 1088+round((900-round(2*spacing[1]*image.shape[0]))/2)
            for i, p in enumerate(raw):
                x = round(960+2*p[0])
                require((x < 960) == (i < 2), "laterality")
                for y in (round(284+2*(high[2]-p[2])), round(top+2*(high[1]-p[1]))):
                    require(screen.getpixel((x+6, y)) == ImageColor.getrgb(COLORS[i]), "marker pixel")
        for side, positions in (("R", [0, 1]), ("L", [3, 2])):
            path = root/code/side
            with np.load(path/"reference.npz") as f:
                ids = f["ids"]
                require(np.intersect1d(ids, f["joint"]).size == 0, "joint intersects extension")
                np.testing.assert_array_equal(raw[positions], f["projected"])
                faces = (f["faces_i"], f["faces_v"])
                if with_placements:
                    for k, idx in enumerate(positions):
                        p = data["items"][idx]
                        require(p["role"] == ("I+", "V+", "V−", "I−")[idx] and p["side"] == side,
                                "other pole")
                        for key, entry in (("first", "input"), ("raw", "reconstructed"),
                                           ("projected", "projected")):
                            near(f[key][k], p[entry])
                        row, = [r for r in tables["contacts"] if r["code"] == code and
                                r["role"] == p["role"].replace("−", "-") and r["shape"] == "reference"]
                        for field in ("actual_mm2", "initial_to_raw_mm", "raw_to_reference_mm",
                                      "initial_to_reference_mm", "reference_to_patch_centroid_mm"):
                            near(float(row[field]), p[field], 1.e-6)
            for shape in SHAPES:
                select = lambda k: [r for r in tables[k] if r["code"] == code
                                     and r["side"] == side and r["shape"] == shape]
                with np.load(path/(shape+"_change.npz")) as f:
                    x = xyz.copy()
                    x[f["nodes"]] = f["xyz_mm"]
                    shift = np.array([0, 0, -.25 if shape == "shift" else 0])
                    near(f["points_mm"], raw[positions]+shift)
                    for face in faces:
                        near(x[face], xyz[face]+shift)
                    q = x[e[ids]]
                    vol = np.linalg.det(q[:, 1:]-q[:, :1])/6000
                    near(vol, f["volume_ml"])
                    require(vol.min() > 0, "negative volume")
                    near(vol.sum(), float(select("forms")[0]["distal_ml"]))
                    near(sum(float(r["volume_ml"]) for r in select("regions")), vol.sum())
                    for material in MATERIALS:
                        row, = [r for r in select("materials") if r["material"] == material]
                        bone = vol @ f["bone"] if material in ("core", "both") else 0
                        fat = vol @ f["fat"] if material in ("layer10", "both") else 0
                        if material == "mixed10":
                            fat = .1*vol.sum()
                        near([vol.sum()-bone-fat, bone, fat],
                             [float(row[t+"_ml"]) for t in ("soft", "bone", "fat")])
                    near(vol @ f["fat"], vol.sum()*.1)
    if export:
        (HERE/"tables").mkdir(exist_ok=True)
    for name in sizes:
        source = root/"tables"/(name+".csv")
        target = HERE/"tables"/source.name
        if export and not target.exists():
            with target.open("xb") as f:
                f.write(source.read_bytes())
        require(target.read_bytes().replace(b"\r\n", b"\n") == source.read_bytes(), "changed table")
    print("verified", sha(root/"manifest.json"), sizes, "placements", with_placements)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--placements", action="store_true")
    cli.add_argument("--export", action="store_true")
    args = cli.parse_args()
    verify(args.tag, args.placements, args.export)
