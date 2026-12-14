"""HEIT-R2-H3. Single-pass measurements of existing 3D segmentations. No fitting."""
import csv
import hashlib
import json
import os
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "H3"
NB = HERE.parents[3]
WORK = NB / ".notebook-runs" / HERE.parents[1].name / "round2" / "H3"
PREV = WORK.parents[1] / "H3"
J, S = "EIT_JUL_L", "EIT_SEP1_M"
C4 = ["LA", "LV", "RA", "RV"]
LABELS = dict(zip(C4 + ["Ao", "PA", "M"],
                  ["heart_atrium_left", "heart_ventricle_left", "heart_atrium_right",
                   "heart_ventricle_right", "aorta", "pulmonary_artery", "heart_myocardium"]))
SCHEDULE = {1: [14,23,33,43,53,62,72,82,92], 2: [1,11,21]}
PINS = {PREV / "ct.inputs.json": "baa6a515076b9ad6c53590708f919590e4abdde9d0077888f68ea85491881909",
        PREV / "phase_masks.csv": "e02017bbb2c63c44eafa80a471f639c6eb699e604957361ae489170d38685e27",
        OLD / "ct_static.csv": "c6699b58b222c934641a50c4db6e4a5e7892eee8f9dd31b9207a0e3a56ba599b",
        OLD / "ct_changes.csv": "d4b1bb8a35dd88262526a2676425bff577f7cc8195ecad0971f08130fc4c37a6",
        OLD / "SHA256SUMS.txt": "5852fed813595de0165023aa194f267947effc20b032e0e086968611f786f822"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        for row in rows:
            require(set(row) == set(rows[0]), "columns")
            wr.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k,v in row.items()})


def touch(a, b):
    """Number of a voxels with >=1 face sharing a b voxel. Ignore out-of-scan faces."""
    edge = np.zeros_like(a, dtype=bool)
    for ax in range(3):
        q, other = (m.swapaxes(0, ax) for m in (edge, b))
        q[1:] |= other[:-1]
        q[:-1] |= other[1:]
    return int(np.count_nonzero(a & edge))


def bounds(mask):
    slides = []
    for axis in range(3):
        nz = np.flatnonzero(np.any(mask, axis=tuple(i for i in range(3) if i!=axis)))
        slides.append(slice(max(0, nz[0]-1), nz[-1]+2))
    return tuple(slides)


def anatomy(folder, reference, dynamic):
    product = "products_v2" if dynamic else "cardiac_products"
    base = folder.parents[1]
    src = nib.load(base / product / folder.name / "whole_heart.nii.gz")
    size = abs(float(np.linalg.det(src.affine[:3, :3]))) / 1000
    out = dict(voxel_ml=size)
    out.update({"pitch_"+ax+"_mm": float(sz) for ax,sz in zip("xyz", src.header.get_zooms())})
    whole = np.asarray(src.dataobj) > 0
    lab = np.zeros_like(whole, dtype=np.uint8)
    def read_label(file):
        m = nib.load(file)
        np.testing.assert_allclose(m.affine, src.affine, rtol=0, atol=1e-5)
        require(m.shape == src.shape, "Grid mismatch")
        b = np.asarray(m.dataobj) > 0
        require(b.any() and not np.any((lab!=0) & b), "Empty or overlapping classes")
        return b

    for idx, (short, full) in enumerate(LABELS.items(), 1):
        m = read_label(folder / "heartchambers_highres" / (full+".nii.gz"))
        lab[m] = idx
        out[short+"_edge"] = int(any(m.take([0,-1],axis=axis).any() for axis in range(3)))
        np.testing.assert_allclose(m.sum()*size, float(reference[full+"_ml"]), rtol=0, atol=1e-7)
        if idx<=4:
            np.testing.assert_allclose((m & whole).sum()*size, float(reference[full+"_inside_ml"]),
                                       rtol=0, atol=1e-7)
    roi = bounds(whole | (lab!=0))
    data = lab[roi]
    h = whole[roi]
    d = {k:data==i for i,k in enumerate(LABELS,1)}
    d["H"] = h
    d["A"] = d["LA"] | d["RA"]
    d["V"] = d["LV"] | d["RV"]
    d["B"] = d["A"] | d["V"]
    d["BAo"] = d["B"] | d["Ao"]
    d["BPA"] = d["B"] | d["PA"]
    d["BU"] = d["BAo"] | d["PA"]
    for k in ("LV","A","V","B","BU"):
        d[k+"in"] = d[k] & h
    for k, a in d.items():
        out[k+"_n"] = int(a.sum())
        out[k+"_skin_n"] = touch(a, ~a)
    for src_key, dst_key in [("LA","LV"), ("LV","LA"), ("RA","RV"), ("RV","RA")]:
        out[src_key+"_to_"+dst_key+"_n"] = touch(d[src_key], d[dst_key])
    for key, check in (("H","exterior"), ("B","B"), ("Bin","inside"), ("BU","Bv")):
        np.testing.assert_allclose(out[key+"_n"]*size, float(reference[check+"_ml"]), rtol=0, atol=1e-7)
    del d, data, h, whole
    lab.fill(0)
    for idx, k in enumerate(C4, 1):
        if dynamic:
            m = read_label(base / "automatic_masks" / folder.name / (LABELS[k]+".nii.gz"))
            lab[m] = idx
            np.testing.assert_allclose(m.sum()*size, float(reference[LABELS[k]+"_v1_ml"]), rtol=0, atol=1e-7)
    for key, indices in {"LA1":[1], "LV1":[2], "RA1":[3], "RV1":[4], "A1":[1,3], "V1":[2,4],
                         "B1":[1,2,3,4]}.items():
        if dynamic:
            a = (lab>0) if len(indices)==4 else (lab==indices[0])
            if len(indices)==2:
                a |= lab==indices[1]
            a = a[bounds(a)]
            out[key+"_n"], out[key+"_skin_n"] = int(a.sum()), touch(a, ~a)
        else:
            out[key+"_n"], out[key+"_skin_n"] = "", ""
    return out


def extract():
    WORK.mkdir(exist_ok=True, parents=True)
    raw = json.loads((PREV/"ct.inputs.json").read_text(encoding="utf-8-sig"))
    pins = {Path(path): val for path,val in raw.items()}
    for path, digest in {**PINS, **pins}.items():
        require(path.is_file() and sha(path)==digest, "Source drift: "+path.name)
    timing = next(path for path in pins if path.name=="chamber_volumes_by_rr.csv")
    manifest = next(path for path in pins if path.name=="conversion_manifest.json")
    dyn = next(path for path in pins if "products_v2" in path.parts).parents[2]
    stat = manifest.parents[1]
    meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
    require(meta["status"]=="static_embedded_ct_not_4d" and meta["phase_count"]==1 and
            str(meta["source_series_number"])=="303", "Static provenance")
    times = [r for r in table(timing) if r["subject"]==dyn.name]
    data = table(PREV/"phase_masks.csv")
    require(len(times)==len(data)==12, "Invalid frames")
    results = []
    for rr, pct in SCHEDULE.items():
        group = [r for r in times if int(r["cycle_index"])+1 == rr]
        require([float(r["phase_percent_within_cycle"]) for r in group]==pct, "Bad phase order")
        for r,q in zip(group, pct):
            dt = float(r["rr_interval_ms"])
            t = float(r["time_after_cycle_r_ms"])
            np.testing.assert_allclose([dt,t],[1000*(float(r["rpeak_end_s"])-float(r["rpeak_start_s"])),
                                             dt*q/100], rtol=0, atol=1e-6)
            frame = data[len(results)]
            require((int(frame["rr"]),int(frame["phase"]))==(rr,q), "Bad alignment")
            for key in ["exterior"] + [LABELS[k] for k in C4]:
                v = float(r[("whole_heart" if key=="exterior" else key)+"_ml"])
                np.testing.assert_allclose(v, float(frame[key+"_ml"]), rtol=0, atol=.001)
            obj = anatomy(dyn/"automatic_masks_v2"/r["phase_id"], frame, True)
            results.append(dict(series=J,rr=rr,pct=q,t_ms=t,rr_ms=dt,
                                resolution_ms=float(r["temporal_resolution_ms"]), **obj))
            print(rr,q,"ok",flush=True)
    obj = anatomy(stat/"cardiac_masks"/"phase_00", table(OLD/"ct_static.csv")[0], False)
    results.append(dict(series=S,rr="",pct="",t_ms="",rr_ms="",resolution_ms="", **obj))
    dump(WORK/"masks.csv",results)
    info = {str(path):value for path,value in {**pins,**PINS}.items()}
    (WORK/"sources.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
    print(len(results),"3D grids and",len(info),"SHA-256 verified")


if __name__=="__main__":
    extract()
