"""Read coded contact polygons in mm. Never export coordinates or mask paths."""
from sources import ROOT, ES, EL, load, read, source, check, Path
import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

ROLES = ("I+", "V+", "V−", "I−")
LABELS = ["body_trunc", "body_extremities", "sternum"]
for side in ("left", "right"):
    LABELS.extend([f"{s}_{side}" for s in ("humerus", "clavicula", "scapula")])
    LABELS.extend([f"rib_{side}_{n}" for n in range(1,13)])


def images(s, data):
    ct = data["contacts_source"]
    config = load(ROOT/"configs/scorpion_canonical_stl.json")
    entry, = [e for e in config["subjects"] if e["source_passport_sha256"] == ct["mask_passport"]]
    info = load(source(ROOT/entry["source_passport"], s+"/masks", ct["mask_passport"], True))
    check(info["ct_sha256"] == ct["ct"] and data["units"] == "LPS mm, mm2", "CT reference")
    aff = np.array(ct["affine_lps"])
    shape = None
    groups = {k:[] for k in ("extremities","thorax","shoulder","humerus")}
    for label in LABELS:
        (p, h), = [(Path(p), h) for p,h in info["sources"].items() if Path(p).name == label+".nii.gz"]
        obj = nib.load(source(p, s+"/"+label, h, True))
        check(np.allclose(np.diag([-1,-1,1,1])@obj.affine,aff,atol=1e-5,rtol=0), "affine")
        check(shape is None or shape == obj.shape, "mask grid")
        shape = obj.shape
        mask = np.asanyarray(obj.dataobj)
        if label == "body_trunc":
            trunk = mask
            continue
        group = ("thorax" if label.startswith(("rib_","sternum")) else
                 "shoulder" if label.startswith(("clavicula","scapula")) else
                 "humerus" if label.startswith("humerus") else "extremities")
        flat = np.flatnonzero(mask.ravel(order="F"))
        coords = np.array(np.unravel_index(flat,mask.shape,order="F")).T
        groups[group].append(nib.affines.apply_affine(aff,coords))
    trees = {k:cKDTree(np.vstack(v)) for k,v in groups.items()}
    check(all(trees[k].n for k in ("thorax","humerus","shoulder")), "empty landmark")
    return aff, trunk, trees


def distance_trunk(points, aff, mask):
    # Crop with a certified lower bound on distance to every omitted centre.
    ijk = nib.affines.apply_affine(np.linalg.inv(aff),points)
    spacing = np.linalg.svd(aff[:3,:3],compute_uv=False).min()
    for pad in (10,30,60):
        start = np.maximum(0,np.floor(ijk.min(axis=0)).astype(int)-pad)
        stop = np.minimum(mask.shape,np.ceil(ijk.max(axis=0)).astype(int)+1+pad)
        idx = np.argwhere(mask[tuple(map(slice,start,stop))]) + start
        if len(idx):
            ds = cKDTree(nib.affines.apply_affine(aff,idx)).query(points)[0]
            if ds.max() < spacing*pad:
                return ds
    raise ValueError("trunk coverage")


def examine(x, data, aff, trunk, trees):
    points = [x[k] for k in ("raw","skin","model")]
    if "polygons" in x:
        points.append(x["centre"])
        points.extend(np.vstack(x["polygons"]))
    points = np.asarray(points)
    d = {k:t.query(points[:4])[0] for k,t in trees.items() if t.n}
    d["trunk"] = distance_trunk(points, aff, trunk)
    # Minimum distance to either semi-infinite lateral cylinder (including 0.5 mm inset).
    ax = points[:,0]
    gaps = []
    for i, j in enumerate(sorted(data["joins"],key=lambda t:t["x_mm"])):
        dx = np.maximum((ax-j["x_mm"])*(1 if i==0 else -1)-.5, 0)
        dr = np.maximum(np.linalg.norm(points[:,1:]-j["centre_yz_mm"],axis=1)-j["radius_mm"], 0)
        gaps.append(np.hypot(dx,dr))
    check(len(gaps)==2, "arm count")
    d["arm"] = np.minimum(*gaps)
    return points, d


def scan(s):
    folder = ES/"placements/private"
    f = s+"_contacts.json"
    expected = load(folder/"manifest_CT.json")["products"][f]
    d = load(source(folder/f,s+"/contacts",expected,True))
    check(d["participant"] == s, "subject")
    grids = []
    for level in range(3):
        pads = ES/f"refinement/pads/private/{s}_L{level}"
        header = load(pads/"ready.json")
        check(header["contacts_sha"]==expected and header["subject"]==s and header["level"]==level
              and tuple(header["roles"])==ROLES,"contact registry")
        geom = load(source(pads/"geometry.json",s+f"/pads_L{level}",header["geometry_sha"],True))
        grids.append(geom["contacts"])
    images_s = images(s,d)
    for k in range(2,8):
        lead = f"T{k}"
        group = d["leads"][lead]
        check(tuple(x["role"] for x in group) == ROLES, "contact order")
        for i,x in enumerate(group,1):
            if lead=="T4" or (s=="U2" and lead=="T3"):
                polygons = list(x["polygons"])
                for g in grids:
                    q = g[f"{lead}_{i}"]
                    check(x["raw"]==q["raw"] and x["model"]==q["model"] and
                          np.linalg.norm(np.subtract(q["centre"],x["centre"]))<1e-8 and
                          np.linalg.norm(np.subtract(q["projected"],x["model"]))<1e-8,
                          "different pad centre")
                    polygons.extend(q["polygons"])
                x = dict(x,polygons=polygons)
            pts, ds = examine(x,d,*images_s)
            yield lead, x, pts, ds, np.linalg.norm(images_s[0][:3,:3],ord="fro")

def membership(gap, radius):
    # Both distance functions are 1-Lipschitz. Every triangle lies in the enclosing ball.
    if min(gap[:3]) > 0 and gap[3] > 2*radius:
        return "nearer_thorax"
    if max(gap[:3]) < 0 and gap[3] < -2*radius:
        return "nearer_humerus"
    return "ambiguous"


def table():
    rows = read(source(EL/"views/contacts.csv","III/contact_QC"))
    results = []
    for s in ("U1","U2"):
        for lead, x, pts, d, diagonal in scan(s):
            excluded = s=="U1" and lead=="T3"
            check(excluded == ("polygons" not in x), "excluded pads")
            view = [y for y in rows if y["subject"]==s and y["lead"]==lead and y["role"]==x["role"]]
            in_iii = lead=="T4" or (s=="U2" and lead=="T3")
            check(len(view)==len({(y["shape"],y["level"]) for y in view})==18*int(in_iii) and all(y["moved"]=="0" and
                  max(abs(float(y[k])) for k in ("centre_error_mm","area_error_mm2")) < 1e-5
                  and y["flag"]=="" for y in view), "pad QC")
            gap = d["humerus"]-d["thorax"]
            radius = np.linalg.norm(pts[4:]-pts[3],axis=1).max() if not excluded else 0
            status = x["status"] if excluded else membership(gap,radius)
            i = 2 if excluded else 3
            clear = d["arm"][i]-radius
            if not excluded:
                check(not x["cut"] and clear>0 and abs(x["area"]-np.pi*2.5**2)<1e-4, "contact")
                check(d["trunk"][2:].max()<diagonal,"projected pad far from trunk mask")
                if "extremities" in d:
                    check(d["extremities"][3]-d["trunk"][3]>2*radius,"mask margin")
            results.append(dict(subject=s,lead=lead,role=x["role"],status=status,in_III=int(in_iii),
                QC_checks=len(view),raw_to_model_mm=float(np.linalg.norm(pts[0]-pts[2])),
                raw_gap_mm=gap[0],skin_gap_mm=gap[1],model_gap_mm=gap[2],
                radius_bound_mm="" if excluded else radius,thorax_mm=d["thorax"][i],
                girdle_mm=d["shoulder"][i],humerus_mm=d["humerus"][i],
                trunc_sample_max_mm=d["trunk"][2:].max(),
                limb_mm=d["extremities"][i] if "extremities" in d else "",
                artificial_clearance_lower_mm="" if excluded else clear))
    return results
