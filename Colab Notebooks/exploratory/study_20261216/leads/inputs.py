"""Read-only recovery. All exported labels are aliases, never patient paths."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import io
import json
import sys
import os

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
ES = EXP / "electrode_search_20261215"
KR = EXP / "critical_review_20261216"
SC = EXP / "scorpion_20261214"
BACK = EXP / "back_measurement_20261123"
PAIRED = EXP.parent / ".notebook-runs" / ES.name / "paired"
SUBJECTS = ("U1", "U2")
COLUMNS = ("Z", "S", "F", "L", "H", "B")
TISSUE = ("soft_background", "fat", "lung", "heart", "bone")
PARTS = "near_I near_V distal_rest join other_soft lung bone heart fat".split()
STATES = ("L1_fresh", "L2_inherit", "L2_fresh")
REF = "reference_soft"
LOG = {}
HASH = {}
REGISTRY = "faf79c08cdf83a0717ed56ab88751b7cfeccbdf1167226ac363c08bd943936f3"
PROFILE = "itis_v5_lf_gabriel_screening_100000hz_v2"
PLANS = ("33a951b3ebe19fbf22df80770667cddccecdfbc709595c185d6eeca083b997bc",
         "19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36",
         "b811bed3d7a3c024d6b0cb9e490fb55dd83bcfd5c83e420720426171cdad2fd8")
RUNS = [ES / k / "private/runs" / v for k, v in zip(
    ("series", "refinement", "arm_series/electric"), PLANS, strict=True)]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read(path, tag=None, binary=False):
    data = path.read_bytes()
    if not binary:
        data = data.replace(b"\r\n", b"\n")
    key = tag or path.relative_to(EXP).as_posix()
    h = digest(data)
    require(LOG.setdefault(key, h) == h == HASH.get(key, h), "changed source "+key)
    return data


def table(path, tag=None):
    return list(csv.DictReader(io.StringIO(read(path, tag).decode("utf-8-sig"))))


def private(path, name):
    return json.loads(read(path, name, True))


def inputs():
    HASH.update({x["source"]: x["sha256_LF"] for x in table(KR/"sources.csv")})
    HASH.update({"back_measurement_20261123/small_arrays/tissue_fields.csv":
                 "a5c993b8475d2c8d78e855444348bc2f541426471b082589e97f627b47942429",
                 "back_measurement_20261123/ttrkg_transfer/arm_fields.csv":
                 "dea6f8d2863a84070387864ec64e91b106bc7cf0b5567d92926a18d3f6c38d2a"})
    require(tuple(q["plan"] for q in table(KR/"runs.csv")) == PLANS, "series versions")
    require(digest(read(ROOT/"MATLAB_TRKG4_real_subjects/configs/tissue_literature_v2.json",
                        "registry_100kHz")) == REGISTRY, "material registry")
    profiles = []
    for i, d in enumerate(RUNS):
        tag = "plan_"+str(i+1)
        plan = private(d/"plan.json", tag)
        require(LOG[tag] == PLANS[i] and plan["frequency"] == 100000 and plan["device"] == "Scorpion",
                "plan identity")
        profiles.append(plan["rho"]["base"][:9])
    require(profiles[0] == profiles[1] == profiles[2] and len(set(profiles[0][:5])) == 1, "rho")
    return profiles[0]


@dataclass
class Group:
    source: str
    subject: str
    names: tuple
    # shape (number of mesh states, number of installed channels, 6)
    data: np.ndarray
    case: str = REF
    details: np.ndarray | None = None

    def __post_init__(self):
        require(self.subject in SUBJECTS and len(self.names) == len(set(self.names)), "identity")
        require(not (self.subject == "U1" and "T3" in self.names), "CT cut")
        require(self.data.shape in [(n,len(self.names),6) for n in (1,3)]
                and np.isfinite(self.data).all() and (self.data[...,0] > 0).all(), "channel matrix")

    @property
    def key(self):
        return dict(series=self.source, subject=self.subject, leads="+".join(self.names),
                    caution="posterior_contour" if any(k in ("R100","R200") for k in self.names) else "",
                    disputed_U2=int(self.subject=="U2" and any(k in ("R100","R200") for k in self.names)))

    @property
    def base(self):
        return "_".join((self.subject,*self.names))

    @property
    def last(self):
        return self.data[-1]


def fold(z, j):
    x = np.asarray(j, float)
    require(x.shape in [(9,), (11,)], "tissue order")
    return [float(z), sum(x[:5]), x[8]+(x[10] if len(x)==11 else 0), x[5], x[7],
            x[6]+(x[9] if len(x)==11 else 0)]


def qc(row):
    require(0 <= float(row["system_relative_residual"]) < 1e-7 and
            0 <= float(row["reciprocity_ohm"]) < 1e-7, "numerical control")


def posterior(profile):
    """Single-channel reference only. The extra 140 mm rows form a separate mesh check."""
    rho = np.array(profile)[[0,8,5,7,6]]
    rows = (table(BACK/"small_arrays/tissue_fields.csv") +
            table(BACK/"ttrkg_transfer/arm_fields.csv"))
    groups = defaultdict(dict)
    for r in rows:
        if r["scenario"] != "gabriel100_proxy":
            continue
        require(r["frequency_hz"]=="100000" and r["registry_sha256"]==REGISTRY and
                r["role"] in ("primary","mesh_bridge_only"), "posterior source")
        qc(r)
        if "size_mm" in r:
            require(r["profile_id"] == PROFILE, "posterior rho")
            lead = {"back_right":"R","back_left":"L"}[r["placement"]]+r["size_mm"]
        else:
            require(r["arm_I_U_step_mm"]=="100", "A scale")
            lead = "A"
        k = r["participant"], lead, r["role"]
        require(r["tissue"] not in groups[k], "duplicate entry")
        groups[k][r["tissue"]] = r
    out, bridge = [], []
    for (p,k,role), d in sorted(groups.items()):
        ordered = [d[x] for x in TISSUE]
        require(len(d)==5 and len({r["Z_ohm"] for r in ordered})==1, "single original")
        np.testing.assert_allclose([float(r["rho_ohm_m"]) for r in ordered], rho, rtol=1e-10)
        values = np.array([float(ordered[0]["Z_ohm"]), *[float(r["J_logrho_ohm"]) for r in ordered]])
        a = Group("single", p, (k,), values[None,None,:])
        if role=="primary":
            out.append(a)
        else:
            require(k[1:]=="140", "mesh bridge")
            bridge.append(a)
    require(len(out)==18 and len(bridge)==4, "single coverage")
    return out, bridge


def spatial(singles):
    detail = defaultdict(dict)
    shells = defaultdict(list)
    for x in table(SC/"spatial.csv"):
        key = x["person"], x["lead"].replace("arm","A")
        require(x["tissue"] not in detail[key], "duplicate spatial row")
        detail[key][x["tissue"]] = x
    for x in table(SC/"shells.csv"):
        shells[x["person"], x["lead"].replace("arm","A"), x["tissue"]].append(x)
    results = []
    for g in singles:
        key = g.subject, g.names[0]
        values = detail[key]
        for j,t in enumerate(TISSUE):
            v = shells[(*key,t)]
            a = float(values[t]["absolute_element_sum_ohm"])
            b = float(values[t]["J_ohm"])
            require(a >= abs(b)-1e-9 and len(v)>1, "spatial magnitude")
            np.testing.assert_allclose([sum(float(q["signed_J_ohm"]) for q in v),
                                        sum(float(q["sum_abs_element_J_ohm"]) for q in v),
                                        g.last[0,j+1]], [b,a,b], rtol=1e-8, atol=1e-9)
        def val(t, col):
            return float(values[t][col])
        def gross(t):
            return val(t, "absolute_element_sum_ohm")
        total = sum(gross(t) for t in TISSUE)
        results.append(dict(subject=g.subject, channel=key[1], sum_abs_ohm=total,
                            within40_pct=sum(gross(t)*val(t,"within_40mm_pct") for t in TISSUE)/total,
                            soft_signed_to_abs=val(TISSUE[0],"J_ohm")/gross(TISSUE[0]),
                            fat_signed_to_abs=val("fat","J_ohm")/gross("fat"),
                            heart_abs_ohm=gross("heart"), heart_abs_share_pct=100*gross("heart")/total,
                            heart_signed_to_abs=val("heart","J_ohm")/gross("heart"),
                            heart_within80_pct=val("heart","within_80mm_pct")))
    return results


def series_one():
    base = defaultdict(dict)
    for q in table(RUNS[0]/"factors_fields.csv","I/factors_fields.csv"):
        if q["mode"] != "base":
            continue
        k = q["subject"], tuple(q["leads"].split("+"))
        require(q["channel"] not in base[k] and q["level"]=="0" and q["edge"]=="heart", "series I")
        base[k][q["channel"]] = fold(q["Z_ohm"], [q[t] for t in PARTS])
    groups = [Group("I",p,names,np.array([[d[n] for n in names]])) for (p,names),d in base.items()]
    require(len(groups)==31 and sum(len(g.names)==3 for g in groups)==8, "coverage I")
    return groups



def series_three():
    data = defaultdict(dict)
    for q in table(RUNS[2]/"analysis/mesh.csv", "III/analysis/mesh.csv"):
        k = q["base"], q["shape"]+"_"+q["material"], q["channel"]
        require(q["metric"] not in data[k], "duplicate III")
        data[k][q["metric"]] = q
    values, detail = defaultdict(dict), defaultdict(dict)
    for (base,case,n), rows in data.items():
        require(len(rows)==14 and rows["Z_ohm"]["eligible_L2"]=="1", "incomplete III")
        values[base,case][n] = np.array([fold(rows["Z_ohm"][v], [rows["J_"+part+"_ohm"][v]
                                for part in PARTS+["arm_bone","arm_fat"]]) for v in STATES])
        detail[base,case][n] = np.array([[float(rows["J_"+part+"_ohm"][v]) for part in PARTS]
                                        +[float(rows["heart_step_mohm"][v])] for v in STATES])
        require(rows["heart_step_mohm"]["heart_both_L2"]=="1", "step not resolved")
    groups = []
    refs = {(r["setup"],r["lead"]):r for r in table(KR/"channels.csv")}
    for (base,case), d in values.items():
        p,*names = base.split("_")
        g = Group("III",p,tuple(names),np.stack([d[n] for n in names],axis=1),case,
                  np.stack([detail[base,case][n] for n in names],axis=1))
        if case==REF:
            for n, x in zip(names,g.last,strict=True):
                q = refs[base,n]
                np.testing.assert_allclose(x[:5],[float(q["Z_ohm"]),sum(float(q[t]) for t in
                    ("J_arms","J_joint","J_rest_soft")),float(q["J_fat"]),float(q["J_lung"]),
                    float(q["J_heart"])],rtol=1e-10)
        groups.append(g)
    require(len(groups)==480 and len(data)==900, "coverage III")
    return groups


def teps(profile):
    """Use actual two-port pairs and response files. Never read a U1 T3 solve."""
    published = {(x["subject"],x["tepc"],x["level"],x["channel"]):x
                 for x in table(ES/"paired/paired_fields.csv") if x["mode"]=="active"}
    increments = {(x["subject"],x["tepc"],x["channel"],x["tissue"]):x
                  for x in table(ES/"paired/increments.csv")}
    groups, checks = [], []
    for p in SUBJECTS:
        for i in range(2,8):
            if (p,i)==("U1",3):
                continue
            states = []
            for level,mode in ((1,"active"),(2,"inherit"),(2,"active")):
                req = f"cases_active_{p}{level}.json" if mode=="active" else "cases_inherit_U12_U22.json"
                plan = private(PAIRED/req, req)
                name = f"TEPC{i}_{mode}.json"
                data = private(PAIRED/f"{p}_L{level}"/name, f"{p}_L{level}_"+name)
                require(data["subject"]==p and data["tepc"]==i and data["mode"]==mode and
                        data["manifest"]==LOG[req] and plan["profile"]==PROFILE and
                        plan["registry"]==REGISTRY and data["rho"]==profile and
                        plan["rho"]==profile[4:], "pair provenance")
                qc(data["qc"])
                mat = np.array(data["T"])
                require(mat.shape==(4,4) and np.max(abs(mat-mat.T))<1e-7 and
                        np.linalg.eigvalsh(mat)[0]>0, "pair QC")
                block = []
                for j, channel in enumerate(("arm","tepc")):
                    js = np.array(data["J"+channel])
                    row = fold(mat[2*j+1,2*j],js)
                    if mode=="active":
                        x = published[p,str(i),str(level),channel]
                        np.testing.assert_allclose(np.r_[row[0],js],[float(x[k]) for k in ("Z",*PARTS)],
                                                   atol=1e-12,rtol=1e-10)
                    if level==2 and mode=="active":
                        for k, tissue in enumerate(("soft","fat","lung","heart","bone"),1):
                            v = increments[p,str(i),channel,tissue]
                            require(v["pass1"]==v["pass2"]=="1", "stored derivative control")
                            np.testing.assert_allclose(float(v["J"]),row[k],rtol=1e-9,atol=1e-12)
                            checks.append(abs(float(v["fd2"])-row[k]))
                    block.append(row)
                states.append(block)
            groups.append(Group("TEPS",p,("A","T"+str(i)),np.asarray(states)))
    require(len(groups)==11 and len(checks)==110, "TEPS coverage")
    return groups, max(checks)


def geometry():
    """Distance to the nearest occupied voxel centre. Use only the original CT mask and L0 pads."""
    import nibabel as nib
    from scipy.spatial import cKDTree
    cfg = private(ROOT/"configs/scorpion_canonical_stl.json","mask_index")
    folder = ES/"placements/private"
    release = private(folder/"manifest_CT.json","CT_release")
    result = []
    for sub in SUBJECTS:
        name = sub+"_contacts.json"
        data = private(folder/name,name)
        require(data["participant"]==sub and data["units"]=="LPS mm, mm2" and
                release["products"][name]==LOG[name], "approved geometry")
        ident = data["contacts_source"]["mask_passport"]
        src, = [q for q in cfg["subjects"] if q["source_passport_sha256"]==ident]
        tag = sub+"_mask_index"
        passport = private(ROOT/src["source_passport"],tag)
        require(LOG[tag]==ident,"CT identity")
        h = passport["products"]["heart"]["mask_sha256"]
        path, = [Path(p) for p,v in passport["sources"].items() if v==h]
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream,"sha256").hexdigest()==h, "heart mask")
        LOG[sub+"_heart"] = h
        img = nib.load(path)
        aff = np.diag([-1.,-1.,1.,1.]) @ img.affine
        require(img.header.get_xyzt_units()[0] in ("mm","unknown"), "voxel units")
        pts = nib.affines.apply_affine(aff,np.argwhere(np.asanyarray(img.dataobj)>0))
        tree = cKDTree(pts)
        require(len(pts)>0 and np.isfinite(pts).all(), "heart mask shape")
        for lead, items in data["leads"].items():
            require([v["role"] for v in items]==["I+","V+","V−","I−"],"polarity")
            if (sub,lead)==("U1","T3"):
                require(sum(bool(v["cut"]) for v in items)==2, "cut")
                continue
            require(not any(x["cut"] for x in items), "unexpected cut")
            c = np.array([v["centre"] for v in items])
            raw = np.array([v["raw"] for v in items])
            d = tree.query(c,workers=1)[0]
            direct = [np.sqrt(np.min(np.sum((pts-u)**2,axis=1))) for u in c]
            np.testing.assert_allclose(d,direct,atol=1e-9)
            span = lambda i,j: float(np.linalg.norm(c[i]-c[j]))
            a,b = c[0]-c[3], c[1]-c[2]
            result.append(dict(subject=sub,channel=lead,near_mm=min(d),mean_mm=np.mean(d),
                               far_mm=max(d),nearest_I_mm=min(d[0],d[3]),nearest_V_mm=min(d[1],d[2]),
                               nearest_original_mm=min(tree.query(raw,workers=1)[0]),I_chord_mm=span(0,3),
                               V_chord_mm=span(1,2),chord_cos=(a@b)/(span(0,3)*span(1,2)),
                               voxel_half_diagonal_mm=np.linalg.norm(nib.affines.voxel_sizes(aff))/2))
    require(len(result)==29, "geometry coverage")
    return result
