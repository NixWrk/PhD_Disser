"""Anatomical operators use exactly one phase mask per process and the fixed torso."""
from pathlib import Path
import sys
import argparse
from types import SimpleNamespace
from functools import cached_property

HERE = Path(__file__).resolve().parent
CT = HERE.parents[1]
IV = CT / "motion_series/electric"
sys.path.insert(0, str(IV))
import domain4 as d
from domain4 import (np, ph, m, nib, check, sha, read, write, digest, encode, array, q,
                     II, two, RR, RHO, mat, DYNAMIC)
from inputs_iv import NB, BODY, SOURCE_MAP
from scipy.spatial.transform import Rotation
from scipy import ndimage

# Paired numerical lengths, not physiological limits. At 50 mm the rotations
# and the axial log-strain displace a boundary point by about 0.5 and 1 mm.
STEPS = dict(V=6., x=.5, y=.5, z=.5, rx=.01, ry=.01, rz=.01, D=.01)
POLICIES = ("soft", "nearest")
PRIVATE = HERE / "private"
ROOT = PRIVATE / "operators"


def stamps():
    return {f.name:sha(f) for f in (Path(__file__), IV/"domain4.py", d.DLL, d.MO/"models.py",
                                    d.MO/"inputs_iv.py", IV/"occupancy.cpp")}


def load_anchor(rr):
    check(rr in RR, "cycle")
    index = {1:0, 2:9}[rr]
    key = "H"+str(index)
    src = read(CT / "cardiac/private/sources.json")
    pins = read(CT / "run/inputs.json")
    check(digest(encode({k:v["sha256"] for k,v in src.items()})) == SOURCE_MAP, "sources")
    loc = read(NB / ".notebook-runs" / CT.name / "paths.json")
    paths = {k:Path(loc[k]["path"]) for k in ("lung", "heart", "fat", "bone")}
    paths["body"] = paths["heart"].with_name("computational_body_mask.nii.gz")
    paths[key] = Path(src[key]["path"])
    checks = {k:sha(p) for k,p in paths.items()}
    check(checks == {k:(BODY if k=="body" else pins[k]) for k in paths}, "one-CT files")
    im = nib.load(paths.pop(key))
    affine = m.LPS @ im.affine
    affine[:3,3] = nib.affines.apply_affine(affine, [r.start for r in ph.ROI])
    raw = np.asanyarray(im.dataobj)
    mask = array(raw[ph.ROI], np.uint8)
    check(raw.shape == (512,512,256) and np.isin(raw, [0,1]).all() and
          mask.sum() == raw.sum() > 0, "mask")
    for a in (im.get_sform(), im.get_qform()):
        m.close(a, im.affine, 1.e-5)
    return paths, checks, mask, affine


def probes(name, h, V):
    """Translations in LPS, rotations about centroid, one axial isochoric mode."""
    a, shift = np.eye(3), np.zeros(3)
    if name == "V":
        a *= np.cbrt(1+h/V)
    elif name in ("x","y","z"):
        shift["xyz".index(name)] = h
    elif name in ("rx","ry","rz"):
        a = Rotation.from_rotvec(np.eye(3)["xyz".index(name[1])]*h).as_matrix()
    elif name == "D":
        a = np.diag(np.exp([-h/2, -h/2, h]))
    else:
        check(name == "anchor" and h == 0., "mode")
    m.close(np.linalg.det(a)*V, V+(h if name=="V" else 0))
    return a, shift


def geometry(mask, aff, center, name, h):
    origin = nib.affines.apply_affine(aff, ndimage.center_of_mass(mask))
    V = abs(np.linalg.det(aff[:3,:3]))*mask.sum()/1000
    a, shift = probes(name, h, V)
    M = np.eye(4)
    M[:3,:3] = a
    M[:3,3] = center+shift-a@origin
    return dict(form="native", source=0, center_mm=(center+shift).tolist(),
                volume_ml=float(V+(h if name=="V" else 0)), source_lps_to_static_lps=M.tolist())


class One(d.Domain):
    def __init__(self, rr):
        paths, proof, self.h, aff = load_anchor(rr)
        self.prep = SimpleNamespace(static=m.static_map(paths))
        self.rr = rr
        self.cycles = {rr:dict(cropped_affine=aff)}
        self.items = {}
        self.probes = [("anchor",0.)]+[(k,v*f) for k,v in STEPS.items() for f in (-2,-1,1,2)]
        for i, (k,h) in enumerate(self.probes):
            item = geometry(self.h,aff,self.prep.static["center"],k,h)
            self.items[str(i)] = (rr, RR[rr][0], item)
        src, meta = two.load_inputs()
        prior = two.base.pinned(two.RUNS/II/"plan.json", II)
        check(prior["inputs"] == meta and prior["rho"]["base"] == RHO, "grid mismatch")
        self.levels = {l:src[f"U1_L{l}_fresh"] for l in (1,2)}
        self.info = dict(rr=rr, inputs=proof, steps=STEPS, codes=stamps(), mesh=II, rho=RHO)
        self.path = ROOT/digest(encode(self.info))
        self.key = self.path.name

    def mask(self,index):
        check(index == 0, "hidden mask")
        return self.h

    def changes(self,item):
        T = self.transform(self.rr,item)
        X = array(nib.affines.apply_affine(np.linalg.inv(T),self.xyz))
        out = np.zeros((len(X),2,11))
        d.invoke(self.lib.sample,X,self.weights,self.h,array(self.h.shape,np.int32),self.lookup,self.xyz,out)
        z = out.sum(axis=1)
        if z[:,6:8].sum():
            return None, dict(blocked=z[:,6:8].sum(axis=0).astype(int).tolist())
        occ = z[:,:6].reshape(-1,2,3)/4096.
        h = occ[:,0,:].sum(1)
        m.close(h,occ[:,1,:].sum(1))
        v = float(self.vol@h)
        centroid = self.vol@z[:,8:]/(4096*v)
        check(abs(v-item["volume_ml"])<2 and np.max(np.abs(centroid-item["center_mm"]))<.5,
              "integration")
        regions = self.base[:,1].copy()
        regions[:,:,DYNAMIC] -= occ
        regions[:,:,3] = h[:,None]
        check(regions.min()>=0 and np.all(regions.sum(2)==1), "partition")
        delta = regions - self.old[:,None,:]
        check(np.all(delta[:,:,2]==0), "bone")
        return delta, dict(ml=v, delta_ml=v-item["volume_ml"],
                           drift_mm=float(np.max(abs(centroid-item["center_mm"]))))

    def export(self):
        dest = self.path/"ready.json"
        if dest.exists():
            return verified(self.path)
        self.build()
        perturb = []
        checks = []
        for i,(name,step) in enumerate(self.probes):
            val, info = self.changes(self.items[str(i)][2])
            checks.append(dict(column=name,step=step,**info))
            if i == 0:
                check(val is not None, "anchor rejected")
                base = val
            if val is None:
                perturb.append(None)
            else:
                perturb.append((val-base)@np.reciprocal(np.array(RHO[4:])))
        # Every retained column has a two-sided stencil at both step lengths.
        good = []
        for i,k in enumerate(STEPS):
            if all(perturb[j] is not None for j in range(4*i+1,4*i+5)):
                good.append(k)
        check("V" in good, "no symmetric volume stencil")
        deltas = np.stack([x if x is not None else np.zeros_like(perturb[0]) for x in perturb],axis=1)
        check(np.isfinite(deltas).all() and np.all(deltas[:,0,:]==0.), "nonfinite")
        files = {"support.mat":self.support, "basis.mat":mat(self.path/"basis.mat",delta=base, probes=deltas)}
        result = dict(settings=self.info,files=files,usable=good,qc=checks)
        write(dest,encode(result))
        return result


def verified(path):
    result = read(path/"ready.json")
    check(digest(encode(result["settings"])) == path.name and result["settings"]["codes"] == stamps() and
          result["settings"]["steps"] == STEPS, "stale geometry")
    for f, h in result["files"].items():
        check(f in ("basis.mat","support.mat") and sha(path/f)==h,"basis digest")
    check(set(result["files"]) == {"basis.mat","support.mat"} and "V" in result["usable"], "files")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("rr",type=int,choices=(1,2))
    args = cli.parse_args()
    with q.lock(ROOT):
        study = One(args.rr)
        ans = study.export()
        print(study.key, ans["usable"], [(v["column"],v["step"]) for v in ans["qc"] if "blocked" in v])
