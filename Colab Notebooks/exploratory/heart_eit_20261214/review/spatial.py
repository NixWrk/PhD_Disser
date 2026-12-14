"""Spatial transfer of recorded EIT contrasts and tests of the linear 3-D operators."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import loadmat
from checks import PRIVATE, R, require, rows, save, sha, verify

BP = signal.butter(3, [.7, 3.], fs=20., btype="bandpass", output="sos")
MAIN = ("B02", "B04", "A02", "A05", "A08")
EARLY = "A05_early"


def decode():
    raw = {}
    for r in rows(PRIVATE/"H2/records.csv"):
        f = Path(r["raw"])
        require(sha(f)==r["sha256"], "raw data hash")
        a = f.read_bytes()
        offset = int.from_bytes(a[4:8], "little")
        dtype = np.dtype([("h","V16"), ("u","<f8",(600,)), ("z","V679")])
        v = np.frombuffer(a[offset:-8], dtype=dtype)["u"]
        m = .00098242*v[:, :208] - .00019607*v[:, 322:530]
        require(hashlib.sha256(m.T.tobytes()).hexdigest()==r["matrix_sha256"], "voltage matrix")
        raw[r["source_key"]] = m
    require(len(raw)==10 and sum(map(len,raw.values()))==8740, "frame counts")
    return raw


def groups():
    c5, c7 = rows(R/"H5/channels.csv"), rows(R/"H7/channels.csv")
    require(len(c5)==len(c7)==208, "channels")
    for x, y in zip(c5,c7):
        for a,b in (("channel0","channel"),("drive0","drive"),("sense0","sense"),
                    ("partner0","reciprocal")):
            require(int(x[a])+1==int(y[b]), "channel order")
    partner = np.array([int(y["reciprocal"])-1 for y in c7])
    np.testing.assert_array_equal(partner[partner], np.arange(208))
    split = {}
    for g in rows(R/"H7/groups.csv"):
        k = g["split_id"]
        if k == "ALL":
            continue
        a, t, e = (np.array(list(map(int, g[field].split())))-1 for field in ("fit","test","embargo"))
        require((len(a),len(t),len(e))==(182,13,13) and set(partner[t])==set(e), "reciprocals")
        require(set(np.r_[a,t,e])==set(range(208)), "split")
        require(all(int(c7[j]["drive"])==int(k[1:]) for j in t), "drive")
        split[k] = (a,t)
    np.testing.assert_array_equal(np.sort(np.concatenate([t for a,t in split.values()])), np.arange(208))
    return split, partner


def matrix(row):
    f = PRIVATE/"H5/private"/(row["operator_id"]+".mat")
    require(sha(f)==row["sha256"], "operator")
    data = loadmat(f, simplify_cells=True)["f"]
    J = -data["sigma"]*data["S"]
    require(J.shape==(208,5), "H5 column order")
    return J[:, [0,1,3,4]], data["V_pred"]


def peaks(v, frame, cols):
    # Same BP3 detector as H7. Verify every pair of all five primary records.
    wave = signal.sosfiltfilt(BP, -v[:, cols].sum(axis=1), padlen=21)
    prom = .5*wave[frame].std(ddof=1)
    ext = []
    for sign in (-1, 1):
        ids = signal.find_peaks(sign*wave, distance=8, prominence=prom)[0]
        ext.append(ids[(ids>=frame.start) & (ids<frame.stop)])
    minima, maxima = ext
    kept = {}
    for i in minima:
        following = maxima[maxima>i]
        if len(following) and following[0]-i<20:
            j = following[0]
            if j not in kept or wave[i]<wave[kept[j]]:
                kept[j] = i
    return np.array([(i,j) for j,i in kept.items()])


def inputs():
    verify("H1","H2","H4","H5","H7")
    raw = decode()
    split, partner = groups()
    ws = {w["window_id"]:w for w in rows(R/"H2/windows.csv")}
    ops = {x["window_id"]:x for x in rows(R/"H5/operators.csv") if x["variant"]=="primary"}
    rec = {}
    for wid,w in ws.items():
        name = w["source_key"]
        if w["status"]=="primary":
            rec[name] = (wid, slice(int(w["first_frame"])-1, int(w["last_frame"])))
    require(set(rec)==set(MAIN), "primary windows")
    strict = [r for r in rows(R.parent/"H2/thresholds.csv") if r["tag"]=="A05"
              and float(r["threshold"])==.004 and int(r["window"]) in [7,8]]
    spans = [(round(20*float(r["start_s"])),round(20*float(r["end_s"]))) for r in strict]
    require(spans==[(1101,1246),(1319,1454)] and rec["A05"][1]==slice(*spans[1]), "split A05")
    rec[EARLY] = rec["A05"][0], slice(*spans[0])
    frozen = defaultdict(list)
    for r in rows(PRIVATE/"H7/pairs.csv"):
        if (r["status"],r["detector"],r["scope"],r["keep"])==("primary","BP3","H2","1"):
            frozen[r["window_id"],r["split_id"]].append((int(r["minimum"])-1,int(r["maximum"])-1))
    bp = {k:signal.sosfiltfilt(BP,x,axis=0,padlen=21) for k,x in raw.items()}
    templates, tables = {}, {}
    for tag,(wid,frame) in rec.items():
        k = ws[wid]["source_key"]
        band = bp[k]
        cases = {"pairs":{}, "full":{}, "trim":{}}
        for g,(a,_) in {"ALL":(np.arange(208),None),**split}.items():
            pp = peaks(raw[k],frame,a)
            if tag!=EARLY:
                np.testing.assert_array_equal(pp, frozen[wid,g])
            require(len(pp)>0 and pp.min()>=frame.start and pp.max()<frame.stop, "events")
            Y = (band[pp[:,1]]-band[pp[:,0]]).T
            if g=="ALL":
                templates[tag] = Y.mean(axis=1)
            else:
                cases["pairs"][g] = Y
                cases["full"][g] = band[frame].T
                cases["trim"][g] = band[frame][20:-20].T
        tables[tag] = cases
    return raw, ws, ops, rec, split, partner, templates, tables


def score(A, w, split, observations, heart=None):
    """Fit spatial coefficients in each frame or pair on 182 channels, score 13."""
    num, den, xh = [], [], []
    for g,(a,t) in split.items():
        Y = observations[g]
        W = w[a,None]
        X = np.linalg.lstsq(W*A[a], W*Y[a], rcond=None)[0]
        num.append(np.sum((Y[t]-A[t]@X)**2))
        den.append(np.sum(Y[t]**2))
        if heart is not None:
            xh.extend(X[heart])
    num, den = np.array(num), np.array(den)
    return (100*np.sqrt(num.sum()/den.sum()),
            100*np.sqrt(np.maximum(num.sum()-num,0.)/(den.sum()-den)), xh)


def diff(score0, score1):
    a = score0[1]-score1[1]
    return (score0[0]-score1[0], a.min(), a.max())


def respiration(raw, ws, ops):
    table = []
    for tags, levels in [(MAIN[:2],["lower","upper"]), (MAIN[2:],["s"+str(i) for i in range(1,8)])]:
        steps = list(zip(levels[:-1],levels[1:]))
        if len(levels)>2:
            steps.append((levels[0], levels[-1]))
        for low, high in steps:
            obs, pred = {}, {}
            for k in tags:
                parts, field = [], []
                for state in (low, high):
                    wid, = [name for name,w in ws.items() if w["source_key"]==k and w["condition"]==state]
                    w = ws[wid]
                    parts.append(raw[k][int(w["first_frame"])-1:int(w["last_frame"])].mean(0))
                    field.append(matrix(ops[wid])[1])
                obs[k] = parts[1]-parts[0]
                pred[k] = field[1]-field[0]
            for k in tags:
                for donor in tags:
                    if donor==k:
                        continue
                    norm = np.linalg.norm
                    d = norm(obs[k])
                    table.append(dict(target=k, source=donor, low=low, high=high,
                                      measured_mV=d*1000, model_mV=norm(pred[k])*1000,
                                      model_error=100*norm(obs[k]-pred[k])/d,
                                      transfer_error=100*norm(obs[k]-obs[donor])/d,
                                      cos=obs[k]@obs[donor]/(d*norm(obs[donor]))))
    return table

def run(write):
    raw, ws, ops, rec, split, partner, templates, tables = inputs()
    phys, transfer = [], []
    cost = {x["window_id"]:x for x in rows(R/"H1/cost.csv") if x["status"]=="primary"}
    exc = {(x["window_id"],x["zero"]):x for x in rows(R/"H1/exclusion.csv")}
    for label in (*MAIN,EARLY):
        wid, frame = rec[label]
        J, base = matrix(ops[wid])
        np.testing.assert_allclose(J,J[partner],rtol=1e-5,atol=1e-10)
        unit = np.ones(208)
        for sample,Y in tables[label].items():
            dat = next(iter(Y.values()))
            if sample!="pairs":
                # All frames have the same indices for all splits, unlike BP3 extrema.
                anti = 100*np.linalg.norm(dat-dat[partner])/(2*np.linalg.norm(dat))
            else:
                anti = ""
            for weighting,w in (("unit",unit), ("H5",1./np.abs(base))):
                full = score(J,w,split,Y,heart=1)
                row = dict(target=label, sample=sample, weights=weighting, n_split_points=sum(
                    x.shape[1] for x in Y.values()), E=full[0], antisym_norm_pct=anti,
                    pulse_H_pct=100*np.expm1(np.median(full[2])) if sample=="pairs" else "")
                if label!=EARLY and sample=="pairs":
                    x = cost[wid]
                    np.testing.assert_allclose(full[0],float(x["E11" if weighting=="H5" else "unit_E11"]),
                                               atol=2e-6,rtol=0)
                    if weighting=="H5":
                        np.testing.assert_allclose(row["pulse_H_pct"],float(x["pct"]),atol=2e-7,rtol=0)
                for i,k in enumerate("SHLF"):
                    drop = score(np.delete(J,i,axis=1), w, split, Y)
                    gain = diff(drop,full)
                    for suffix,value in zip(("", "_loo_min","_loo_max"),gain):
                        row["gain_"+k+suffix] = value
                    if label!=EARLY and sample=="pairs" and weighting=="H5":
                        np.testing.assert_allclose(gain[0],float(exc[wid,k]["price_refit"]),atol=2e-6)
                phys.append(row)
                if weighting=="unit":
                    control = score(base[:,None],w,split,Y)
                    for donor, template in templates.items():
                        if label==donor or (EARLY in (label,donor) and "A05" not in (label,donor)):
                            continue
                        category = ("same_file" if EARLY in (label,donor) else
                                    "same_person" if donor[0]==label[0] else "different_person")
                        alone = score(template[:,None],w,split,Y)
                        sym = .5*(template+template[partner])
                        reciprocal = score(sym[:,None],w,split,Y)
                        both = score(np.c_[J,template],w,split,Y)
                        drop = score(np.c_[J[:,[0,2,3]],template],w,split,Y)
                        delta,minval,maxval = diff(full, alone)
                        transfer.append(dict(target=label, source=donor, kind=category,
                                             sample=sample, E_base=control[0], E_3D=full[0],
                                             E_single=alone[0], E_single_sym=reciprocal[0],
                                             E_joint=both[0], gain_single=delta, gain_loo_min=minval,
                                             gain_loo_max=maxval, gain_joint=diff(full,both)[0],
                                             gain_H_joint=diff(drop,both)[0]))
    x = raw["A05"]
    m1,m2 = (x[rec[k][1]].mean(axis=0) for k in (EARLY,"A05"))
    pct = 100*np.linalg.norm(m2-m1)/np.linalg.norm(m1)
    np.testing.assert_allclose(pct,.79421611,atol=1e-7)
    resp = respiration(raw,ws,ops)
    for r in resp:
        if r["target"] in MAIN[:2]:
            target = {"B02":189.67,"B04":196.04}[r["target"]]
            np.testing.assert_allclose(r["model_error"],target,atol=.006)
    save("voltage.csv", phys, write)
    save("transfer.csv", transfer, write)
    save("respiration.csv", resp, write)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    run(parser.parse_args().write)
