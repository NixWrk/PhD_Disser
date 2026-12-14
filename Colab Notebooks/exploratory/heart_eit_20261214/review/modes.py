"""Follow-up K2. Compare respiratory and pulse contrasts on identical EIT indices."""
import argparse
import numpy as np
from checks import require, save
from spatial import MAIN, inputs, score, matrix


def relative(y, A):
    # Optimistic oracle reconstruction. All 208 channels are used, including the test rows.
    return 100*np.linalg.norm(y-A@np.linalg.lstsq(A,y,rcond=None)[0])/np.linalg.norm(y)


def decompose(P, d, p, pairs, split):
    """Fractional respiratory leakage expressed in units of a pulse pair.

    P has two columns: measured donor pulse and breath. Reconstruct the coefficients
    of the target total breath change and pulse pairs on the same fit rows.
    """
    profiles = []
    for g,(a,t) in split.items():
        X = np.linalg.pinv(P[a])
        pulse_scale = np.median((X@pairs[g][a])[0])
        admixed = (X@d[a])[0]*.01
        # The scalar-only control uses no respiratory column.
        s = P[a,0]
        before = (s@d[a])*.01/np.median(s@pairs[g][a])
        require(abs(pulse_scale)>1e-8, "weak denominator")
        profiles.append([pulse_scale, admixed, 100*admixed/pulse_scale, 100*before])
    z = np.array(profiles)
    return dict(pulse_gain_min=z[:,0].min(), pulse_gain_max=z[:,0].max(),
                spill_pct_min=z[:,2].min(), spill_pct_med=np.median(z[:,2]),
                spill_pct_max=z[:,2].max(), spill_single_median_pct=np.median(z[:,3]),
                target_pulse_distance_pct=relative(p[:,None],P))


def run(write):
    raw, ws, ops, rec, split, partner, templates, tables = inputs()
    D, pred, raw_gain, y0 = {}, {}, {}, {}
    for k in MAIN:
        wid, frame = rec[k]
        other, = [w for w in ws.values() if w["source_key"]==k and
                  w["condition"]==("lower" if k[0]=="B" else "s1")]
        low = raw[k][int(other["first_frame"])-1:int(other["last_frame"])].mean(0)
        y0[k] = raw[k][frame].mean(0)
        D[k] = y0[k]-low
        J, base = matrix(ops[wid])
        require(np.min(abs(base))>1.e-10, "singular denominator")
        raw_gain[k] = y0[k]/base
        pred[k] = J
    reverse = {key:(t,a) for key,(a,t) in split.items()}
    tab, estimates = [], []
    w = np.ones(208)
    for k in MAIN:
        J = pred[k]
        x = tables[k]
        # All 208 channels, same time indices for full sequences.
        y = next(iter(x["full"].values()))
        estimates.append(dict(target=k, all_frames_min_pct=relative(y,J),
                              mean_pulse_min_pct=relative(templates[k][:,None],J),
                              E_breath_linear_min=relative(D[k][:,None],J),
                              gain_min=np.min(raw_gain[k]),gain_max=np.max(raw_gain[k]),
                              gain_negative=int(np.sum(raw_gain[k]<0))))
        for source in MAIN:
            if source[0]!=k[0] or source==k:
                continue
            P = np.column_stack((templates[source],D[source]))
            cos = np.dot(*P.T)/np.prod(np.linalg.norm(P,axis=0))
            C = J * raw_gain[source][:,None]
            leakage = decompose(P,D[k],templates[k],x["pairs"],split)
            breath = {g:D[k][:,None] for g in split}
            for setting, groups in (("normal",split), ("reverse",reverse)):
                for sample in ("full","pairs","trim","breath"):
                    Y = breath if sample=="breath" else x[sample]
                    def E(A):
                        return score(A,w,groups,Y)[0]
                    tab.append(dict(target=k,source=source,split=setting,sample=sample,
                                    cosine_source=cos, E_pulse=E(P[:,0:1]), E_resp=E(P[:,1:2]),
                                    E_together=E(P), E_3D_linear=E(J), E_3D_gain=E(C),
                                    **(leakage if setting=="normal" and sample=="full"
                                       else {key:"" for key in leakage})))
    save("modes.csv",tab,write)
    save("projection.csv",estimates,write)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    run(parser.parse_args().write)
