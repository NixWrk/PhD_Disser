"""Forward check with held-out whole-heart CT differences. Run with python -B."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[2]
PRIVATE = ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory" / STUDY.name
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY))
import phase_transfer as phase

STATES = ("seated_ref", "seated_h1p5", "lying_ref", "lying_h1p5")
PHASES = (14, 1, 11, 21)
TRANSITIONS = ((14,1), (14,11), (14,21), (1,11), (11,21), (1,21))
PRIMARY = (.95, .975, 1., 1.025, 1.05)
NA = "NA"


def curve(name, lead, rows, rho, plans):
    arm = lead == "arm"
    factors = (.9, *PRIMARY, 1.1) if arm else PRIMARY
    selected = sorted((r for r in rows if r["set_id"] == name), key=lambda r: float(r["factor"]))
    assert tuple(float(r["factor"]) for r in selected) == factors
    volumes, impedances = [], []
    center_j = None
    for r, f in zip(selected, factors):
        extended = f in (.9, 1.1)
        family = "range10" if extended else "volume"
        plan = plans[family]
        i = plan["factors"].index(f)
        path = PRIVATE/family/f"{name}_{lead}_q4096_f{i+1}.local.json"
        if arm:
            assert ROOT/r["source"] == path
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == r["sha256" if arm else "solve_sha256"]
        field = json.loads(data)
        assert (field["set_id"], field["lead"], field["q"], field["volume_factor"]) == (name, lead, 4096, f)
        assert field["contact_id"] == ("arm_arm_top_1x1_step100" if arm else "right_L100")
        assert field["rho_ohm_m"] == rho and field["geometry_sha256"] == plan["geometry_sha256"]
        assert field["qc"]["system_relative_residual"] < 1e-7 and abs(field["qc"]["reciprocity_ohm"]) < 1e-7
        v = float(r["represented_ml"])
        z = float(r["Z_ohm"])
        assert v == plan["represented_ml"]["4096"][i][3] and z == field["Z_ohm"]
        volumes.append(v)
        impedances.append(z)
        if f == 1:
            center_j = np.asarray(field["J_logrho_ohm"], dtype=float)
    c = factors.index(1.)
    x = np.asarray(volumes)-volumes[c]
    y = 1000*(np.asarray(impedances)-impedances[c])
    assert np.all(np.diff(x)>0) and np.isfinite(y).all() and center_j.shape==(5,)
    return x, y, center_j


def finite_difference(a, b):
    return float(b-a) if np.isfinite([a,b]).all() else None


def ratio(a, b):
    return a/b if b else None


def calculate():
    training, test = phase.load_ct()
    ct = {int(r["phase_percent"]):r["whole_heart_volume_mL"] for r in [training[0], *test]}
    assert tuple(ct)==PHASES
    waves = {s.posture:s for s in phase.november_signals() if s.size==100}
    arm_rows = [r for r in phase.table(STUDY/"range10_probes.csv") if r["role"]=="curve" and r["q"]=="4096"]
    back_rows = [r for r in phase.table(STUDY/"volume_probes.csv") if r["lead"]=="posterior" and r["q"]=="4096"]
    plans = {f:phase.read_json(PRIVATE/f/p) for f,p in
             (("volume","plan.local.json"),("range10","range10.local.json"))}
    states = {r["state_id"]:r for r in phase.table(STUDY/"rear_sets.csv")}
    modes = {(r["set_id"],r["mode"]):r for r in phase.table(STUDY/"joint_fields.csv") if r["size_mm"]=="100"}
    residuals, comparisons = [], []
    for name in STATES:
        state=states[name]
        sig=waves[state["posture"]]
        rho=[float(state[f"rho_{t}_ohm_m"]) for t in ("soft","lung","bone","heart","fat")]
        forecasts, jac = {}, {}
        for lead, rows in (("arm",arm_rows),("posterior",back_rows)):
            x,y,jac[lead]=curve(name,lead,rows,rho,plans)
            forecasts[lead]={p:np.interp(ct[p]-ct[14],x,y,left=np.nan,right=np.nan) for p in PHASES}
        for a,b in TRANSITIONS:
            key=dict(set_id=name,posture=sig.posture,from_pct=a,to_pct=b)
            out=dict(**key,ct_from_minus14_ml=ct[a]-ct[14],ct_to_minus14_ml=ct[b]-ct[14],
                     ct_delta_whole_ml=ct[b]-ct[a],record=sig.record,n_cycles=sig.n,
                     window_s=sig.bounds,wave_sha256=sig.sha)
            for lead,w in (("arm",sig.arm),("posterior",sig.rear)):
                levels=forecasts[lead]
                pred=finite_difference(levels[a],levels[b])
                obs=float(w[2*b]-w[2*a])
                out.update({f"{lead}_observed_mohm":obs,f"{lead}_predicted_mohm":pred,
                            f"{lead}_residual_mohm":obs-pred if pred is not None else None,
                            f"{lead}_observed_over_predicted":ratio(obs,pred),
                            f"{lead}_outside_endpoint_pct":",".join(str(p) for p in (a,b) if not np.isfinite(levels[p]))})
            residuals.append(out)
            ra,rb=out["arm_residual_mohm"],out["posterior_residual_mohm"]
            for mode,idx in (("soft_fat_common",[0,4]),("lung",[1])):
                ja,jb=(float(sum(jac[ch][idx])) for ch in ("arm","posterior"))
                src=modes[name,mode]
                np.testing.assert_allclose([ja,jb],[float(src[f"j_{ch}_ohm_per_dlogrho"]) for ch in ("arm","rear")],
                                           rtol=0,atol=1e-12)
                g=ja/jb
                available=ra is not None and rb is not None
                expected=g*rb if available else None
                comparisons.append(dict(**key,mode=mode,status="two_channels" if available else "outside_volume_range",
                    arm_residual_mohm=ra,posterior_residual_mohm=rb,j_arm_ohm=ja,j_posterior_ohm=jb,
                    predicted_arm_over_posterior=g,actual_arm_over_posterior=ratio(ra,rb) if available else None,
                    dlnrho_from_arm=ra/(1000*ja) if available else None,
                    dlnrho_from_posterior=rb/(1000*jb) if available else None,
                    arm_from_posterior_mohm=expected,arm_mismatch_mohm=ra-expected if available else None,
                    required_over_mode_gain=ratio(ra,expected) if available else None))
    return residuals,comparisons


def export(name, rows, check):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows({k:NA if v is None else v for k,v in r.items()} for r in rows)
    path=HERE/name
    data=buf.getvalue().encode("utf-8")
    if check:
        if path.read_bytes()!=data: raise ValueError(f"Different results in {path.name}")
    else:
        path.write_bytes(data)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Compare to both exported tables without writing")
    opts=parser.parse_args()
    residuals,comparisons=calculate()
    export("forward_residuals.csv",residuals,opts.check)
    export("forward_modes.csv",comparisons,opts.check)
    print(f"{len(residuals)} contrasts; {sum(r['status']=='two_channels' for r in comparisons)} two-channel mode checks")
