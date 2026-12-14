"""Small independent checks on the H3 aggregates. No new segmentation or FEM run."""
import csv
import json
from itertools import product

import h3 as h
import numpy as np


def data(name):
    with (h.HERE/(name+".csv")).open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def test_algebra():
    # LA, LV, RA, RV vs PV return, mitral, aortic, systemic return, tricuspid, pulmonary.
    a = np.array([[1,-1,0,0,0,0],[0,1,-1,0,0,0],
                  [0,0,0,1,-1,0],[0,0,0,0,1,-1]])
    assert np.linalg.matrix_rank(a)==4
    np.testing.assert_array_equal(a @ np.array([[1,1,1,0,0,0],[0,0,0,1,1,1]]).T,0)
    np.testing.assert_array_equal(a.sum(axis=0),[1,0,-1,1,0,-1])
    for gain in [0,.25,.5,.75]:
        loss = 1-gain
        np.testing.assert_allclose(loss/(1-gain),1)
    def g(ab,mn):
        return mn / (np.pi*((ab/2)**2-(mn/2)**2))
    np.testing.assert_allclose(g(.1,.05)/g(.12,.06),1.2)
    t = np.array([0.,.08,.16,.27])
    chord, rates = h.affine_test(t,1+2*t)
    assert chord<1e-12
    np.testing.assert_allclose(rates,2)
    v = np.linspace(.1,1,208)[:,None] * np.sin(2*np.pi*1.25*np.arange(160)/20)
    x,u,_,_=h.modes(v,(.7,3))
    assert h.loss(x,u[:,:1])<1e-9
    x,u,_,_=h.modes(v + np.roll(v[::-1],4,axis=1),(.7,3))
    assert h.loss(x,u[:,:1])>5 and h.loss(x,u[:,:2])<1e-9


def test_results():
    rows=data("ct_changes")
    assert len(rows)==10
    for r in rows:
        a,v,b = [float(r[k]) for k in ("dA_ml","dV_ml","dB_ml")]
        assert abs(b-a-v)<2e-6
        assert abs(float(r["dBv_ml"])-b-float(r["dAo_ml"])-float(r["dPA_ml"]))<2e-6
    assert [(r["start_pct"],r["end_pct"]) for r in rows
            if float(r["dV_ml"])*float(r["dB_ml"])<0]==[("33","43"),("82","92")]
    for r in data("ct_summary"):
        pairs = [x for x in rows if x["rr"]==r["rr"] and x["subset"]=="1"]
        assert abs(sum(float(x["dB_ml"]) for x in pairs)-float(r["dB_ml"]))<2e-6
    windows = data("eit_windows")
    assert len(windows)==16 and all(float(x["split2_pct"])<float(x["split1_pct"]) for x in windows)
    assert {x["record"] for x in data("eit_inventory")}=={"J01","J02","J03","J04","S01","S02","S04","S05","S06","S08"}
    held=data("eit_holdout")
    assert len(held)==56 and all(x["n"]==x["improved"] for x in held)
    assert {(int(r["step"]),int(r["fat_ohm_m"])) for r in held}==set(product(range(8),h.FAT))
    spectra=data("spectra")+data("spectra_extended")
    assert len(spectra)==23 and all(float(r["gain_pp"])>0 for r in spectra)
    for r in spectra:
        assert abs(float(r["other_pct"])-float(r["full_pct"])-float(r["gain_pp"]))<2e-6
    for kind in ("ct","eit"):
        record=json.loads((h.WORK/(kind+".inputs.json")).read_text(encoding="utf-8"))
        for file, digest in record.items():
            f=h.Path(file)
            if not f.is_absolute():
                f=h.C.parent/f
            assert h.INPUTS.get(str(h.source(f)))==digest, file


if __name__=="__main__":
    test_algebra()
    test_results()
    print("H3 checks passed")
