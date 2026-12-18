"""Вклад двух задержек по отдельности и вместе на замкнутом условном цикле."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import csv,sys
from pathlib import Path
import numpy as np
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from delay8 import model
from bridge8 import bridge, example
from pulse8 import prepare

def study():
    controls=[{},{"soft_in":10},{"fat_in":20},{"soft_in":10,"fat_in":20}]
    cycles=[model.simulate(x) for x in controls]
    ref=cycles[0]
    for points in (1024,4096,"continuous"):
        domains=[]
        for c in cycles:
            signal=model.pulse(c,ref)
            if points=="continuous":
                parts=example.fixture(signal)["parts_ml"]
                volumes=np.tile(parts,(len(signal.time_s),1))
                chambers=sum(signal.B_ml[:,prepare.flow.EXPORT.index(k)] for k in bridge.CHAMBERS)
                volumes[:,7]+=chambers-chambers[0]
                volumes[:,4]-=chambers-chambers[0]
                domains.append(bridge.Volumes(signal.time_s.copy(),volumes))
            else:
                domains.append(bridge.from_counts(**example.fixture(signal,points)))
        prepare.require(all(np.allclose(x.volume_ml[0],domains[0].volume_ml[0],atol=1.e-10,rtol=0)
                            for x in domains),"initial domain changed")
        for law in prepare.LAWS:
            profiles=[]
            for c,domain in zip(cycles,domains,strict=True):
                x=model.pulse(c,ref,law)
                y=bridge.transfer_delayed(c,ref,domain,law=law,**example.ASSUMPTIONS)
                prepare.require(y.info["total_error_ml"]<1e-7,"blood")
                prepare.require(y.info["transfer_approved"] is False,"release")
                profiles.append((x,y))
            for idx,region in enumerate(prepare.TISSUES):
                for metric,curves in [
                    ("B_ml",[x.B_ml[:,idx] for x,y in profiles]),
                    ("rho_fixed_ohm_m",[x.rho_ohm_m[:,idx] for x,y in profiles]),
                    ("rho_moving_ohm_m",[y.rho9_ohm_m[:,(5,4,8,0)[idx]] for x,y in profiles])]:
                    z=np.asarray(curves)
                    prepare.require(z.shape==(4,1600) and np.isfinite(z).all(),"shape")
                    # Относительно собственного начала каждого замкнутого цикла.
                    z=z-z[:,0,None]
                    soft,fat,both=z[1:]-z[0]
                    yield dict(points=points,law=law,region=region,metric=metric,
                               soft10=model.peak(soft),fat20=model.peak(fat),
                               joint=model.peak(both),interaction=model.peak(both-soft-fat))

if __name__=="__main__":
    rows=list(study())
    if len(sys.argv)==3 and sys.argv[1]=="--output":
        path=Path(sys.argv[2])
        prepare.require(not path.exists(),"existing")
    elif len(sys.argv)==1:
        path=Path(__file__).parent/"joint.csv"
    else:
        raise ValueError("output")
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows))
