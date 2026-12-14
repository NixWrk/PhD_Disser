"""H4 interface. This module has no import-time side effects."""
from pathlib import Path
import csv,hashlib
import numpy as np
from scipy.io import loadmat

HERE=Path(__file__).resolve().parent
DEFAULT=HERE/'private' if (HERE/'private').exists() else HERE.parents[3]/'.notebook-runs/heart_eit_20261214/round2/H5/private'
REGIONS=('soft_background','heart','bone','lung','fat')
def hash_file(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def load_table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def read_h5(window_id,variant='primary',private=DEFAULT):
    """Return double precision SI arrays, oriented channels x regions. No sign flips."""
    hit=[r for r in load_table(HERE/'operators.csv') if (r['window_id'],r['variant'])==(window_id,variant)]
    if len(hit)!=1: raise KeyError((window_id,variant))
    row=hit[0]
    path=Path(private)/(row['operator_id']+'.mat')
    source=Path(private)/(row['fit_id']+'.mat')
    order=HERE/'channels.csv'
    for p,s in [(path,'sha256'),(source,'fit_sha256'),(order,'channels_sha256')]:
        if hash_file(p)!=row[s]: raise ValueError(f'H5 hash mismatch for {p.name}')
    table=load_table(order)
    var=loadmat(path,simplify_cells=True)
    f=var['f']
    fit=loadmat(source,simplify_cells=True)['f']
    sig=f['sigma']
    assert np.array_equal(sig,fit['sigma']) and fit['converged']
    assert f['S'].shape==(208,5) and sig.shape==(5,) and (sig>0).all()
    assert np.array_equal(fit['fixed'],[0,0,1,0,1])
    v=f['V_pred']
    assert v.shape==(208,) and np.all(abs(v)>np.finfo(float).eps)
    return dict(meta=row,regions=REGIONS,V_pred=v,S=f['S'],J_log_sigma=f['S']*sig,
                J_log_rho=-f['S']*sig,J_rho=-f['S']*sig**2,
                sigma=sig,rho=1/sig,bounds=var['bounds'],fixed_base=fit['fixed'].astype(bool),
                bound_base=fit['bound'].astype(bool),pulse_allowed=np.array([1,1,0,1,1],bool),
                W=1/abs(v),y_fit=fit['y'],centres_m=var['el'],z_contact=var['par'][3],
                **{k:np.array([int(t[k]) for t in table]) for k in table[0]})
