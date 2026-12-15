"""Retrospective checks of the transfer rule. No refit on the validation channel."""
import itertools
import sys
import csv
import numpy as np
from report import WORK,HERE,read,sha,require,write,ratio,values,load_case
from transfer import MODES,IDS,SOURCE,D,folder,frozen,load_arrays

def norm(v):
    return float(np.sqrt(np.mean(np.square(v))))


def main(check):
    q=read(D/'sealed.json')
    records,arm=frozen(folder(SOURCE))
    root=folder('forecast_v1')/'score'
    obs=load_arrays(root/'observations.npz')
    require(sha(root/'observations.npz')==read(root/'receipt.json')['files']['observations.npz'],'target integrity')
    def data(band):
        x=np.array([np.median(arm[i+'_'+band][:,:,0],axis=0) for i in IDS])
        y=np.array([np.median(obs[i+'_'+band],axis=0) for i in IDS])
        return x,y
    x,y=data('main')
    h=MODES.index('lung')
    coefs=np.array([[q['fem'][s][m] for s in IDS] for m in MODES])
    preds=coefs[:,:,None]*x
    for i,k in enumerate(IDS):
        a=load_arrays(D/(k+'_fixed.npz'))
        for m,g in enumerate(MODES):
            np.testing.assert_allclose(preds[m,i],a[g+'_pred'],atol=1.e-10,rtol=0.)
    # Exhaustive reassignments of six fixed lead labels. Descriptive ranks, not independent samples.
    ranks=[]
    for excluded in [None]+list(IDS):
        sel=[i for i,k in enumerate(IDS) if k!=excluded]
        permutations=np.asarray(list(itertools.permutations(sel)))
        t=coefs[:,permutations]
        mse=np.mean((t[...,None]*x[sel]-y[sel])**2,axis=(2,3))
        best=mse.min(axis=0)
        for m,g in enumerate(MODES):
            ranks.append(dict(excluded=excluded or 'none',law=g,rmse=np.sqrt(mse[m,0]),
                       rank_le=int(np.sum(mse[m]<=mse[m,0]+1e-10)),permutations=len(permutations),
                       best_of_7_le=int(np.sum(best<=mse[m,0]+1e-10)),median_permuted=np.sqrt(np.median(mse[m]))))
    write('permutations.csv',ranks,check)
    variants=[]
    for level,mode in [(0,'active'),(1,'active'),(1,'inherit'),(2,'active'),(2,'mix'),(2,'floating')]:
        w=np.array([ratio(values(load_case('U2',s,level,mode))['lung']) for s in range(2,8)])
        for band in ['main','low05','low10','high20','paired']:
            a,b=data(band)
            err=w[:,None]*a-b
            variants.append(dict(level=level,mode=mode,band=band,rmse_mohm=norm(err),relative=norm(err)/norm(b),
                         better_than_zero=sum(norm(o)<norm(t) for o,t in zip(err,b)),
                         **{'r'+k:norm(e) for k,e in zip(IDS,err)}))
    write('lung_variants.csv',variants,check)
    with (HERE.parent/'holdout/quality.csv').open(encoding='utf-8-sig') as f: quality=list(csv.DictReader(f))
    out=[]
    for i,k in enumerate(IDS):
        key=int(k)-10
        a=load_case('U2',key,2)
        b1,b2=[float(next(t['base_ohm'] for t in quality if t['record']==k and t['channel']==c)) for c in ('1','2')]
        kbest=float(x[i]@y[i]/(x[i]@x[i]))
        estimates=[load_arrays(folder('forecast_v1')/(k+'.npz'))['main_constant_pred']]
        out.append(dict(record=k,arm_observed=b1,arm_model=a['T'][1][0],chest_observed=b2,chest_model=a['T'][3][2],
                    observed_rms=norm(y[i]),arm_rms=norm(x[i]),lung_k=coefs[h,i],lung_rmse=norm(preds[h,i]-y[i]),
                    constant_rmse=norm(estimates[0]-y[i]),in_sample_k=kbest,in_sample_min_rmse=norm(kbest*x[i]-y[i]),
                    pulse_as_dlnlung=norm(x[i])*.001/values(a)['lung'][0]))
    write('prediction_diagnostic.csv',out,check)
    print('Lung RMSE; variants',min(z['rmse_mohm'] for z in variants),max(z['rmse_mohm'] for z in variants))
    print([a for a in ranks if a['law']=='lung' and a['excluded'] in ('none','016')])


if __name__=='__main__':
    main('--check' in sys.argv)
