"""Conditional test on omitted voltage channels. Reference fits and timing stay fixed."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from results import RUN, PRIMARY, write, norm


def folds(op):
    # V= M * vec(Z*I) in column-major order, 16 contacts and adjacent drives.
    M=op['M'].toarray().reshape((208,16,16))
    I=op['I']
    assert I.shape==(16,16)
    drive=np.argmax(np.any(M!=0,axis=2),axis=1)
    assert np.all(np.any(M!=0,axis=2).sum(axis=1)==1)
    q={tuple(np.flatnonzero(I[:,j])):j for j in range(16)}
    sense=np.array([q[tuple(np.flatnonzero(M[i,k,:]))] for i,k in enumerate(drive)])
    assert len(set(zip(drive,sense)))==208
    assert set(zip(drive,sense))==set(zip(sense,drive))
    groups=[]
    for k in range(16):
        test=drive==k
        train=(drive!=k)&(sense!=k)
        assert test.sum()==13 and train.sum()==182 and not np.any(test&train)
        groups.append((test,train))
    assert np.all(sum(t.astype(int) for t,_ in groups)==1)
    return groups


def prediction(J,b,groups):
    full=np.linalg.lstsq(J,b,rcond=None)[0]
    estimate=np.full_like(b,np.nan)
    for test,train in groups:
        a,_,rank,_=np.linalg.lstsq(J[train],b[train],rcond=None)
        assert rank==J.shape[1]
        estimate[test]=J[test]@a
    assert np.isfinite(estimate).all()
    return full,J@full,estimate


def compute(folder,variants):
    rows=[]
    for rec in (6,8):
        arc=RUN/'arc'
        def load(f):
            return loadmat(f,simplify_cells=True)
        groups=folds(load(arc/f'bench{rec:02d}.mat')['op'])
        signal=load(arc/('frames06.mat' if rec==6 else 'solo08.mat'))
        for step in ([0] if rec==6 else range(1,8)):
            tag='frc' if not step else f'step{step}'
            pairs=(signal['pairs'] if not step else signal['pairs'][step-1]).astype(int)
            dv=signal['vv'][:,pairs[:,1]-1]-signal['vv'][:,pairs[:,0]-1]
            for variant in variants:
                f=load(arc/f'state_{tag}.mat' if variant=='split_original'
                       else RUN/'e04'/variant/(tag+'.mat'))['f']
                idx=~f['fixed'].astype(bool)
                J=f['S'][:,idx]*f['sigma'][idx]
                w=1/np.abs(f['V_pred'])
                d=w[:,None]*dv
                options={'free':J}
                if variant.startswith('fat_'):
                    assert list(f['names'][idx])==['background','blood','lungs','fat']
                    options.update(fat_constant=J[:,:3],shared_log=J[:,:3].copy())
                    options['shared_log'][:,0]+=J[:,3]
                free_hold=None
                for rule,K in options.items():
                    c,pred,hold=prediction(w[:,None]*K,d,groups)
                    train=100*norm(d-pred)/norm(d)
                    omitted=100*norm(d-hold)/norm(d)
                    plain=100*norm((d-hold)/w[:,None])/norm(dv)
                    if rule=='free':
                        free_hold=omitted
                    row=dict(variant=variant,record=f'{rec:02d}',step=step,rule=rule)
                    rows.append(dict(**row,n=len(pairs),columns=K.shape[1],
                        fit_pct=np.median(train),omitted_pct=np.median(omitted),
                        omitted_plain_pct=np.median(plain),free_better=int(sum(omitted>free_hold)),
                        heart_delta=np.expm1(-np.median(c[1]))/f['sigma'][1],
                        lung_delta=np.expm1(-np.median(c[2]))/f['sigma'][3] if variant[:5]!='split' else None))
    folder.mkdir(exist_ok=True,parents=True)
    write(folder,'omitted_channels',rows)
    # Do not publish individual voltage or beat records.
    for variant,rule in sorted({(x['variant'],x['rule']) for x in rows}):
        rr=[r for r in rows if r['variant']==variant and r['rule']==rule]
        print(variant,rule,*(round(np.mean([x[k] for x in rr]),4) for k in ('fit_pct','omitted_pct','omitted_plain_pct')),
              'free better', sum(r['free_better'] for r in rr))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--primary-only',action='store_true')
    a=parser.parse_args()
    compute(a.out,PRIMARY if a.primary_only else PRIMARY+('united_box','fat_box'))
