"""Forward tests from signed FEM columns on the same six frozen whole-record folds."""
import json
import sys
import numpy as np
from report import WORK, HERE, require, read, sha, freeze, write, load_case, values, ratio
sys.path.insert(0,str(HERE.parent/'holdout'))
from predict import folder, frozen, fields, chest, IDS, predict_external, save, archive, load_arrays
from metrics import evaluate

D=WORK/'forecast'
SOURCE='labels_v1'
MODES=['ext','soft','rest','fat','lung','heart','combined']


def columns():
    coefs={}
    for key in IDS:
        t=load_case('U2',int(key)-10,2)
        coefs[key]={k:float(ratio(v)) for k,v in values(t).items()}
    return coefs


def estimate(test,inputs,x,targets):
    keys=sorted(set(IDS)-{test})
    require(set(targets)==set(keys) and test not in targets,'wrong records in calibration')
    num=den=0.
    for k in keys:
        v=np.median(x[k+'_main'][:,:,0],axis=0)
        ref=np.median(targets[k],axis=0)
        direction=v*(inputs[k]['heart']-inputs[k]['combined'])
        num+=float(direction@(ref-v*inputs[k]['combined']))
        den+=float(direction@direction)
    require(den>0,'unidentified mixture')
    alpha=float(np.clip(num/den,0.,1.))
    return inputs[test]['combined']*(1-alpha)+alpha*inputs[test]['heart'],alpha,num/den


def prepare():
    D.mkdir(parents=True,exist_ok=False)
    records,arms=frozen(folder(SOURCE))
    ratios=columns()
    manifest=dict(arm_lock=sha(folder(SOURCE)/'arm_lock.json'),fem=ratios,estimates={},
                  code=sha(HERE/'transfer.py'))
    # No held-out chest series (including its ECG) is accessed for any of the fixed laws.
    for k in IDS:
        pred={}
        for model in MODES:
            data,status=predict_external(k,records,arms,ratios[k][model])
            require(status['status']=='predicted','missing arm-only forecast')
            pred.update({model+'_'+n.split('main_external_')[1]:a
                         for n,a in data.items() if n.startswith('main_external_')})
        out=D/(k+'_fixed.npz')
        archive(out,pred)
        manifest['estimates'][k]=dict(fixed_sha=sha(out))
    freeze(D/'fixed.json',manifest)
    for k in IDS:
        train=sorted(set(IDS)-{k})
        target={}
        for s in train:
            z,=fields(records[s],(4,))
            target[s]=chest(records[s],z)['main']
        q,alpha,free=estimate(k,ratios,arms,target)
        data,stat=predict_external(k,records,arms,q)
        out=D/(k+'_mix.npz')
        archive(out,{'blend_'+n.split('main_external_')[1]:a
                    for n,a in data.items() if n.startswith('main_external_')})
        manifest['estimates'][k].update(train=train,ratio=q,alpha=alpha,alpha_free=free,blend_sha=sha(out))
    freeze(D/'sealed.json',manifest)
    print('Locked',sha(D/'sealed.json'))


def compare(check):
    lock=read(D/'sealed.json')
    require(lock['code']==sha(HERE/'transfer.py') and lock['fem']==columns(),'changed run')
    require(sha(folder(SOURCE)/'arm_lock.json')==lock['arm_lock'],'changed arm signals')
    records,arms=frozen(folder(SOURCE))
    results=[]
    for k in IDS:
        m=lock['estimates'][k]
        require(set(m['train'])==set(IDS)-{k} and len(m['train'])==5,'wrong fold')
        a,b=D/(k+'_fixed.npz'),D/(k+'_mix.npz')
        require(m['fixed_sha']==sha(a) and m['blend_sha']==sha(b),'changed forecast')
        pred={**load_arrays(a),**load_arrays(b)}
        z,=fields(records[k],(4,))
        y=chest(records[k],z)['main']
        truth=np.median(y,axis=0)
        pairs=records[k]['windows']['main']['accepted']
        rr=float(np.median(np.diff(np.asarray(pairs),axis=1)))
        for model in MODES+['blend']:
            row={n[len(model)+1:]:v for n,v in pred.items() if n.startswith(model+'_')}
            metric=evaluate(row['pred'],truth,rr,row['lo'],row['hi'],row['beats'],y)
            alpha=m['alpha'] if model=='blend' else None
            results.append(dict(record=k,tepc=int(k)-10,model=model,n=len(pairs),k=float(row['weights'][0]),
                            alpha=alpha,alpha_unconstrained=m['alpha_free'] if alpha is not None else None,**metric))
    write('transfer.csv',results,check)
    summary=[]
    for model in MODES+['blend']:
        group=[q for q in results if q['model']==model]
        def norm(key):
            return float(np.sqrt(np.mean([r[key]**2 for r in group])))
        rmse=norm('rmse_mohm')
        summary.append(dict(model=model,rmse_mohm=rmse,relative=rmse/norm('observed_rms_mohm'),
                      better_than_zero=sum(q['relative']<1 for q in group),
                      sign_matches=sum(int(q['sign_match']) for q in group),
                      without_016_mohm=float(np.sqrt(np.mean([r['rmse_mohm']**2 for r in group if r['record']!='016'])))))
    write('transfer_summary.csv',summary,check)
    for row in summary:print(row['model'],round(row['rmse_mohm'],3),row['better_than_zero'])


if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    else:compare('--check' in sys.argv)
