"""Independent check of every E04 pulse and the stored E03 results. No fitting."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from freeze import RUN, BASE, HERE

PRIMARY = ('split_original', 'split_exact', 'united_exact', 'fat_exact')
OTHER = ('united_old', 'united_cold', 'fat_cold', 'united_box', 'fat_box')
BOUNDS = dict(background=(2,3),blood=(1.35,4.6488),lungs=(3.6817,17),
              lungs_ventral=(3.6817,17), lungs_dorsal=(3.6817,17),fat=(4.6465,41.6899))


def read(folder, name):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def write(folder, name, rows):
    with (folder/(name+'.csv')).open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream, fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def norm(x):
    return np.linalg.norm(x,axis=0)


def test_pulse(vv, pairs, f, u):
    v=f['V_pred']
    w=1/np.maximum(np.abs(v),np.finfo(float).eps)
    free=~f['fixed'].astype(bool)
    # W is constant for all 68 pair differences within the respective state.
    J=w[:,None]*f['S'][:,free]*f['sigma'][free]
    dv=vv[:,pairs[:,1]-1]-vv[:,pairs[:,0]-1]
    d=w[:,None]*dv
    c=np.linalg.lstsq(J,d,rcond=None)[0]
    rho=1/f['sigma'][free]
    delta=rho*np.expm1(-np.median(c,axis=1))
    res=d-J@c
    wp=100*np.median(norm(res)/norm(d))
    plain=100*np.median(norm(res/w[:,None])/norm(dv))
    np.testing.assert_allclose(delta,u['delta'][free],rtol=1e-8,atol=1e-10)
    np.testing.assert_allclose([wp,plain],[u['res'],u['plain']],atol=1e-7,rtol=0)
    assert np.array_equal((c<0).sum(axis=1), u['pos'])
    den=np.linalg.norm(J,axis=0)
    cos=J.T@J/np.outer(den,den)
    return J,cos,delta


def weighted_lungs(rho,delta,vol,idx):
    values=rho[idx]
    v=vol[idx]
    total=v.sum()
    base=total/np.sum(v/values)
    peak=total/np.sum(v/(values+delta[idx]))
    return base,peak-base,total


def assemble(out,variants):
    arc=RUN/'arc'
    load=lambda path:loadmat(path,simplify_cells=True)
    ref=read(BASE,'standalone')
    lungs=read(BASE,'standalone_lungs')
    out.mkdir(exist_ok=True,parents=True)
    signals=[load(arc/'frames06.mat'),load(arc/'solo08.mat')]
    summary=[]; tissue=[]; columns=[]; fd=[]; correlations=[]; cond=[]
    for variant in variants:
        for i in range(8):
            rec='08' if i else '06'
            tag='step'+str(i) if i else 'frc'
            source=signals[int(i>0)]
            pairs=(source['pairs'][i-1] if i else source['pairs']).astype(int)
            frame=int(source['frames'][i-1] if i else source['frames'])
            original=variant=='split_original'
            if original:
                old=load(arc/f'state_{tag}.mat')
                f=old['f']
                f.update(vol=f['compartment_volume_m3']*1e6,y=old['y'],start=f['sigma0'],
                         bound=np.zeros_like(f['sigma'],bool),fd=np.empty(0))
                prefix='standalone_' if i else 'verified_'
                u=load(arc/(prefix+tag+'.mat'))['pulse']
                accepted=len(np.atleast_1d(f['history']['residual_pct']))-1
                stop='step' if f['converged'] else 'rejected'
            else:
                job=load(RUN/'e04'/variant/(tag+'.mat'))
                f=job['f'];u=job['pulse']
                assert np.array_equal(pairs, f['pairs']) and frame==f['frame']
                h=np.atleast_2d(f['hist'])
                assert np.all(np.diff(h[:,0])<0)
                accepted=len(h)-1;stop=f['stop']
            assert len(pairs)==u['n'] and np.array_equal(source['vv'][:,frame-1],f['y'])
            assert np.array_equal(f['fixed'].astype(bool),np.arange(len(f['sigma']))==2)
            J,cos,delta=test_pulse(source['vv'],pairs,f,u)
            names=list(f['names']); rho=1/f['sigma']; change=u['delta'];vol=f['vol']
            assert abs(sum(vol)-19528.93197376)<1e-4 and rho[2]==50
            y=f['y'];v=f['V_pred']
            base=100*norm(y-v)/norm(y)
            obj=norm((y-v)/np.abs(v))
            exact=J*(y/v)[:,None]
            np.testing.assert_allclose(base,f['residual_pct'],atol=1e-8)
            common=dict(variant=variant,record=rec,step=i,frame=frame)
            if original:
                rows=[r for r in ref if int(r['step'])==i]
                for r in rows:
                    j=names.index(r['compartment'])
                    np.testing.assert_allclose(rho[j],float(r['rho_ohm_m']),atol=1e-8,rtol=0)
                    if j!=2:
                        np.testing.assert_allclose(change[j],float(r['delta_rho_ohm_m']),atol=1e-8,rtol=0)
            free_names=[name for j,name in enumerate(names) if not f['fixed'][j]]
            outside=[n for n,val in zip(names,rho) if n in BOUNDS and not BOUNDS[n][0]-1e-7<=val<=BOUNDS[n][1]+1e-7]
            active=[n for n,b in zip(names,f['bound']) if b and n!='bones']
            if variant.endswith('_box'):
                assert not outside
            summary.append(dict(**common,beats=len(pairs),converged=int(f['converged']),stop=stop,
                accepted=accepted,objective=obj,base_pct=base,pulse_pct=u['res'],pulse_plain_pct=u['plain'],
                pulse_cond=np.linalg.cond(J),base_cond=np.linalg.cond(exact),outside_scenario='|'.join(outside),
                at_bound='|'.join(active),min_abs_predicted_v=np.min(abs(v))))
            for j,name in enumerate(names):
                fixed=bool(f['fixed'][j])
                a=free_names.index(name) if not fixed else None
                tissue.append(dict(**common,region=name,volume_ml=vol[j],initial_rho=1/f['start'][j],
                    rho_ohm_m=rho[j],delta_ohm_m=None if fixed else change[j],fixed=int(fixed),
                    q25=None if fixed else u['p25'][a],q75=None if fixed else u['p75'][a],
                    positive=None if fixed else int(u['pos'][a]),beats=len(pairs)))
            if np.size(f['fd']):
                for j,correct,prior in np.atleast_2d(f['fd']):
                    fd.append(dict(**common,region=names[int(j)-1],log_step=1e-4,
                                   corrected_rel_error=correct,original_rel_error=prior))
            for j,a in enumerate(free_names):
                for k in range(j+1,len(free_names)):
                    correlations.append(dict(**common,first=a,second=free_names[k],
                                             pulse_sensitivity_cosine=cos[j,k]))
            idx=[j for j,n in enumerate(names) if n.startswith('lungs')]
            lung,dl,v_lung=weighted_lungs(rho,change,vol,idx)
            if original:
                np.testing.assert_allclose([lung,dl],[float(lungs[i][k]) for k in ['rho_ohm_m','delta_rho_ohm_m']],rtol=1e-10)
            wide=dict(**common,soft=rho[0],dsoft=change[0],fat=rho[4] if 'fat' in names else None,
                      dfat=change[4] if 'fat' in names else None,heart=rho[1],dheart=change[1],
                      lung=lung,dlung=dl,lung_derived=int(len(idx)>1),base_pct=base,
                      pulse_pct=u['res'],pulse_plain_pct=u['plain'],objective=obj,converged=int(f['converged']))
            columns.append(wide)
    for variant in variants:
        vals=[x for x in columns if x['variant']==variant]
        for group,sub in [('06',vals[:1]),('08',vals[1:]),('all',vals)]:
            s={k:float(np.mean([x[k] for x in sub])) for k in ('base_pct','pulse_pct','pulse_plain_pct','objective')}
            cond.append(dict(variant=variant,group=group,n=len(sub),converged=sum(x['converged'] for x in sub),**s))
    for name,rows in [('quality',summary),('tissues',tissue),('overview',columns),
                      ('columns',correlations),('derivative',fd),('averages',cond)]:
        if rows:
            write(out,name,rows)
    print(len(columns),'states',len(tissue),'regions',len(fd),'columns checked')
    for s in cond:
        if s['group']=='all':
            print(s['variant'],s['converged'],*[round(s[k],5) for k in ('objective','base_pct','pulse_pct','pulse_plain_pct')])


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--variant',action='append',choices=PRIMARY+OTHER)
    args=parser.parse_args()
    assemble(args.out,args.variant or PRIMARY+OTHER)
