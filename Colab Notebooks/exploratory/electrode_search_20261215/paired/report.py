"""Collect paired simulations; preserve failures, sign and scale for every scheme."""
import csv
import io
import sys
import json
from pathlib import Path
import numpy as np
from run import WORK,HERE,read,sha,freeze,require,anchor
from limits import bounds

S = {'U1':[2,4,5,6,7], 'U2':list(range(2,8))}
PARTS = ['near_I','near_V','distal_rest','join','other_soft','lung','bone','heart','fat']


def write(name,rows,check=False):
    f=io.StringIO(newline='')
    out=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    out.writeheader()
    for r in rows:
        require(set(r)==set(rows[0]),'columns')
        require(all(np.isfinite(v) for v in r.values() if isinstance(v,float)), 'finite')
        out.writerow({k:f"{v:.12g}" if isinstance(v,float) else v for k,v in r.items()})
    file=HERE/name
    if check or file.exists():
        require(file.read_text(encoding="utf-8")==f.getvalue(),"table changed "+name)
    else:
        with file.open('x',encoding="utf-8",newline="") as fp:fp.write(f.getvalue())


def load_case(sub,scheme,level,mode='active'):
    folder=WORK/f'{sub}_L{level}'
    file=folder/f'TEPC{scheme}_{mode}.json'
    row=read(file)
    require((row['subject'],row['tepc'],row['level'],row['mode'])==(sub,scheme,level,mode),'identity')
    qc=row['qc']
    require(qc['system_relative_residual']<1e-7 and qc['reciprocity_ohm']<1e-7,'QC')
    require(np.max(np.abs(np.array(row['T'])-np.array(row['T']).T))<1e-7,'reciprocity')
    pl,=[p for p in WORK.glob(f'cases_{mode}_*.json') if sha(p)==row['manifest']]
    manifest=read(pl)
    job,=[a for a in manifest['cases'] if a['subject']==sub and a['level']==level]
    require(job['mesh_sha']==read(folder/'pads.json')['mesh_sha'],'mesh provenance')
    np.testing.assert_array_equal(manifest['rho'],anchor)
    return row


def matrix(row):
    return np.array([row['Jarm'],row['Jtepc']])


def values(row):
    a=matrix(row)
    return dict(ext=a[:,:3].sum(1),soft=a[:,:5].sum(1),rest=a[:,3:5].sum(1),
                fat=a[:,8],lung=a[:,5],heart=a[:,7],combined=a[:,:5].sum(1)+a[:,8])


def ratio(v):
    require(abs(v[0])>1.e-10,'division by zero')
    return v[1]/v[0]


def arms(check=False):
    rows=[];controls=[];fd=[]
    for s in S:
        for q in (1024,4096):
            a=read(WORK/f'{s}_original_q{q}.json')
            require(a['manifest']==sha(WORK/'control.local.json'),'original manifest')
            controls.append(dict(subject=s,q=q,Zarm=a['T'][1][0],Zlateral=a['T'][3][2],
                    max_error_Z=a['err'],max_error_J=a['errj'],residual=a['qc']['system_relative_residual'],
                    reciprocity=a['qc']['reciprocity_ohm']))
        sims={key:read(WORK/f'{s}_arms_{key}.json') for key in
              ['base','float','p02','m02','p01','m01','soft3','mix_all','mix_far']}
        z=lambda k:sims[k]['T'][1][0]
        jd=sum(sims['base']['J'][:3])
        for key,a in sims.items():
            require(a['manifest']==sha(WORK/'zones.local.json'),'arm manifest')
            rows.append(dict(subject=s,scenario=key,rho_ext=a['rho'][0],rho_ext_far=a['rho'][2],
                     Z=z(key),delta_Z=z(key)-z('base'),J_extension=sum(a['J'][:3]),
                     **dict(zip(PARTS,a['J'])),residual=a['qc']['system_relative_residual'],
                     reciprocity=a['qc']['reciprocity_ohm']))
        def diff(k):return (z('p'+k)-z('m'+k))/(2*sims['p'+k]['step'])
        big,small=diff('02'),diff('01')
        fd.append(dict(subject=s,adjoint=jd,h02=big,h01=small,rel02=abs(big/jd-1),rel01=abs(small/jd-1),
                       ratio=abs((big-jd)/(small-jd)),extrapolated=(4*small-big)/3))
        require(abs(small/jd-1)<2.e-5 and abs(big-jd)>3.8*abs(small-jd),'step halving')
    write('reference.csv',controls,check)
    write('arm_scenarios.csv',rows,check)
    write('arm_differences.csv',fd,check)


def response_rows(sub,level,mode):
    for k in S[sub]:
        q=load_case(sub,k,level,mode)
        for i,col in enumerate(('arm','tepc')):
            js=matrix(q)[i]
            yield dict(subject=sub,tepc=k,level=level,mode=mode,channel=col,
                       Z=q['T'][1+2*i][2*i],Z_cross=q['T'][1+2*i][2-2*i],
                       J_ext=js[:3].sum(),J_soft=js[:5].sum(),**dict(zip(PARTS,js)),
                       residual=q['qc']['system_relative_residual'],reciprocity=q['qc']['reciprocity_ohm'])


def separation(sub,k,level):
    q=load_case(sub,k,level)
    a=values(q)
    h=a['heart']
    noise=np.array([a['soft'],a['fat']]).T
    fit=np.linalg.solve(noise,h*.001)
    resid=h*(-.001)+noise@fit
    r=np.array(anchor)
    r[[0,4,3]]*=np.exp([fit[0],fit[1],-.001])
    valid=all(lo<=t<=hi for t,(lo,hi) in zip(r,bounds()))
    keep=lambda v: np.linalg.norm(h-v*(h@v)/(v@v))/np.linalg.norm(h)
    rows=matrix(q)
    require(np.linalg.matrix_rank(noise)==2 and np.max(np.abs(resid))<1.e-12,'null example')
    return dict(subject=sub,tepc=k,level=level,heart_arm=h[0],heart_chest=h[1],
                arm_ratio=ratio(a['ext']),heart_ratio=ratio(h),
                heart_to_ext_amplification=abs(ratio(h)/ratio(a['ext'])),
                heart_kept_ext=keep(a['ext']),heart_kept_joint=keep(a['combined']),
                soft_fat_rank=int(np.linalg.matrix_rank(noise)),condition_soft_fat=np.linalg.cond(noise),
                dln_heart=-.001,dln_soft=fit[0],dln_fat=fit[1],within_bounds=int(valid),
                max_linear_change_mohm=1000*np.max(np.abs(resid)))


def transitions(sub,l0,l1):
    for k in S[sub]:
        first=load_case(sub,k,l0)
        second=load_case(sub,k,l1)
        for i,channel in enumerate(('arm','tepc')):
            prev=first['T'][2*i+1][2*i]
            cur=second['T'][2*i+1][2*i]
            tol=.02+.005*abs(cur)
            a,b=matrix(first)[i],matrix(second)[i]
            yield dict(subject=sub,tepc=k,channel=channel,old=l0,new=l1,Z0=prev,Z1=cur,
                       diff_ohm=cur-prev,tol_ohm=tol,ratio=abs(cur-prev)/tol,pass_Z=int(abs(cur-prev)<=tol),
                       pass_1pct=int(abs(cur-prev)<=.01*abs(cur)),dJ_ext=sum((b-a)[:3]),
                       dJ_heart=b[7]-a[7],rel_heart=abs((b[7]-a[7])/b[7]),
                       dJ_soft=sum((b-a)[:5]),dJ_fat=b[8]-a[8],dJ_lung=b[5]-a[5])


if __name__=='__main__':
    check='--check' in sys.argv
    arms(check)
    if '--arms' not in sys.argv:
        write('paired_fields.csv',[r for s in S for l in range(3) for r in response_rows(s,l,'active')],check)
        write('directions.csv',[separation(s,k,l) for s in S for k in S[s] for l in range(3)],check)
        write('mesh_steps.csv',[r for s in S for l in [1,2] for r in transitions(s,l-1,l)],check)
