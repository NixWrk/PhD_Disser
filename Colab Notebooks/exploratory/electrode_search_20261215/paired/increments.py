"""Independent bounded central differences. See README for the truncation bound."""
import sys
import numpy as np
from run import WORK, HERE, read, sha, freeze, require, matlab
from report import S, load_case, matrix, write


def verify(p):
    for sub, schemes in S.items():
        for k in schemes:
            q=read(WORK/f'{sub}_L2/TEPC{k}_increments.json')
            require((q['subject'],q['tepc'],q['manifest'])==(sub,k,sha(p)), 'changed increment source')
            ref=load_case(sub,k,2)
            np.testing.assert_allclose(q['T'],ref['T'],atol=1.e-7,rtol=0.)
            require(q['residual']<1.e-7,'residual')
            for i,channel in enumerate(('arm','tepc')):
                j=matrix(ref)[i]
                ds=[sum(j[:3]),sum(j[:5]),*j[5:]]
                scale=np.sqrt(q['T'][2*i][2*i]*q['T'][2*i+1][2*i+1])
                for v,tissue in enumerate(('ext','soft','lung','bone','heart','fat')):
                    a,b,c=q['series'][v][i]
                    row=dict(subject=sub,tepc=k,channel=channel,tissue=tissue,
                             J=ds[v],terminal=a,residual=q['residual'])
                    for ix,h in enumerate((.0005,.00025),start=1):
                        z=-np.expm1(np.array([-h,h]))
                        plus,minus=z*(a+z*(b+z*c))
                        fd=(plus-minus)/(2*h)
                        tail=scale*sum(abs(z)**4/(1-abs(z)))/(2*h)
                        tol=1.e-6*(1.+abs(ds[v]))+tail
                        row.update({f'h{ix}':h,f'plus{ix}':plus,f'minus{ix}':minus,
                                    f'fd{ix}':fd,f'tail{ix}':tail,f'tol{ix}':tol,
                                    f'err{ix}':abs(fd-ds[v]),f'pass{ix}':int(abs(fd-ds[v])<=tol)})
                    yield row


def main(check):
    plans=[read(WORK/f'cases_active_{s}2.json') for s in ('U2','U1')]
    p=dict(plans[0],cases=[a['cases'][0] for a in plans],inc=sha(HERE/'increments.m'))
    require(plans[0]['rho']==plans[1]['rho'] and plans[0]['arm_faces_m']==plans[1]['arm_faces_m'],'anchor')
    f=WORK/'increments.json'
    freeze(f,p)
    if not check:
        matlab('increments',f)
    results=list(verify(f))
    require(len(results)==132,'control count')
    write('increments.csv',results,check)
    print(len(results),max(r['err2'] for r in results),sum(r['pass2'] for r in results))


if __name__=='__main__':
    main('--check' in sys.argv)
