"""Independent finite changes for a compensating tissue direction, same U2 TEPC-4 geometry."""
import sys
import numpy as np
from run import WORK,HERE,read,sha,freeze,require,matlab,anchor,classify
from report import load_case,matrix,write,separation


def run(check):
    p=read(WORK/'cases_active_U22.json')
    r=load_case('U2',4,2)
    point=separation('U2',4,2)
    require(point['within_bounds']==1,'outside allowed range')
    p['T0']=r['T']
    p['check_code']=sha(HERE/'nonlinear.m')
    p['tests']=[]
    for name,i,comp in [('ref',0,0),('heart1',1,0),('heart05',.5,0),('cancel1',1,1),('cancel05',.5,1)]:
        dx=np.array([point['dln_soft']*comp]*5+[0,0,-.001,point['dln_fat']*comp])*i
        rho=np.array([anchor[0]]*5+list(anchor[1:]))*np.exp(dx)
        classify(rho[4:],mode='primary',frequency_hz=100000,device='Scorpion')
        p['tests'].append(dict(label=name,rho=list(rho),dln=list(dx),linear=list(1000*matrix(r)@dx)))
    f=WORK/'compensation.json'
    freeze(f,p)
    if not check:matlab('nonlinear',f)
    out=[]
    for row in p['tests']:
        a=read(WORK/'U2_L2'/(row['label']+'_check.json'))
        require(a['manifest']==sha(f) and max(a['qc'])<1e-7,'compensation check')
        d=row['dln']
        out.append(dict(case=row['label'],dln_soft=d[0],dln_fat=d[8],dln_heart=d[7],
                     arm_linear=row['linear'][0],tepc_linear=row['linear'][1],
                     arm_mohm=a['dZ_mohm'][0],tepc_mohm=a['dZ_mohm'][1],
                     residual=a['qc'][0],reciprocity=a['qc'][1]))
    write('compensation.csv',out,check)


if __name__=='__main__':
    run('--check' in sys.argv)
