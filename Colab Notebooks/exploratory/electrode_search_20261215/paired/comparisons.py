"""Separate changes of spatial discretisation, CT fractions, arm material and floating pads."""
from report import *


def collect(check):
    effects=[];tests=[];sets=[];quality=[]
    for s,schemes in S.items():
        for level in range(3):
            directory=WORK/f'{s}_L{level}'
            p=read(directory/'pads.json')
            require(p['mesh_sha']==sha(Path(p['path'])) and p['pads_sha']==sha(Path(p['pads'])),'input')
            pc=p['contacts']
            for row in pc:
                require(abs(row['area_mm2']-np.pi*2.5**2)<1e-4 and row['offset_mm']<.75,'contact QC')
            if level==0:
                from scipy.io import whosmat
                arrays={n:shape[0] for n,shape,_ in whosmat(p['path'])}
                count,nt,changed=arrays['nodes_mm'],arrays['elems'],0
                tries=0
            else:
                summary=read(directory/'ready.json')
                count,nt,changed,tries=[summary[k] for k in ('nodes','elements','changed','attempts')]
                require(summary['quality']['passed'],'failed final mesh')
                ref=read(directory.parent/f'{s}_L0'/'pads.json')['contacts']
                require(len(ref)==len(pc),'contact count')
                for first,second in zip(ref,pc):
                    require(first['tepc']==second['tepc'] and first['role']==second['role'],'pad sequence')
                    for key in ('area_mm2','offset_mm','raw_to_patch_mm','support_radius_mm'):
                        require(abs(first[key]-second[key])<1.e-6, 'changed contact support')
            quality.append(dict(subject=s,level=level,nodes=count,tets=nt,remapped=changed,attempts=tries,
                  electrodes=len(pc),max_offset_mm=max(q['offset_mm'] for q in pc),
                  max_raw_to_patch_mm=max(q['raw_to_patch_mm'] for q in pc),
                  area_error_max_mm2=max(abs(q['area_mm2']-np.pi*2.5**2) for q in pc)))
            if level==0:
                sets.extend(pc)
        for k in schemes:
            base=load_case(s,k,0)
            step=load_case(s,k,1,'inherit')
            remapped=load_case(s,k,1)
            final=load_case(s,k,2)
            for i,channel in enumerate(('arm','tepc')):
                def Z(item):
                    return item['T'][1+2*i][2*i]
                z0,z1,z2,z3=map(Z,[base,step,remapped,final])
                scale=abs(z1-z0)+abs(z2-z1)
                tests.append(dict(subject=s,tepc=k,channel=channel,base=z0,inherit=z1,
                     remap=z2,fine=z3,space=z1-z0,ct=z2-z1,combined=z2-z0,
                     ct_abs_share=abs(z2-z1)/scale if scale else None,
                     cancellation=1-abs(z2-z0)/scale if scale else None,final_step=z3-z2,
                     space_pass=int(abs(z1-z0)<=.02+.005*abs(z1)),
                     ct_pass=int(abs(z2-z1)<=.02+.005*abs(z2))))
                modes=['mix','floating']
                if s=='U2' and i==1:modes.append('chest')
                for mode in modes:
                    r=load_case(s,k,2,mode)
                    active=matrix(final)[i]
                    v=matrix(r)[i]
                    m=float(sum(active[:3]))
                    effects.append(dict(subject=s,tepc=k,channel=channel,mode=mode,Z_base=z3,Z_case=Z(r),
                             diff_mohm=1000*(Z(r)-z3),grid_step_mohm=1000*abs(z3-z2),
                             J_ext_before=m,J_ext_after=sum(v[:3]),
                             dJ_ext=sum(v[:3])-m,dJ_join=v[3]-active[3],dJ_heart=v[7]-active[7],
                             dJ_lung=v[5]-active[5],dJ_fat_region=v[8]-active[8],
                             deltaZ_for_dln001_mohm=m,cross_before=final['T'][1+2*i][2-2*i]))
    write('contacts.csv',sets,check)
    write('refinement.csv',quality,check)
    write('source_split.csv',tests,check)
    write('arm_effects.csv',effects,check)
    modes=[(1,'inherit'),(2,'mix'),(2,'floating')]
    extra=[r for s in S for l,m in modes for r in response_rows(s,l,m)]
    extra+=[r for r in response_rows('U2',2,'chest') if r['channel']=='tepc']
    write('other_fields.csv',extra,check)


if __name__=='__main__':
    collect('--check' in sys.argv)
