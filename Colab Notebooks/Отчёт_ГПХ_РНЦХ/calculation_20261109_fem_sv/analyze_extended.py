"""Compare direct extended-volume curves with the initial linear FEM estimate."""
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_fem import HERE,OUT,read,write,sha

def roots(v,z,target):
    found=[]
    for a,b,za,zb in zip(v[:-1],v[1:],z[:-1],z[1:]):
        if za==target:found.append(float(a))
        if (za-target)*(zb-target)<0:found.append(float(a+(target-za)*(b-a)/(zb-za)))
    if z[-1]==target:found.append(float(v[-1]))
    return sorted(set(round(r,9) for r in found))

def main():
    cfg=read(OUT/'jobs.json');sig=read(OUT/'signals.json');checks=[];intervals=[];sources=[]
    for sub in ['nik','georg']:
        job=next(j for j in cfg['jobs'] if j['subject']==sub and j['rho_fixed_ohm_m'][3]==1.35)
        data=read(OUT/'fem'/(job['id']+'.json'));v0=job['sphere']['volume_ml'];b=data['fit']['baseline'][0]
        lo,hi=[v['rows'][0] for v in data['volume_variants']];kv=(hi['Z_t_ohm']-lo['Z_t_ohm'])/(.1*v0)
        jt=np.array(b['J_t_logrho'][:2]);rec=sig['subjects'][sub]['records'][0];x=np.array(sig['phase_rr'])
        curve={0:[(v0,b['Z_t_ohm'])],.1:[],.4:[]}
        curve[0]+=[(.95*v0,lo['Z_t_ohm']),(1.05*v0,hi['Z_t_ohm'])]
        for pc in data['property_controls']:curve[pc['phase_rr']].append((v0,pc['rows'][0]['Z_t_ohm']))
        files=sorted((OUT/'extended_volume'/sub).glob('checked_*/result.json'))
        if not files:continue
        for f in files:
            d=read(f);factor=d['variant']['factor'];v=factor*v0
            sources.append(dict(path=str(f.relative_to(HERE)),sha256=sha(f)))
            for r in d['answers']:
                phase=r['phase_rr'];dl=np.array(data['dlogrho_FEM'])[:,int(round(phase/.005))]
                linear=b['Z_t_ohm']+kv*(v-v0)+(jt@dl if phase else 0)
                checks.append(dict(subject=sub,job_id=job['id'],record_id=rec['record_id'],phase_rr=phase,factor=factor,
                    V_ml=v,Zt_direct_ohm=r['Z_t_ohm'],Zt_linear_ohm=linear,error_ohm=r['Z_t_ohm']-linear,
                    equivalent_local_error_ml=(r['Z_t_ohm']-linear)/kv,
                    homogeneous_error=d['homogeneous_assembly_error'],heterogeneous_error=d['heterogeneous_assembly_error'],
                    CEM_relative_residual=r['system_checks']['system_relative_residual'],CEM_reciprocity_ohm=r['system_checks']['reciprocity_ohm']))
                curve[phase].append((v,r['Z_t_ohm']))
        endpoint=[]
        fig,ax=plt.subplots(figsize=(8,5))
        for phase,values in curve.items():
            values=sorted(values);vol=np.array([r[0] for r in values]);z=np.array([r[1] for r in values]);ii=int(round(phase/.005))
            target=b['Z_t_ohm']+rec['signal']['ttrkg']['delta_Z_from_QRS_ohm'][ii]
            dl=np.array(data['dlogrho_FEM'])[:,ii];vlin=v0+(target-b['Z_t_ohm']-jt@dl)/kv
            rr=roots(vol,z,target);monotone=bool(np.all(np.diff(z)>0) or np.all(np.diff(z)<0))
            if phase:endpoint.append(dict(phase=phase,roots_ml=rr,V_linear_ml=float(vlin),monotone=monotone,
                range_ml=[float(vol.min()),float(vol.max())],target_ohm=target))
            ax.plot(vol,z-b['Z_t_ohm'],'o-',label=f'direct phase {phase:.2f}')
            ax.plot(vol,kv*(vol-v0)+(jt@dl if phase else 0),'--',alpha=.5)
            if phase:ax.scatter([vlin],[target-b['Z_t_ohm']],marker='x',s=70,color='black')
        ax.set(xlabel='Equivalent sphere volume, mL',ylabel='Z TT − F(V₀,ρ₀), Ω',title=sub+' — direct FEM and initial linearization')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(HERE/'figures'/f'{sub}_extended_direct.png',dpi=160);plt.close(fig)
        start=next(e for e in endpoint if e['phase']==.1);end=next(e for e in endpoint if e['phase']==.4)
        rr=rec['signal']['ttrkg']['rr_median_s'];k=.3*rr/(rr-.16);m=1/(1-k)
        pairs=list(itertools.product(start['roots_ml'],end['roots_ml']))
        if not pairs:pairs=[(None,None)]
        for vs,ve in pairs:
            a0=(vs-ve)/2 if vs is not None and ve is not None else None
            intervals.append(dict(subject=sub,job_id=job['id'],record_id=rec['record_id'],start_phase_rr=.1,end_phase_rr=.4,
                V_start_piecewise_direct_ml=vs,V_end_piecewise_direct_ml=ve,A0_piecewise_direct_ml=a0,
                A1_piecewise_direct_ml=a0*m if a0 is not None else None,PR_s=.16,RR_s=rr,Ts_s=.3*rr,k=k,multiplier=m,
                A0_initial_linear_ml=(start['V_linear_ml']-end['V_linear_ml'])/2,
                start_roots_count=len(start['roots_ml']),end_roots_count=len(end['roots_ml']),
                direct_curve_monotone=start['monotone'] and end['monotone'],
                interval_status='piecewise_interpolation_of_direct_FEM_nodes_not_converged_nonlinear_inverse' if a0 is not None else 'target_outside_checked_direct_range_or_no_root',
                absolute_baseline_reconciled=False,CT_used_to_choose_volume_nodes=False,
                start_nodes_range_ml=start['range_ml'],end_nodes_range_ml=end['range_ml']))
    pd.DataFrame(checks).to_csv(HERE/'extended_volume_checks.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(intervals).to_csv(HERE/'extended_interval_results.csv',index=False,encoding='utf-8-sig')
    write(OUT/'extended_results.json',dict(checks=checks,intervals=intervals,source_files=sources))
    print(pd.DataFrame(intervals).to_string(index=False))
if __name__=='__main__':main()
