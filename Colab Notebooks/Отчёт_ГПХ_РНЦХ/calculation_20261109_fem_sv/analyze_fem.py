"""Analyze the FEM-only chain, then open CT references. No CT target in inversion."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare_fem import HERE,ROOT,OUT,OLD,read,sha,write,relative
WINDOWS={'main':(.10,.40),'early':(.08,.38),'late':(.12,.42),'short':(.10,.35),'long':(.10,.45)}
PRS=[.12,.16,.20]
def array(v):return np.asarray(v,dtype=float)
def interp(p,x,y):return float(np.interp(p,x,y))
def radius(v):return float(np.cbrt(v*3000/(4*np.pi))) if v>0 else None
def rows(v):return [v] if isinstance(v,dict) else v
def csv(name,data):pd.DataFrame(data).to_csv(HERE/name,index=False,encoding='utf-8-sig')
def safe(v):
    if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):return [safe(x) for x in v]
    if isinstance(v,(float,np.floating)) and not np.isfinite(v):return None
    if isinstance(v,np.generic):return v.item()
    return v
def correction(rr,ts,pr):
    k=ts/(rr-pr) if rr>pr else None
    return (k,1/(1-k)) if k is not None and 0<=k<1 else (k,None)

def main():
    signals=read(OUT/'signals.json');config=read(OUT/'jobs.json');x=array(signals['phase_rr'])
    all_results=[];operators=[];traces=[];phase_rows=[];direct=[];baseline_rows=[];time_rows=[];pulse_fit=[]
    for job in config['jobs']:
        path=OUT/'fem'/(job['id']+'.json')
        if not path.exists():continue
        result=read(path);fit=result['fit'];base=rows(fit['baseline']);variants=rows(result['volume_variants'])
        lo=rows(variants[0]['rows']);hi=rows(variants[1]['rows']);rho=array(fit['rho_ohm_m'])
        records=signals['subjects'][job['subject']]['records'];v0=job['sphere']['volume_ml']
        jb=array([r['J_b_logrho'][:2] for r in base]);dl=np.linalg.pinv(jb)@array([r['signal']['lateral']['delta_Z_from_QRS_ohm'] for r in records])
        assert np.allclose(dl,result['dlogrho_FEM'],rtol=1e-9,atol=1e-12)
        svals=np.linalg.svd(jb,compute_uv=False);cond=float(svals[0]/svals[-1])
        residual=jb@dl-array([r['signal']['lateral']['delta_Z_from_QRS_ohm'] for r in records])
        bound=bool(np.any(np.isclose(rho[:2],job['lower_rho_ohm_m'],rtol=0,atol=1e-3)) or np.any(np.isclose(rho[:2],job['upper_rho_ohm_m'],rtol=0,atol=1e-3)))
        pulse_fit.append(dict(job_id=job['id'],condition_number_Jb=cond,singular_values=svals.tolist(),
             pulse_fit_rmse_ohm=float(np.sqrt(np.mean(residual**2))),max_abs_dlogrho=float(np.max(abs(dl))),
             sequential_reproducibility_assumption=True))
        for i,r in enumerate(records):
            b=base[i];kv=(hi[i]['Z_t_ohm']-lo[i]['Z_t_ohm'])/(.1*v0)
            kb=(hi[i]['Z_b_ohm']-lo[i]['Z_b_ohm'])/(.1*v0)
            sl=(b['Z_t_ohm']-lo[i]['Z_t_ohm'])/(.05*v0);sr=(hi[i]['Z_t_ohm']-b['Z_t_ohm'])/(.05*v0)
            zt=array(r['signal']['ttrkg']['delta_Z_from_QRS_ohm']);jt=array(b['J_t_logrho'][:2])
            dv=(zt-jt@dl)/kv;volume=v0+dv
            # Joint diagnostic with FEM-predicted lateral cardiac sensitivity retained.
            # Same repeated-phase hypothesis, one common relative volume across montages.
            kbs=array([(hi[k]['Z_b_ohm']-lo[k]['Z_b_ohm'])/.1 for k in range(len(base))])
            matrix=np.vstack([np.column_stack([jb,kbs]),np.r_[jt,kv*v0]])
            obs=np.vstack([array([q['signal']['lateral']['delta_Z_from_QRS_ohm'] for q in records]),zt])
            joint=np.linalg.lstsq(matrix,obs,rcond=None)[0];joint_v=v0*(1+joint[2])
            op=dict(job_id=job['id'],subject=job['subject'],record_id=r['record_id'],case_id=r['case_id'],
                rho_ohm_m=rho.tolist(),V0_ml=v0,R0_mm=job['sphere']['radius_mm'],center_lps_mm=job['sphere']['centre_lps_mm'],
                J_b_logrho=b['J_b_logrho'],J_t_logrho=b['J_t_logrho'],Kv_t_ohm_per_ml=kv,Kv_b_ohm_per_ml=kb,
                Kv_t_lower=sl,Kv_t_upper=sr,monotone_three_volumes=bool(sl*sr>0),
                secant_asymmetry_fraction=abs(sr-sl)/max(abs(kv),1e-30),condition_number_Jb=cond,
                tested_volume_range_ml=[.95*v0,1.05*v0],Zt_model=b['Z_t_ohm'],Zt_measured=r['signal']['ttrkg']['Z0_ohm'],
                Zb_model=b['Z_b_ohm'],Zb_measured=r['signal']['lateral']['Z0_ohm'],
                absolute_TT_mismatch_ohm=b['Z_t_ohm']-r['signal']['ttrkg']['Z0_ohm'],
                equivalent_linear_origin_shift_ml=(r['signal']['ttrkg']['Z0_ohm']-b['Z_t_ohm'])/kv,
                property_at_boundary=bound,joint_diagnostic_condition=float(np.linalg.cond(matrix)))
            operators.append(op);baseline_rows.append(op)
            tr=dict(job=job,record=r,op=op,x=x,dl=dl,rho_time=rho[:2,None]*np.exp(dl),zt=zt,volume=volume,joint_volume=joint_v)
            traces.append(tr)
            for window,(start,end) in WINDOWS.items():
                for pr in PRS:
                    row=interval(tr,window,start,end);rr=r['signal']['ttrkg']['rr_median_s'];ts=(end-start)*rr;k,m=correction(rr,ts,pr)
                    rejected=('nonpositive_volume' in row['status'] or 'negative_ejection_estimate' in row['status'])
                    row.update(RR_s=rr,Ts_s=ts,PR_s=pr,k=k,atrial_multiplier=m,A1_ml=row['A0_ml']*m if m is not None else None,
                        A1_status=('rejected_geometry_raw_algebra_retained' if rejected else 'time_hypothesis_not_measured') if m else 'invalid_k',
                        SV_accepted=False,timing_measured=False)
                    all_results.append(row)
            for j,phase in enumerate(x):
                phase_rows.append(dict(job_id=job['id'],subject=job['subject'],record_id=r['record_id'],phase_rr=phase,
                    time_since_candidate_QRS_s=phase*r['signal']['ttrkg']['rr_median_s'],
                    Zt0_ohm=op['Zt_measured'],delta_Zt_ohm=zt[j],
                    delta_Zb_ohm=r['signal']['lateral']['delta_Z_from_QRS_ohm'][j],
                    dlogrho_soft=dl[0,j],dlogrho_lung=dl[1,j],rho_soft_ohm_m=tr['rho_time'][0,j],rho_lung_ohm_m=tr['rho_time'][1,j],
                    delta_rho_soft_ohm_m=tr['rho_time'][0,j]-rho[0],delta_rho_lung_ohm_m=tr['rho_time'][1,j]-rho[1],
                    V_ml=volume[j],r_mm=radius(volume[j]),V_joint_diagnostic_ml=joint_v[j],
                    lateral_heart_predicted_ohm=kb*dv[j],lateral_pulse_residual_ohm=residual[i,j]))
            rr=r['signal']['ttrkg']['rr_median_s']
            for dr,dt,dp in itertools.product([-.02,0,.02],repeat=3):
                k,m=correction(rr+dr,.3*rr+dt,.16+dp)
                time_rows.append(dict(job_id=job['id'],record_id=r['record_id'],RR_s=rr+dr,Ts_s=.3*rr+dt,PR_s=.16+dp,k=k,multiplier=m))
        for pc in rows(result['property_controls']):
            for c in rows(pc['rows']):
                direct.append(dict(job_id=job['id'],case_id=c['case_id'],phase_rr=pc['phase_rr'],
                    rho_ohm_m=pc['rho_ohm_m'],TT_error_ohm=c['Z_t_ohm']-c['linear_Z_t_ohm'],
                    lateral_error_ohm=c['Z_b_ohm']-c['linear_Z_b_ohm']))
    # Freeze electrical results before opening CT phase targets.
    electrical=dict(schema='fem_only_electrical_results_v1',operators=operators,intervals=all_results,pulse_fits=pulse_fit,direct_checks=direct)
    write(OUT/'electrical_frozen.json',safe(electrical));frozen_sha=sha(OUT/'electrical_frozen.json')
    compare_ct(all_results,traces)
    csv('main_results.csv',all_results);csv('baseline_and_sensitivities.csv',baseline_rows)
    csv('phase_trajectories.csv',phase_rows);csv('direct_property_checks.csv',direct)
    csv('timing_sensitivity.csv',time_rows);csv('pulse_inverse_diagnostics.csv',pulse_fit)
    write(HERE/'results.json',safe(dict(electrical_frozen_sha256=frozen_sha,complete_job_count=len(set(t['job']['id'] for t in traces)),
          main_results=all_results,operators=operators,pulse_fit=pulse_fit,direct_property_checks=direct)))
    plot(traces,all_results)
    if all_results:
        df=pd.DataFrame(all_results);print(df[(df.window=='main')&(df.PR_s==.16)][['job_id','record_id','A0_ml','A1_ml','status']].to_string(index=False))

def interval(tr,window,start,end):
    x=tr['x'];v=tr['volume'];op=tr['op'];r=tr['record'];rho=tr['rho_time'];mask=(x>=start)&(x<=end)
    vs,ve=interp(start,x,v),interp(end,x,v);flags=[]
    if min(vs,ve,min(v[mask]))<=0:flags.append('nonpositive_volume')
    if max(abs(v[mask]-op['V0_ml']))>.05*op['V0_ml']:flags.append('outside_initial_5pct_volume_span')
    if not op['monotone_three_volumes']:flags.append('nonmonotone_three_volume_response')
    if vs<ve:flags.append('negative_ejection_estimate')
    if op['property_at_boundary']:flags.append('rho_search_boundary')
    if abs(op['equivalent_linear_origin_shift_ml'])>.05*op['V0_ml']:flags.append('absolute_TT_base_incompatible_with_tested_span')
    # Pulse-shape comparisons below are conditional despite retaining absolute discrepancy.
    return dict(job_id=tr['job']['id'],subject=tr['job']['subject'],record_id=r['record_id'],case_id=r['case_id'],
        window=window,start_phase_rr=start,end_phase_rr=end,recording_window_s=r['window_s'],
        breathing_status=r['annotation_status'],n_cycles=r['signal']['ttrkg']['n_cycles'],
        rho_soft0_ohm_m=op['rho_ohm_m'][0],rho_lung0_ohm_m=op['rho_ohm_m'][1],rho_heart_ohm_m=op['rho_ohm_m'][3],
        h_mm=None,h_status='not_a_scalar_input_in_CT_FEM',Zt0_ohm=op['Zt_measured'],Zt0_FEM_ohm=op['Zt_model'],
        Zb0_ohm=op['Zb_measured'],Zb0_FEM_ohm=op['Zb_model'],
        delta_Zt_end_minus_start_ohm=interp(end,x,tr['zt'])-interp(start,x,tr['zt']),
        rho_soft_start_ohm_m=interp(start,x,rho[0]),rho_soft_end_ohm_m=interp(end,x,rho[0]),
        rho_lung_start_ohm_m=interp(start,x,rho[1]),rho_lung_end_ohm_m=interp(end,x,rho[1]),
        R0_mm=op['R0_mm'],V0_ml=op['V0_ml'],r_start_mm=radius(vs),r_end_mm=radius(ve),
        V_start_ml=vs,V_end_ml=ve,D_H_ml=vs-ve,A0_ml=(vs-ve)/2,
        A0_joint_lateral_heart_diagnostic_ml=(interp(start,x,tr['joint_volume'])-interp(end,x,tr['joint_volume']))/2,
        status=';'.join(flags) if flags else 'conditional_local_estimate_not_validated',
        PR_s=None,Ts_s=None,k=None,atrial_multiplier=None,A1_ml=None,
        CT_status='pending',CT_DL_ml=None,CT_DR_ml=None)

def compare_ct(results,traces):
    refdir=OLD/'ct_reference';refs=pd.read_csv(refdir/'scenario_references.csv');partial=pd.read_csv(refdir/'maximal_joint_decrease.csv')
    for row in results:
        subject='nix' if row['subject']=='nik' else 'georg'
        found=refs[(refs.subject_id==subject)&(refs.scenario_id==row['window'])&refs.whole_interval_within_one_RR]
        row['CT_status']='no_same_interval_in_single_CT_RR'
        if len(found)==1:add_ct(row,found.iloc[0],'same_RR_fraction_different_sessions_not_synchronous_validation')
        elif len(found)>1:row['CT_status']='multiple_CT_cycles_not_collapsed'
    for tr in traces:
        subject='nix' if tr['job']['subject']=='nik' else 'georg'
        for _,ct in partial[partial.subject_id==subject].iterrows():
            row=interval(tr,'CT_partial_RR'+str(int(ct.cycle_index)),ct.start_phase_fraction,ct.end_phase_fraction)
            row['A1_status']='not_applied_to_partial_CT_interval';add_ct(row,ct,'partial_CT_interval_different_sessions_not_full_SV')
            results.append(row)
    manifest=[]
    for name in ['phase_table.csv','maximal_joint_decrease.csv','scenario_references.csv','verification.json']:
        path=refdir/name
        if path.exists():manifest.append(dict(path=relative(path),sha256=sha(path),role='reference_only_after_electrical_freeze'))
    write(OUT/'ct_reference_sources.json',manifest)
    partial['LA_increase_mL']=partial.LA_end_mL-partial.LA_start_mL
    partial['RA_increase_mL']=partial.RA_end_mL-partial.RA_start_mL
    partial['LA_to_ventricular_decrease_ratio']=partial.LA_increase_mL/(partial.DL_mL+partial.DR_mL)
    partial['RA_to_ventricular_decrease_ratio']=partial.RA_increase_mL/(partial.DL_mL+partial.DR_mL)
    partial.to_csv(HERE/'ct_geometry_atrial_check.csv',index=False,encoding='utf-8-sig')

def add_ct(row,ct,status):
    row.update(CT_status=status,CT_cycle_index=int(ct.cycle_index),CT_RR_ms=ct.rr_interval_ms,
        CT_DL_ml=ct.DL_mL,CT_DR_ml=ct.DR_mL,CT_D_H_ml=ct.D_H_mL,CT_A_ml=ct.A_mL,CT_k=ct.k_CT,
        CT_both_ventricles_decrease=bool(ct.both_ventricles_decrease_between_endpoints))
    for a in ['A0','A1']:
        for chamber in ['DL','DR']:
            value=row.get(a+'_ml');reference=ct[chamber+'_mL']
            row[f'{a}_minus_CT_{chamber}_ml']=value-reference if value is not None else None
            row[f'{a}_error_CT_{chamber}_percent']=100*(value-reference)/abs(reference) if value is not None and reference else None

def plot(traces,results):
    folder=HERE/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.grid':True,'grid.alpha':.2})
    for sub in ['nik','georg']:
        ts=[t for t in traces if t['job']['subject']==sub and t['record']['size_mm']==140]
        if not ts:continue
        fig,ax=plt.subplots(3,1,figsize=(9,9),sharex=True)
        for t in ts:
            label=f"ρH={t['op']['rho_ohm_m'][3]:.3g} Ωm";x=t['x']
            ax[0].plot(x,1000*t['zt'],label=label)
            ax[1].plot(x,t['rho_time'][0]-t['op']['rho_ohm_m'][0],label=label+' soft')
            ax[1].plot(x,t['rho_time'][1]-t['op']['rho_ohm_m'][1],'--',label=label+' lung')
            ax[2].plot(x,t['volume']-t['op']['V0_ml'],label=label)
        v0=ts[0]['op']['V0_ml'];ax[2].axhspan(-.05*v0,.05*v0,color='gray',alpha=.2,label='tested ±5% V₀')
        for a in ax:a.axvspan(.1,.4,color='orange',alpha=.08);a.legend(fontsize=8)
        ax[0].set_ylabel('ΔZ TT, mΩ');ax[1].set_ylabel('Δρ, Ωm');ax[2].set_ylabel('V − V₀, mL');ax[2].set_xlabel('Fraction of candidate QRS–QRS')
        fig.suptitle(sub+' — conditional FEM, uncertain timing and baseline');fig.tight_layout();fig.savefig(folder/(sub+'_FEM_chain.png'),dpi=150);plt.close(fig)
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        for h in sorted(set(t['op']['rho_ohm_m'][3] for t in traces if t['job']['subject']==sub)):
            group=[t for t in traces if t['job']['subject']==sub and t['op']['rho_ohm_m'][3]==h]
            sizes=[t['record']['size_mm'] for t in group]
            ax[0].plot(sizes,[t['op']['Zb_model'] for t in group],'o-',label=f'FEM ρH={h:.3g}')
            ax[1].plot(sizes,[t['op']['Zt_model'] for t in group],'o-',label=f'FEM ρH={h:.3g}')
        ax[0].plot(sizes,[t['op']['Zb_measured'] for t in group],'ks--',label='measured')
        ax[1].plot(sizes,[t['op']['Zt_measured'] for t in group],'ks--',label='measured')
        for a,title in zip(ax,['Lateral','TT']):a.set(xlabel='Lateral size, mm',ylabel='Z, Ω',title=title);a.legend(fontsize=8)
        fig.suptitle(sub+' — absolute discrepancy preserved');fig.tight_layout();fig.savefig(folder/(sub+'_absolute_baseline.png'),dpi=150);plt.close(fig)

if __name__=='__main__':main()
