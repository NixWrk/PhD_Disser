"""Lung rho/delta-rho from each ordinary array paired with the 60-mm input."""
import argparse
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from compute import ROOT,PIPE,WORK,LOCAL,GROUPS,read,write,sha,clean,csvwrite,fem,flat,scalarfit,launch
OUT=LOCAL/'sequential_by_size'
METHODS=['sequential_flat_rho60_CT','sequential_flat_rho60_flat',
         'sequential_FEM_fat_fixed_rho60_CT','sequential_FEM_fat_merged_rho60_CT']


def setup(series,subject):
    planfile=PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}/plan.local.json'
    p=read(planfile);fem.WORK=planfile.parent.parent;op=fem.Operator(subject)
    checked=read(WORK/series/subject/'inverse_checked.local.json')
    h=next(r['h_mm'] for r in checked['results'] if r['method']=='full_flat')
    sizes=np.asarray(p['sizes_mm']);flat.WORK=WORK
    model=flat.Selected(flat.model(h),((sizes-50)//10).astype(int))
    i60=int(np.flatnonzero(sizes==60)[0]);rid=p['record_sources'][i60]['record_id']
    r60=next(r for r in read(WORK/'observed.local.json')['records'] if r['id']==rid)
    return planfile,p,op,model,r60,h


def prepare():
    previous=read(LOCAL/'checked.local.json')['results']
    for series,subject in GROUPS:
        planfile,p,op,model,r60,h=setup(series,subject)
        folder=OUT/series/subject;folder.mkdir(parents=True,exist_ok=True);(folder/'full').mkdir(exist_ok=True)
        y=np.asarray(p['measured_Z_ohm']);fixed=np.asarray(p['initial_rho_ohm_m']);rows=[];requests=[]
        for i,size in enumerate(p['sizes_mm']):
            if size<=60:continue
            for method in METHODS:
                conversion='flat' if method.endswith('_flat') else 'CT';soft=r60['rho_'+conversion]
                rr=fixed.copy();rr[0]=soft
                if 'fat_merged' in method:rr[4]=soft
                isfem='FEM' in method
                def evaluate(lung):
                    if not isfem:return model.evaluate([soft,lung])
                    r=rr.copy();r[1]=lung;return op(r)
                lung=scalarfit(evaluate,y,[i]);rho=np.array([soft,lung]) if not isfem else rr.copy();rho[1]=lung
                case_id=f'L{size}_{method}'
                if isfem and size==140:
                    r=next(r for r in previous if r['series']==series and r['subject']==subject and r['method']==method)
                    rho=np.array(r['rho']);j=r['reported_sizes_mm'].index(size)
                    write(folder/'full'/(case_id+'.local.json'),dict(id=case_id,rho_ohm_m=rho.tolist(),rows=[dict(size_mm=size,Z_ohm=r['Z_ohm'][j],J_logrho_ohm=r['full_J_logrho'][j])],
                        reused_full_result=str(LOCAL/'checked.local.json'),reused_full_sha256=sha(LOCAL/'checked.local.json')))
                z,J=evaluate(rho[1])
                rows.append(dict(id=case_id,method=method,size_mm=size,plan_index=i,rho=rho,
                    predicted_Z=float(z[i]),predicted_J=J[i],source_record_id=p['record_sources'][i]['record_id'],
                    rho60_source_id=r60['id'],rho60_conversion=conversion,h_mm=h,
                    full_folder='full',iteration=0))
                if isfem and size!=140:requests.append(dict(id=case_id,rho_ohm_m=rho.tolist(),indices=[i+1]))
        write(folder/'candidates.local.json',clean(dict(series=series,subject=subject,rows=rows,
            sources=[dict(path=str(f),sha256=sha(f)) for f in [planfile,WORK/'observed.local.json',LOCAL/'checked.local.json']],
            producer_sha256=sha(__file__),windows_changed=False,one_larger_array_per_fit=True)))
        write(folder/'job.local.json',dict(root=str(ROOT),series=series,work=str(folder/'full'),source_plan=str(planfile),source_plan_sha256=sha(planfile),requests=requests))
        print('PREPARED BY SIZE',series,subject,len(rows),'candidates',len(requests),'new full states',flush=True)


def run_jobs(refine=False):
    filename='refine_job.local.json' if refine else 'job.local.json'
    jobs=[OUT/s/u/filename for s,u in GROUPS]
    jobs=[p for p in jobs if p.exists() and read(p)['requests']]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda p:launch('trkg4_requested_tissue_checks',p),jobs))


def finish(refine=False):
    results=[];waves=[];full=[];pending=0
    for series,subject in GROUPS:
        planfile,p,op,model,r60,h=setup(series,subject);folder=OUT/series/subject
        candidate=folder/'candidates.local.json';data=read(candidate);newrequests=[]
        measured=np.asarray(p['measured_Z_ohm']);pulse=np.asarray(p['median_pulse_ohm']);i60=p['sizes_mm'].index(60)
        for row in data['rows']:
            i=row['plan_index'];rho=np.array(row['rho']);isfem='FEM' in row['method']
            if isfem:
                response=folder/row['full_folder']/(row['id']+'.local.json');d=read(response)
                assert np.allclose(rho,d['rho_ohm_m'],rtol=0,atol=1e-12)
                response_row=d['rows'][0] if isinstance(d['rows'],list) else d['rows']
                z=response_row['Z_ohm'];J=np.array(response_row['J_logrho_ohm'])
                source=dict(path=str(response),sha256=sha(response))
            else:
                zz,jj=model.evaluate(rho);z=float(zz[i]);J=jj[i];source=None
            residual=float(z-measured[i]);gradient=float(J[1]*residual)
            boundary=rho[1]<=.100001 or rho[1]>=99.999
            pg=gradient
            if rho[1]<=.100001 and pg>0:pg=0.
            if rho[1]>=99.999 and pg<0:pg=0.
            scaled=abs(pg)/max(abs(J[1])*abs(residual),1.)
            if isfem and scaled>=.003 and refine:
                assert row['iteration']<3,('refinement failed',series,subject,row['id'],scaled)
                change=np.clip(-residual/J[1],-.2,.2)
                newrho=rho.copy();newrho[1]=np.clip(rho[1]*np.exp(change),.1,100.)
                row.setdefault('refinements',[]).append(dict(previous_rho=rho.tolist(),residual_ohm=residual,scaled_gradient=scaled,source=source))
                row.update(rho=newrho.tolist(),iteration=row['iteration']+1,full_folder=f'full_refined_{row["iteration"]+1}')
                # All failed points within one pass share the same iteration.
                newrequests.append(dict(id=row['id'],rho_ohm_m=newrho.tolist(),indices=[i+1]))
                pending+=1;continue
            D=J/rho;conv=row['rho60_conversion'];ds=D[0]+(D[4] if 'fat_merged' in row['method'] else 0)
            sw=pulse[i60]*r60[conv+'_factor'];lw=(pulse[i]-ds*sw)/D[1]
            low=float(rho[1]+np.min(lw));high=float(rho[1]+np.max(lw))
            status=[]
            if boundary:status.append('technical_boundary_no_internal_solution')
            if abs(residual)>.001:status.append('nonzero_single_record_residual')
            if scaled>=.003:status.append('full_stationarity_failed')
            if low<.1 or high>100:status.append('pulse_outside_technical_interval')
            if not 3.7<=rho[1]<=21.7:status.append('outside_RFBR2021_reference_envelope')
            result=dict(series=series,subject=subject,method=row['method'],size_mm=row['size_mm'],
                source_record_id=row['source_record_id'],rho60_source_id=r60['id'],rho60_conversion=conv,
                rho_soft_from60_ohm_m=float(rho[0]),delta_soft_p2p_ohm_m=float(np.ptp(sw)),
                rho_lung_ohm_m=float(rho[1]),delta_lung_p2p_ohm_m=float(np.ptp(lw)),
                delta_lung_min_ohm_m=float(np.min(lw)),delta_lung_max_ohm_m=float(np.max(lw)),
                lung_rho_phase_min_ohm_m=low,lung_rho_phase_max_ohm_m=high,
                measured_Z_ohm=float(measured[i]),predicted_Z_ohm=float(z),residual_ohm=residual,
                sensitivity_to_lung_per_m=float(D[1]),sensitivity_to_first_per_m=float(ds),
                soft_error_to_lung_gain=float(-ds/D[1]),
                boundary=bool(boundary),scaled_projected_gradient=scaled,refinement_iterations=row['iteration'],
                reference_RFBR_lower=3.7,reference_RFBR_inspiration=11.2,reference_RFBR_upper=21.7,
                in_RFBR_baseline_envelope=bool(3.7<=rho[1]<=21.7),
                status=';'.join(status) or 'conditional_unvalidated_tissue_estimate')
            results.append(result);full.append(dict(**result,rho_all=rho,lung_curve=lw,soft_curve=sw,full_source=source))
            for k,phase in enumerate(p['phase_rr']):waves.append(dict(series=series,subject=subject,method=row['method'],size_mm=row['size_mm'],
                phase_RR=phase,delta_lung_ohm_m=lw[k],delta_soft_ohm_m=sw[k]))
        if newrequests:
            iteration=max(r['iteration'] for r in data['rows'])
            write(candidate,clean(data))
            write(folder/'refine_job.local.json',dict(root=str(ROOT),series=series,work=str(folder/f'full_refined_{iteration}'),
                source_plan=str(planfile),source_plan_sha256=sha(planfile),requests=newrequests))
        else:
            write(folder/'refine_job.local.json',dict(requests=[]))
    if pending:
        print('FULL SCALAR REFINEMENT REQUIRED',pending,flush=True);return pending
    assert len(results)==84
    csvwrite(HERE/'lung_from60_by_size.csv',results);csvwrite(HERE/'lung_from60_waveforms.csv',waves)
    write(OUT/'checked.local.json',clean(dict(results=full,producer_sha256=sha(__file__),original_windows_changed=False,
        all_cases_full_baseline_stationary=all(r['scaled_projected_gradient']<.003 for r in results),
        independent_physiological_validation=False,new_full_pulse_extrema_checks=False)))
    print('BY SIZE COMPLETE',len(results),'cases; boundaries',sum(r['boundary'] for r in results),
        'RFBR envelope',sum(r['in_RFBR_baseline_envelope'] and not r['boundary'] for r in results),flush=True)
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','finish','refine']);a=parser.parse_args()
    with threadpool_limits(1):
        if a.action=='prepare':prepare()
        elif a.action=='launch':run_jobs()
        elif a.action=='finish':finish()
        else:
            for iteration in range(4):
                if not finish(refine=True):break
                run_jobs(refine=True)
            else:raise RuntimeError('Full scalar correction did not converge')
