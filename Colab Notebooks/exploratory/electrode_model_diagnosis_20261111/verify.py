"""Check provenance, coverage and numerical diagnostics of this study only."""
import csv
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote
import numpy as np
from PIL import Image
from common import HERE, ROOT, PIPE, WORK, BACK, BACK_SUBDIR, read, write, sha

HASHES={}
QC={}


def checked(path, expected=None):
    path=Path(path).resolve()
    if path not in HASHES:HASHES[path]=sha(path)
    if expected is not None:assert HASHES[path]==expected, str(path)
    return HASHES[path]


def source_list(rows):
    for source in rows:checked(source['path'],source['sha256'])


def qc(value):
    if isinstance(value,dict):
        for key,v in value.items():
            if key in ['system_relative_residual','reciprocity_ohm','homogeneous_identity_error_ohm','homogeneous_scaling_identity_error_ohm']:
                assert np.isfinite(v) and abs(v)<1e-7,(key,v)
                QC[key]=max(QC.get(key,0.),abs(v))
            else:qc(v)
    elif isinstance(value,list):
        for v in value:qc(v)


def table(name):
    return list(csv.DictReader((HERE/name).open(encoding='utf-8',newline='')))


def run():
    observed=read(WORK/'observed.local.json');source_list(observed['sources']);checked(HERE/'observed.py',observed['producer_sha256'])
    records=observed['records'];assert len(records)==37
    assert len({(r['series'],r['subject'],r['id']) for r in records})==37
    assert sum(r['rho_CT'] is not None for r in records)==30
    assert sum(r['rho_flat'] is not None for r in records)==37
    assert sum(bool(r['n_cycles']) for r in records)==35
    for r in records:
        if r['series']=='scorpion':
            expected=400 if r['id'].startswith(('SCV2-G-005','SCV2-G-006')) else 1000
            assert r['fs_hz']==expected
        if r['id'].startswith('SCV2-G-006'):assert r['n_cycles']==9
        if r['id'].startswith('SCV2-G-011'):assert r['n_cycles']==0 and r['pulse_flat'] is None and r['pulse_CT'] is None
        if r['series']=='bmstu' and r['subject']=='nik':assert r['size_mm']!=100
        if r['n_cycles']:
            wave=np.asarray(r['waves']);assert wave.shape==(r['n_cycles'],len(r['phase_rr']))
            np.testing.assert_allclose(np.ptp(wave,axis=1),r['amplitudes_Z'],rtol=1e-12,atol=1e-12)
    # Recheck the actual sources and annotation files of the unchanged primary packs.
    for name in ['bmstu_pulse_20261107','scorpion_pulse_20261108']:
        pack=read(PIPE/'output/exploratory'/name/'inputs/pulse.local.json')
        rr=[r for subject in pack['subjects'] for r in subject['records']] if 'subjects' in pack else pack['records']
        for r in rr:
            if r.get('subject_alias') not in ['nik','georg']:continue
            for stem in ['source','ecg','breathing']:
                if stem+'_path' in r and stem+'_sha256' in r:checked(r[stem+'_path'],r[stem+'_sha256'])

    provenance=[]
    for subject in ['nik','georg']:
        planfile=BACK/subject/BACK_SUBDIR[subject]/'plan.local.json';p=read(planfile)
        configfile=Path(p['configuration_path']);cfg=read(configfile)
        passport=configfile.parent/'materials/preparation.local.json';prep=read(passport)
        old_hashes={Path(k).resolve():v for k,v in prep['sources'].items()}
        files=[Path(cfg['inputs']['ct']),*[Path(v) for v in cfg['inputs']['masks'].values()]]
        for file in files:checked(file,old_hashes[file.resolve()])
        checked(p['native_body'],p['native_body_sha256']);checked(configfile);checked(passport)
        planes=read(WORK/f'{subject}_planes.local.json');source_list(planes['source_hashes'])
        checked(HERE/'planes.py',planes['producer_sha256'])
        for side in ['right','left']:
            a=np.load(WORK/f'{subject}_{side}_plane.npz');assert len(a['h_plane_mm'])==281
            assert np.isfinite(a['h_plane_mm']).all() and np.max(abs(a['inward_lps'][:,0]))==0
            np.testing.assert_allclose(np.linalg.norm(a['inward_lps'],axis=1),1.,atol=1e-12)
            for size,stats in planes['placements'][side]['h_by_size'].items():
                use=abs(a['arc_offset_mm'])<=int(size)/2
                assert stats['reaching_lung']==stats['points']==int(use.sum())
                assert float(np.median(a['h_plane_mm'][use]))==stats['median_mm']
        provenance.append(dict(subject=subject,configuration=str(configfile),configuration_sha256=checked(configfile),
            preparation_passport=str(passport),passport_sha256=checked(passport),
            inputs=[dict(path=str(file),sha256=checked(file),matches_previous_passport=True) for file in files],
            mask_provenance=cfg['inputs']['mask_provenance'],ct_provenance=cfg['inputs']['ct_provenance']))
        folder=WORK/subject/'uniform';jobfile=folder/'job.local.json';job=read(jobfile)
        checked(job['plan_file'],job['plan_sha256'])
        for scenario in job['scenarios']:
            output=folder/(scenario['name']+'.local.json')
            d=read(output);checked(jobfile,d['job_sha256']);checked(PIPE/'src/trkg4_back_uniform_flux.m',d['producer_sha256'])
            assert len(d['rows'])==20;qc(d)
        comparison=read(WORK/f'{subject}_uniform_comparison.local.json')
        checked(WORK/f'{subject}_planes.local.json',comparison['plane_sha256']);checked(HERE/'compare_uniform.py',comparison['producer_sha256'])
        assert len(comparison['results'])==24
        for r in comparison['results']:source_list(r['sources'])
    write(WORK/'plane_input_provenance.local.json',dict(subjects=provenance,producer_sha256=sha(__file__)))

    phantom_states=0;mesh_controls=[]
    for foldername in ['phantom_R400_s1','phantom_R800_s1','phantom_R400_s0.7']:
        folder=WORK/foldername;meshqc=read(folder/'mesh_qc.local.json')
        checked(folder/'mesh.mat',meshqc['mesh_sha256'])
        assert meshqc['minimum_mean_ratio']>=.01 and meshqc['maximum_edge_condition']<=10000
        jobs=read(folder/'jobs.local.json')['jobs'];assert len(jobs)==12
        for planfile in map(Path,jobs):
            plan=read(planfile);checked(plan['source_plane'],plan['source_sha256']);checked(plan['mesh'],plan['mesh_sha256'])
            for fat in [0,1]:
                for phase in [-1,0,1]:
                    d=read(planfile.parent/f'fat{fat}_phase{phase}.local.json');checked(planfile,d['plan_sha256'])
                    checked(PIPE/'src/trkg4_layer_phantom.m',d['producer_sha256']);qc(d);phantom_states+=1
        comparison=read(folder/'comparison.local.json');assert len(comparison['results'])==24
        checked(HERE/'compare_phantom.py',comparison['producer_sha256'])
        for r in comparison['results']:source_list(r['sources'])
        mesh_controls.append(dict(mesh=foldername,**meshqc))
    assert phantom_states==216
    sensitivity=read(WORK/'sensitivity_sources.local.json');source_list(sensitivity['sources']);checked(HERE/'sensitivities.py',sensitivity['producer_sha256'])
    assert len(table('sensitivity_all_placements.csv'))==350
    assert read(WORK/'nik_lateral100/contact_qc.local.json')['passed']

    results=[];direct=[];inverse_sources=[]
    for series in ['bmstu','scorpion']:
        for subject in ['nik','georg']:
            path=WORK/series/subject/'inverse_checked.local.json';d=read(path)
            assert not d['missing_baselines'] and d['pending_pulse_checks']==0 and len(d['results'])==10
            checked(HERE/'finalize_inverse.py',d['producer_sha256']);checked(WORK/'observed.local.json',d['current_observed_sha256'])
            assert d['input_revision_does_not_change_fitted_records']
            for r in d['results']:
                assert r['full_baseline_local_stationarity_passed'] and not r['tissue_estimate_validated']
                assert min(r['rho'])>=.1-1e-10 and max(r['rho'])<=100+1e-9
                for key in ['full_baseline_source','refinement_source']:
                    if key in r:source_list([r[key]]);inverse_sources.append(r[key]['path'])
                for check in r['exact_pulse_checks']:
                    if check['checked']:
                        direct.append(check)
                        if 'sources' in check:source_list(check['sources']);inverse_sources += [s['path'] for s in check['sources']]
                    else:assert check['reason']=='phase_parameters_outside_0.1_100_ohm_m'
            results+=d['results']
    for path in set(inverse_sources):qc(read(path))
    refinement=read(WORK/'bmstu/georg/candidate_refinement.local.json');assert refinement['accepted']
    for row in refinement['history']:checked(row['answer'],row['answer_sha256']);qc(read(row['answer']))
    for filename,producer in [('inverse_export.local.json','export_inverse.py'),('diagnostic_summary.local.json','diagnostic_summary.py'),('cross_timebase.local.json','cross_timebase.py')]:
        d=read(WORK/filename);source_list(d['sources']);checked(HERE/producer,d['producer_sha256'])
    assert len(table('inverse_method_comparison.csv'))==40 and len(table('tissue_estimates_and_pulses.csv'))==164
    assert len(table('layer_numerical_controls.csv'))==12 and len(table('model_transfer_coefficients.csv'))==912
    exit_files=list(WORK.rglob('exit.local.json'))
    for path in exit_files:assert read(path)['exit_code']==0

    images=[]
    for path in sorted(HERE.glob('*.png')):
        with Image.open(path) as im:
            images.append(dict(name=path.name,width=im.width,height=im.height));im.verify()
    for path in HERE.glob('*.py'):compile(path.read_text(encoding='utf-8'),str(path),'exec')
    for path in [HERE/'README.md',HERE/'METHODS.md']:
        if path.exists():
            for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
                if not target.startswith(('http:','https:','#')):assert (path.parent/unquote(target.split('#')[0].strip('<>'))).exists(),(path,target)
    numerical=table('layer_numerical_controls.csv')
    outcome=dict(scope='numerical_checks_and_provenance_only',passed=True,
        independent_physiological_validation=False,global_individual_mesh_convergence_proven=False,
        observed_records=len(records),observed_ensembles=35,CT_apparent_records=30,flat_apparent_records=37,
        observed_by_series_subject={f'{a}/{b}':n for (a,b),n in Counter((r['series'],r['subject']) for r in records).items()},
        phantom_states=phantom_states,uniform_flux_states=20,sensitivity_coefficients=350,
        inverse_cases=len(results),stationarity_passed=sum(r['full_baseline_local_stationarity_passed'] for r in results),
        baseline_at_boundary=sum(bool(r['bound_parameters']) for r in results),
        pulse_curves_within_technical_bounds=sum(r['pulse_curve_within_technical_bounds'] for r in results),
        rank_deficient_cases=sum(r['sensitivity_numerical_rank']<r['free_parameter_count'] for r in results),
        direct_phase_contrast_checks=len(direct),max_direct_relative_linearization_error=max(c['relative_linearization_error'] for c in direct),
        max_matched_flat_relative_Z_error=max(float(r['matched_constant_max_relative_Z_error']) for r in numerical),
        max_material_quadrature_relative_Z_error=max(float(r['max_material_quadrature_relative_Z_error']) for r in numerical),
        full_FEM_numerical_QC_maxima=QC,exit_manifests_checked=len(exit_files),images=images,
        visual_review='All figure families inspected; long Scorpion titles wrapped and cross-cycle ensembles added.',
        browser_interactive_scene_checked=False,producer_sha256=sha(__file__))
    write(HERE/'verification.json',outcome)
    public=[];local=[]
    for path,digest in sorted(HASHES.items(),key=lambda item:str(item[0])):
        local.append(dict(path=str(path),sha256=digest))
        try:label=path.relative_to(ROOT).as_posix()
        except ValueError:label='external_input/'+path.name
        public.append(dict(path=label,sha256=digest))
    write(WORK/'verified_sources.local.json',dict(files=local))
    write(HERE/'source_hashes.json',dict(files=public))
    artifacts=[dict(path=path.name,bytes=path.stat().st_size,sha256=sha(path)) for path in sorted(HERE.iterdir())
               if path.is_file() and path.name!='artifact_manifest.json']
    write(HERE/'artifact_manifest.json',dict(files=artifacts))
    print('verified',len(HASHES),'sources;',len(results),'inverse cases;',len(direct),'direct pulse contrasts;',len(images),'figures',flush=True)


if __name__=='__main__':run()
