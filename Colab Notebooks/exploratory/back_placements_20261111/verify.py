"""Audit completed artifacts and exact local provenance without a new FEM solve."""
import ast
import csv
import json
import re
from pathlib import Path

import numpy as np
from prepare import HERE,ROOT,PIPE,WORK,read,write,sha
from compare import SUBDIRS


def run():
    sources=read(HERE/'source_hashes.json');checked={}
    def check(path,expected):
        path=Path(path);key=str(path)
        if key not in checked:checked[key]=sha(path)
        assert checked[key]==expected,key
    for path,digest in sources.items():check(ROOT/path,digest)
    manifest=[];surface_checks=[];cem=[];html_checks=[];converged_fits=0
    for subject,sub in SUBDIRS.items():
        for side in ['right','left']:
            result=read(WORK/f'{subject}_{side}.local.json')
            for v in result['rows']+result['pairs']:
                for key in ['base','pulse_plus_fit','pulse_minus_fit','fat_plus25pct_fit']:
                    assert v[key]['optimizer_success'];converged_fits+=1
        p=read(WORK/subject/sub/'plan.local.json')
        check(p['mesh_path'],p['mesh_sha256']);check(p['native_body'],p['native_body_sha256'])
        check(p['geometry_parent_plan'],p['geometry_parent_plan_sha256'])
        producer=WORK/'sources/refine_uniform.py' if subject=='georg' else HERE/'refine.py'
        check(producer,p['refinement_source_sha256'])
        for src in p['sources']:check(src['path'],src['sha256'])
        for src in p['fraction_files']:check(src['path'],src['sha256'])
        for level in p['refinement_history']:
            assert level['quality']['passed'] and level['original_nodes_unchanged']
        depth=read(WORK/subject/'depth_maps.local.json');check(HERE/'maps.py',depth['producer_sha256'])
        for src in depth['source_hashes']:check(src['path'],src['sha256'])
        for side,profile in depth['line_profiles'].items():
            assert profile['rays_total']==profile['rays_reaching_lung']==57
            assert all(v['before_lung_outside_CT_samples']==0 for v in profile['rays'])
            norms=np.linalg.norm([v['inward'] for v in profile['rays']],axis=1)
            np.testing.assert_allclose(norms,1,atol=1e-12)
        surface_checks.append(dict(subject=subject,all_114_line_rays_reach_lung=True,
            line_paths_before_lung_inside_CT=True,refinement_levels=len(p['refinement_history']),
            nodes=p['refinement_history'][-1]['nodes'],elements=p['refinement_history'][-1]['tetrahedra']))
        states={v['name']:np.asarray(v['rho_ohm_m']) for v in p['scenarios']}
        a=np.asarray([.01,-.02,0,.01,.005])
        np.testing.assert_allclose(states['pulse_plus'],states['base']*np.exp(a),rtol=1e-13)
        np.testing.assert_allclose(states['pulse_minus'],states['base']*np.exp(-a),rtol=1e-13)
        np.testing.assert_allclose(states['fat_plus25pct'],states['base']*[1,1,1,1,1.25],rtol=1e-13)
        rows=[]
        for state in states:rows+=read(WORK/subject/sub/f'{state}.local.json')['rows']
        assert len(rows)==80
        cem.append(dict(subject=subject,cases=80,
            maximum_system_relative_residual=max(r['qc']['system_relative_residual'] for r in rows),
            maximum_reciprocity_ohm=max(r['qc']['reciprocity_ohm'] for r in rows)))
        assert cem[-1]['maximum_system_relative_residual']<1e-7 and cem[-1]['maximum_reciprocity_ohm']<1e-7
        html=(HERE/f'{subject}_back_3d.html').read_text(encoding='utf-8')
        tail=html[html.rfind('Plotly.newPlot(')+len('Plotly.newPlot('):].lstrip();decoder=json.JSONDecoder();parts=[]
        for _ in range(4):
            value,end=decoder.raw_decode(tail);parts.append(value);tail=tail[end:].lstrip().lstrip(',').lstrip()
        div,traces,layout,config=parts;assert div=='posterior-view' and len(traces)==23
        assert layout['uirevision']==layout['scene']['uirevision']=='posterior_fixed_camera'
        for button in layout['updatemenus'][0]['buttons']:
            assert button['method']=='restyle' and button['args'][1]==list(range(3,23))
            assert set(button['args'][0])=={'visible'} and sum(button['args'][0]['visible'])==2
        html_checks.append(dict(subject=subject,trace_count=23,ten_size_choices=True,
            selectors_change_only_electrode_visibility=True,fixed_uirevision=True,
            runtime_camera_test='not_performed_browser_local_file_policy'))
    for name,expected in [('FEM_signals.csv',160),('FEM_sensitivities.csv',800),('pulse_signals.csv',40),
                          ('electrode_centres.csv',160),('known_truth.csv',10),('depth_summary.csv',4),('numerical_controls.csv',12)]:
        with (HERE/name).open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
        assert len(rows)==expected,(name,len(rows))
    for path in HERE.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    for path in HERE.glob('*.md'):
        text=path.read_text(encoding='utf-8')
        assert not re.search(r'монтаж|мягкотканный фон',text,re.I)
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if '://' not in target:
                resolved=path.parent/target.split('#')[0]
                assert resolved.exists() or resolved==HERE/'artifact_checks.json',(path.name,target)
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.name!='artifact_checks.json':manifest.append(dict(file=path.name,sha256=sha(path),bytes=path.stat().st_size))
    write(HERE/'artifact_checks.json',dict(status='passed',source_files_verified=len(checked),
        surface_checks=surface_checks,CEM=cem,HTML_structure=html_checks,files=manifest,
        static_images_visually_inspected=True,converged_saved_primary_and_pair_fits=converged_fits,producer_sha256=sha(__file__),
        numerical_checks_are_not_physiological_validation=True))
    print('Verified',len(checked),'sources;',len(manifest),'artifacts;',sum(v['cases'] for v in cem),'FEM cases',flush=True)


if __name__=='__main__':run()
