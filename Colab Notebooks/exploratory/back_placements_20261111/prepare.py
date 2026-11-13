"""Freeze two posterior placement scenarios on each participant's own CT model."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.io import loadmat

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PIPE=ROOT/'MATLAB_TRKG4_real_subjects'
WORK=PIPE/'output/exploratory/back_placements_20261111'
PREVIOUS=PIPE/'output/exploratory/flat_ct_comparison_20261111'
SIZES=list(range(50,141,10))
MATERIALS=['soft_background','lung','bone','heart','fat']


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.writing')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def prepare(subject):
    oldfile=PIPE/f'output/exploratory/bmstu_inverse_20261111/{subject}/plan.local.json'
    old=read(oldfile);g=read(old['geometry_path']);config=read(g['parent_configuration_path'])
    candidatefile=PREVIOUS/subject/'geometry.local.json';candidates=read(candidatefile)
    for source in candidates['sources']:
        if sha(source['path'])!=source['sha256']:raise ValueError('Geometry source changed')
    if sha(g['mesh_path'])!=old['mesh_sha256']:raise ValueError('Mesh identity changed')
    m=loadmat(g['mesh_path'],variable_names=['nodes_mm','boundary'])
    surface=trimesh.Trimesh(m['nodes_mm'],m['boundary']-1,process=False)
    contacts=[];traces={}
    for side in ('right','left'):
        previous=candidates['placements']['back_'+side]
        xyz=np.asarray(previous['trace_lps_mm'])
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))];arc-=arc[len(arc)//2]
        if arc[0]>-70 or arc[-1]<70:raise ValueError('Trace does not cover the longest assembly')
        traces[side]=dict(xyz_lps_mm=xyz.tolist(),arc_offset_mm=arc.tolist(),
            original_target_x_mm=previous['target_x_mm'],original_target_z_mm=previous['target_center_z_mm'],
            previous_candidate_rule=previous['candidate_rule'])
        for size in SIZES:
            offsets=np.asarray([-size/2,-size/4,size/4,size/2])
            native=np.column_stack([np.interp(offsets,arc,xyz[:,axis]) for axis in range(3)])
            projected,distance,face=surface.nearest.on_surface(native)
            contacts.append(dict(id=f'{side}_L{size}',side=side,size_mm=size,
                centres_lps_mm=projected.tolist(),native_centres_lps_mm=native.tolist(),
                arc_offsets_mm=offsets.tolist(),projection_mm=distance.tolist(),
                roles=['I+','U+','U-','I-']))
    syntheticfile=Path(old['work'])/'synthetic.local.json'
    syn=read(syntheticfile);scenarios=[s for s in syn['scenarios'] if not s['coarse'] and
        s['name'] in ['base','pulse_plus','pulse_minus','fat_plus25pct']]
    assert len(scenarios)==4
    registryfile=PIPE/'configs/tissue_literature_v2.json';registry=read(registryfile)
    assert old['registry_sha256']==sha(registryfile)
    sources=[oldfile,Path(old['geometry_path']),Path(g['parent_configuration_path']),candidatefile,
             syntheticfile,registryfile,Path(old['shared_file'])]
    folder=WORK/subject;folder.mkdir(parents=True,exist_ok=True)
    plan=dict(subject=subject,root=str(ROOT),work=str(folder),
        status='exploratory_hypothesis_not_validated',mesh_path=g['mesh_path'],mesh_sha256=g['mesh_sha256'],
        native_body=g['native_body'],native_body_sha256=g['native_body_sha256'],
        configuration_path=g['parent_configuration_path'],shared_file=old['shared_file'],
        shared_sha256=sha(old['shared_file']),contacts=contacts,traces=traces,
        nominal_diameter_mm=5.,nominal_area_mm2=g['nominal_area_mm2'],z_contact_ohm_m2=g['z_contact_ohm_m2'],
        contact_area_relative_error_max=.1,contact_centroid_error_mm_max=.75,contact_extent_mm_max=3.5,
        frequency_hz=50000,material_order=MATERIALS,
        material_mapping=['soft_remaining','single_lung','bone','fixed_heart_electrical_region','fat'],
        registry_id=registry['registry_id'],registry_sha256=sha(registryfile),
        profile_id=registry['screening_profiles']['50000']['id'],
        parameter_rationale='matched_previous_known_truth_synthetic_scenarios_not_physiological_nominals',
        scenarios=[dict(name=s['name'],rho_ohm_m=s['truth_rho_ohm_m']) for s in scenarios],
        sources=[dict(path=str(f),sha256=sha(f)) for f in sources],
        canonical_kernel_sha256=sha(PIPE/'src/trkg4_lateral_cem_response.m'),
        distance_definition='arc_on_frozen_native_CT_trace_then_projection_to_FEM_surface',
        physically_present_contacts='four_contacts_of_one_array_per_forward_case',
        each_size_is_a_separate_electrode_configuration=True,
        global_mesh_convergence_proven=False,physiological_validation=False,
        actual_installation_accuracy_in_scope=False,
        georg_strict_contract_passed=False if subject=='georg' else None)
    target=folder/'plan.local.json'
    if target.exists():raise FileExistsError(target)
    write(target,plan)
    print(subject,'prepared',len(contacts),'arrays; max projection mm',max(max(c['projection_mm']) for c in contacts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',choices=['nik','georg'],required=True)
    prepare(p.parse_args().subject)
