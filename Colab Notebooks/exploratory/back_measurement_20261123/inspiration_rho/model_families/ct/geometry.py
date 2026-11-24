"""Right-posterior CT geometry for analytical models; no FEM or segmentation run.

Run python -B geometry.py [--check]. Public output geometry.csv is unique by
(participant,size_mm,variant); all lengths mm, volumes mL, fractions 0..1.
Primary ap_w10_volume; complete alternatives ap_w5_volume, ap_w15_volume,
ap_w10_column_mean. One static CT per participant applies to BOTH postures.

ROI reproduces ct_composition.py: native outer contacts at +/-L/2 surface
arc define inclusive Z endpoints; voxel centres X within +/-5/10/15 mm of
the fixed right trace. AP columns travel along negative LPS Y. Skin is the
posterior face of the first body voxel, lung entry the posterior face of
the first lung voxel. h_mm=MEAN skin-to-entry distance over usable columns.
Reject absent body/lung, posterior CT-edge skin, D>200 mm, or a first lung
chord censored by the anterior CT edge. No smoothing or partial-volume rule.
Columns and voxel indices are saved privately. Voxel-centre endpoint selection
can make the represented footprint differ from the requested physical span.

The original material priority is lung>bone>heart>fat>residual nonfat soft.
f_fat denominator is ONLY fat+residual nonfat soft; bone/heart/gaps excluded.
Volume variants: h_fat/h_soft are tissue volumes divided by the SAME usable
projected footprint; f_fat=h_fat/(h_fat+h_soft). Column-mean variant: average
each column's fat/(fat+soft) with equal column weights, then distribute the
unchanged mean fat+soft thickness using that fraction. Original volume-based
thicknesses remain separately available. Thus this alternative is a declared
geometric reduction, not a different segmentation.

2-layer input uses physical h_mm, INCLUDING bone, heart and possible gaps.
3-layer fat->soft->lung uses h_fat_mm,h_soft_mm and explicitly DROPS the
reported bone/heart/gap thickness. layers.py must not silently restore it.
closure_discrepancy_mm=h_mm-h_fat_mm-h_soft_mm; the separate exact accounting
identity includes h_bone_mm,h_heart_mm,h_missing_mm. Soft is a residual mask,
NOT pure muscle. CT run-order statistics audit the artificial rearrangement;
these equivalent thicknesses are not measured continuous planar layers.

lung_h_mm = MEAN FIRST CONTINUOUS lung chord in the SAME columns. No bridging
of gaps. Also report total lung occupancy, first-to-last span, internal gaps,
repeat-entry fraction and CT censor counts. Subsequent lung after a gap makes
the analytical wall->finite lung->wall sequence a hypothesis, not actual CT
order. The last analytical material is semi-infinite; actual anterior-wall
thickness is only a separate geometric diagnostic. One electrical lung is
retained; no left/right electrical compartments are introduced.

Old local-normal depth: recompute unchanged geometry.profiles on the exact
2.5-mm arc trace, 10-mm normal neighbourhood and .5-mm depth sampling; compare
to posterior_depth.csv. It is a distinct median-ray definition, not primary h.
Existing depth_maps.npz has skin and FIRST-entry depth only, no deep exit;
finite lung thickness is computed directly from the full CT masks here.

Bounds/min/quartiles/max and width alternatives are descriptive sensitivity
inputs, NOT confidence intervals. Binary-mask voxels do not resolve partial
volumes; masks lack independent/manual validation. Existing skeletal_muscle
files are inventoried, never generated. The FEM's five parts use residual
soft+lung+bone+heart+fat; assigning the Muscle conductivity proxy is not a
muscle segmentation. No field, fitted rho or signal selects any geometry.

Only CT/masks and NATIVE contacts determine h/f/chords. Source plans locate
the CT and original native posterior trace (fixed X; surface arc offsets
[-L/2,-L/4,L/4,L/2]); no projected FEM contact coordinates or tetrahedral
mesh are read or hashed. The 200-mm native trace is the saved extension of
the same CT posterior line; its 140-mm native contacts must equal the small
plan's. Native body STL is used only to reproduce the old local-normal h.
The property registry is read directly, independently of any FEM result;
its q is metadata for a mixing scenario and does not enter the CT geometry.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode=True
import numpy as np
import nibabel as nib
import trimesh

HERE=Path(__file__).resolve().parent
INSP=HERE.parents[1]
STUDY=INSP.parent
ROOT=STUDY.parents[2]
WORK=ROOT/'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/model_families/ct'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
comp=module('ct_comp_dependency',INSP/'ct_composition.py');core=comp.core;tf=comp.tf
profile=module('ct_normal_dependency',STUDY.parent/'flat_ct_comparison_20261111/geometry.py')


def readcsv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def summary(values,prefix):
    v=np.asarray(values,float)
    return {prefix+k:float(x) for k,x in zip(('_min','_q25','_median','_q75','_max'),np.quantile(v,[0,.25,.5,.75,1]))}


def column_data(labels,body,dy):
    """Independent column inventory; all indices refer to posterior-first Y."""
    rows=[];indices=[];failed=dict(no_body=0,no_lung=0,skin_CT_edge=0,wall_over200=0,first_lung_CT_censored=0)
    for ix in range(labels.shape[0]):
        for iz in range(labels.shape[2]):
            bb=np.flatnonzero(body[ix,:,iz]);ll=np.flatnonzero(labels[ix,:,iz]==1)
            if not len(bb):failed['no_body']+=1;continue
            if not len(ll):failed['no_lung']+=1;continue
            skin,entry=int(bb[0]),int(ll[0])
            if skin==0:failed['skin_CT_edge']+=1;continue
            assert entry>skin
            if (entry-skin)*dy>200:failed['wall_over200']+=1;continue
            run_end=entry
            while run_end<labels.shape[1] and labels[ix,run_end,iz]==1:run_end+=1
            if run_end==labels.shape[1]:failed['first_lung_CT_censored']+=1;continue
            wall=labels[ix,skin:entry,iz].astype(int).copy();wall[~body[ix,skin:entry,iz]]=-1
            counts=np.array([np.sum(wall==k) for k in (0,4,2,3,-1)],int)
            assert counts.sum()==entry-skin
            runs=wall[np.r_[True,np.diff(wall)!=0]]
            fs=wall[(wall==0)|(wall==4)];ff=int(np.sum(fs==4));ss=int(np.sum(fs==0))
            assert ff+ss>0
            firstsoft=np.flatnonzero(fs==0);fat_after_soft=bool(len(firstsoft) and np.any(fs[firstsoft[0]:]==4))
            num_lung_runs=1+int(np.sum(np.diff(ll)>1))
            span=int(ll[-1]-ll[0]+1);occupied=len(ll)
            rows.append([*(counts*dy),(entry-skin)*dy,(run_end-entry)*dy,span*dy,occupied*dy,
                (span-occupied)*dy,(bb[-1]+1-(ll[-1]+1))*dy,ff/(ff+ss),num_lung_runs>1,
                np.sum(runs==4),fat_after_soft,np.any(wall==2),np.any(wall==3),
                ll[-1]==labels.shape[1]-1,bb[-1]==labels.shape[1]-1])
            indices.append((ix,iz,skin,entry,run_end,int(ll[-1]+1),int(bb[-1]+1)))
    assert rows
    names=['soft','fat','bone','heart','missing','wall','lung_first','lung_span','lung_total','lung_gap',
           'anterior_wall','fat_column_fraction','lung_reentry','fat_runs','fat_after_soft','bone_present',
           'heart_present','last_lung_censored','anterior_body_censored']
    return dict(zip(names,np.array(rows).T)),np.array(indices,int),failed


def run(check=False):
    started=time.monotonic();assert subprocess.run(['git','check-ignore','-q',str(WORK/'probe.npz')],cwd=ROOT).returncode==0
    m=tf.read(tf.WORK/'manifest.local.json');old=readcsv(INSP/'ct_composition.csv');olddepth=readcsv(STUDY/'posterior_depth.csv')
    registry_path=comp.checked(tf.REGISTRY,tf.REGISTRY_HASH);registry=core.read(registry_path)
    q=registry['tissues']['Fat']['gabriel_at_frequency']['100000']['rho_ohm_m']/registry['tissues']['Muscle']['gabriel_at_frequency']['100000']['rho_ohm_m']
    rows=[];protocol=dict(definition=__doc__,sources=[],checks=[],dependencies=dict(numpy=np.__version__,nibabel=nib.__version__,trimesh=trimesh.__version__),
        code_sha256=core.sha(__file__),composition_code_sha256=core.sha(comp.__file__),normal_code_sha256=core.sha(profile.__file__),mapper_sha256=core.sha(core.__file__),
        registry_path=str(registry_path),registry_sha256=tf.REGISTRY_HASH,tetrahedral_mesh_or_FEM_field_opened=False)
    if not check:WORK.mkdir(parents=True,exist_ok=True)
    for job in [j for j in m['jobs'] if j['family']=='small']:
        u=job['participant'];p,c,files,qc,depth=comp.inputs(job)
        ej=next(j for j in m['jobs'] if j['participant']==u and j['family']=='extended')
        extpath=comp.checked(ej['source_plan'],tf.PLAN_HASHES[(u,'extended')]);ext=tf.read(extpath)
        assert p['configuration_path']==ext['configuration_path'] and p['native_body_sha256']==ext['native_body_sha256']
        for plan in (p,ext):assert plan['nominal_diameter_mm']==5
        c140=[next(x for x in plan['contacts'] if x['id']=='right_L140') for plan in (p,ext)]
        np.testing.assert_array_equal(c140[0]['native_centres_lps_mm'],c140[1]['native_centres_lps_mm'])
        ct,hu,masks,labels,inputqc=core.load_inputs(c);del hu
        body=comp.binary(files['body'],ct);assert all(not np.any(v&~body) for v in masks.values())
        overlap=sum(v.astype(np.uint8) for v in masks.values())>1
        folders=[Path(files['segmentation_passport']).parent,Path(files['lung']).parent]
        muscle_files=sorted({f for folder in folders for f in folder.rglob('*.nii*') if any(t in f.name.lower() for t in ['muscle','autochthon','iliopsoas'])})
        inventory=dict(searched_directories=list(map(str,folders)),muscle_files=[dict(path=str(f),sha256=core.sha(f)) for f in muscle_files],
            declared_FEM_masks=list(c['inputs']['masks']),material_priority=c['materials']['priority'],
            muscle_is_not_a_FEM_compartment=True)
        oldmap=Path(p['geometry_parent_plan']).parent/'depth_maps.npz';mapkeys=np.load(oldmap).files
        assert 'posterior_axis_depth_mm' in mapkeys and not any('exit' in k for k in mapkeys)
        src={**files,'extended_plan':extpath,'old_depth_map':oldmap}
        hashes={k:core.sha(v) for k,v in src.items()}
        protocol['sources'].append(dict(participant=u,paths={k:str(v) for k,v in src.items()},hashes=hashes,
            muscle_inventory=inventory,old_depth_map_keys=mapkeys,mask_provenance=c['inputs']['mask_provenance']))
        # Reproduce the old normal-ray geometry independently on identical traces.
        points=[];counts=[];contacts={}
        for size in (60,100,140,200):
            plan=ext if size==200 else p;trace=plan['traces']['right'];xyz=np.asarray(trace['xyz_lps_mm']);arc=np.asarray(trace['arc_offset_mm'])
            contact=next(x for x in plan['contacts'] if x['id']==f'right_L{size}')
            assert contact['roles']==['I+','U+','U-','I-'];np.testing.assert_array_equal(contact['arc_offsets_mm'],[-size/2,-size/4,size/4,size/2])
            native=np.column_stack([np.interp(contact['arc_offsets_mm'],arc,v) for v in xyz.T]);np.testing.assert_allclose(native,contact['native_centres_lps_mm'],atol=1e-9,rtol=0)
            assert np.ptp(xyz[:,0])<1e-9
            offsets=np.linspace(-size/2,size/2,int(size/2.5)+1);pp=np.column_stack([np.interp(offsets,arc,v) for v in xyz.T])
            counts.append(len(pp));points.extend(pp);contacts[size]=(contact,native,plan)
        surface=trimesh.load_mesh(files['native_body'],process=True);assert surface.is_winding_consistent and surface.volume>0
        normal=profile.profiles(surface,ct,labels,np.asarray(points));del surface
        reference={};offset=0
        for size,count in zip((60,100,140,200),counts):
            vals=np.array([r['depth_mm'] for r in normal['rays'][offset:offset+count]],float);offset+=count
            prev=next(r for r in olddepth if r['subject']==p['subject'] and r['placement']=='back_right' and int(r['size_mm'])==size)
            assert np.isfinite(vals).all() and len(vals)==int(prev['usable_rays'])
            np.testing.assert_allclose(np.quantile(vals,[0,.25,.5,.75,1]),[float(prev[k]) for k in ['minimum_mm','q1_mm','median_mm','q3_mm','maximum_mm']],atol=1e-10,rtol=0)
            reference[size]=vals
        a=np.diag([-1.,-1.,1.,1.])@ct.affine;axes=np.argmax(abs(a[:3,:3]),axis=1);linear=np.zeros((3,3));linear[np.arange(3),axes]=a[np.arange(3),axes]
        np.testing.assert_allclose(a[:3,:3],linear,atol=1e-10,rtol=0)
        xyzaxis=[a[k,axes[k]]*np.arange(ct.shape[axes[k]])+a[k,3] for k in range(3)];spacing=abs(a[np.arange(3),axes]);dy=spacing[1]
        trans={k:np.transpose(v,axes) for k,v in dict(labels=labels,body=body,overlap=overlap).items()};yi=np.argsort(xyzaxis[1])[::-1]
        voxel_mm3=abs(np.linalg.det(ct.affine[:3,:3]))
        for size in (60,100,140,200):
            contact,native,plan=contacts[size];zmin,zmax=sorted(native[[0,3],2]);zi=np.flatnonzero((xyzaxis[2]>=zmin)&(xyzaxis[2]<=zmax))
            for width in (5,10,15):
                xi=np.flatnonzero(abs(xyzaxis[0]-native[0,0])<=width);cube={k:v[np.ix_(xi,yi,zi)] for k,v in trans.items()}
                d,index,failed=column_data(cube['labels'],cube['body'],dy);N=len(index);area=N*spacing[0]*spacing[2]
                totals={k:float(d[k].sum()*spacing[0]*spacing[2]/1000) for k in ['soft','fat','bone','heart','missing']}
                h={k:float(d[k].mean()) for k in ['wall','soft','fat','bone','heart','missing']}
                fvolume=totals['fat']/(totals['fat']+totals['soft']);fcolumn=float(d['fat_column_fraction'].mean())
                overlap_count=sum(int(cube['overlap'][ix,skin:entry,iz].sum()) for ix,iz,skin,entry,*_ in index)
                if size==60:
                    prev=next(r for r in old if r['participant']==u and r['side']=='right' and int(r['half_width_mm'])==width and r['depth_mode']=='full')
                    for k,column in [('soft','soft_background_ml'),('fat','fat_ml'),('bone','bone_ml'),('heart','heart_ml')]:np.testing.assert_allclose(totals[k],float(prev[column]),atol=1e-10,rtol=0)
                    np.testing.assert_allclose(fvolume,float(prev['fat_fraction_soft_plus_fat']),atol=1e-14,rtol=0)
                if not check:
                    np.savez_compressed(WORK/f'{u}_R{size}_w{width}.npz',axis_order=axes,affine_ras=ct.affine,
                        voxel_x=xi,voxel_y=yi,voxel_z=zi,column_indices=index,**cube,**{'column_'+k:v for k,v in d.items()})
                for method in (['volume','column_mean'] if width==10 else ['volume']):
                    f=fvolume if method=='volume' else fcolumn;hfs=h['fat']+h['soft']
                    hf=h['fat'] if method=='volume' else hfs*f;hs=h['soft'] if method=='volume' else hfs*(1-f)
                    closure=h['wall']-hf-hs;accounting=closure-h['bone']-h['heart']-h['missing'];assert abs(accounting)<1e-10
                    row=dict(participant=u,size_mm=size,variant=f'ap_w{width}_{method}',primary=width==10 and method=='volume',
                        side='right',geometry_state='single_static_CT_both_postures',units='mm',h_mm=h['wall'],f_fat=f,
                        h_fat_mm=hf,h_soft_mm=hs,lung_h_mm=float(d['lung_first'].mean()),
                        h_bone_mm=h['bone'],h_heart_mm=h['heart'],h_missing_mm=h['missing'],closure_discrepancy_mm=closure,
                        accounting_error_mm=accounting,ct_volume_h_fat_mm=h['fat'],ct_volume_h_soft_mm=h['soft'],
                        f_volume=fvolume,f_column_mean=fcolumn,f_method=method,f_denominator='fat_plus_residual_nonfat_soft_only',
                        h_definition='mean_AP_skin_face_to_first_lung_face_same_columns',
                        thickness_definition='volume_over_footprint' if method=='volume' else 'mean_column_f_times_mean_fatsoft_thickness',
                        two_layer_wall_includes_bone_heart_gap=True,three_layer_reduction='reorder_fat_soft_and_drop_bone_heart_gap',
                        CT_continuous_fat_soft_order_validated=False,soft_is_residual_not_muscle=True,
                        lung_definition='mean_first_continuous_chord_same_AP_columns',lung_first_last_span_mm=float(d['lung_span'].mean()),
                        lung_total_occupied_mm=float(d['lung_total'].mean()),lung_internal_gap_mm=float(d['lung_gap'].mean()),
                        lung_reentry_fraction=float(d['lung_reentry'].mean()),lung_last_exit_censored_columns=int(d['last_lung_censored'].sum()),
                        anterior_wall_after_last_lung_mm=float(d['anterior_wall'].mean()),anterior_body_censored_columns=int(d['anterior_body_censored'].sum()),
                        fat_multiple_runs_fraction=float((d['fat_runs']>1).mean()),fat_after_nonfat_soft_fraction=float(d['fat_after_soft'].mean()),
                        columns_with_bone_fraction=float(d['bone_present'].mean()),columns_with_heart_fraction=float(d['heart_present'].mean()),
                        half_width_mm=width,requested_arc_length_mm=size,native_endpoint_Z_span_mm=float(zmax-zmin),
                        voxel_footprint_width_mm=float(len(xi)*spacing[0]),voxel_footprint_Z_length_mm=float(len(zi)*spacing[2]),
                        usable_projected_area_mm2=area,columns_total=len(xi)*len(zi),columns_usable=N,
                        **{'columns_rejected_'+k:v for k,v in failed.items()},
                        voxel_volume_mm3=voxel_mm3,spacing_X_mm=spacing[0],spacing_Y_mm=dy,spacing_Z_mm=spacing[2],
                        **{k+'_volume_ml':v for k,v in totals.items()},
                        wall_voxels=int(round(sum(totals.values())*1000/voxel_mm3)),overlap_voxels=overlap_count,
                        **summary(d['wall'],'h_mm'),**summary(d['lung_first'],'lung_h_mm'),**summary(d['fat_column_fraction'],'f_column'),
                        legacy_normal_h_median_mm=float(np.median(reference[size])),legacy_normal_h_q25_mm=float(np.quantile(reference[size],.25)),
                        legacy_normal_h_q75_mm=float(np.quantile(reference[size],.75)),legacy_normal_reproduction_max_error_mm=0,
                        AP_mean_minus_legacy_normal_median_mm=h['wall']-float(np.median(reference[size])),
                        previous_ct60_exact_reproduction=size==60,muscle_mask_files_found=len(muscle_files),
                        anatomical_masks_independently_validated=False,global_anatomical_QC_pending=qc['anatomical_disagreement_pending_review'],
                        original_global_excluded_fat_voxels=qc['excluded_material_voxels']['fat'],
                        q_fat_to_soft_gabriel100_proxy=q,q_is_individually_known=False,source_plan_family='extended' if size==200 else 'small',
                        native_contact_source='original_CT_posterior_constant_X_trace_arc_centres',
                        projected_FEM_contacts_used=False,tetrahedral_mesh_or_FEM_field_opened=False,
                        plan_sha256=core.sha(extpath if size==200 else files['plan']),nominal_contact_diameter_mm=5,
                        **{k+'_sha256':hashes[k] for k in ['ct','fat','bone','heart','lung','body']},code_sha256=core.sha(__file__))
                    rows.append(row)
                print(u,size,width,'h',round(h['wall'],3),'f',round(fvolume,6),'lung',round(d['lung_first'].mean(),3),'reentry',round(d['lung_reentry'].mean(),4),'N',N,flush=True)
        protocol['checks'].append(dict(participant=u,old_normal_depth_sizes=[60,100,140,200],normal_exact=True,ct60_exact_widths=[5,10,15],
            common_140_native_contact_coordinates_exact=True,muscle_file_count=len(muscle_files)))
        del labels,masks,body,overlap,trans,cube
    assert len(rows)==32 and len({(r['participant'],r['size_mm'],r['variant']) for r in rows})==32
    target=HERE/'geometry.csv'
    if check:
        oldrows=readcsv(target);assert len(oldrows)==len(rows)
        for actual,saved in zip(rows,oldrows):
            for k,v in actual.items():
                if isinstance(v,(float,np.floating)):np.testing.assert_allclose(float(saved[k]),v,rtol=2e-12,atol=1e-12)
                else:assert str(v)==saved[k],k
        print('32 rows reproduced without writes',flush=True)
    else:
        with target.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        protocol.update(csv_sha256=core.sha(target),elapsed_s=time.monotonic()-started)
        tf.write(WORK/'protocol.local.json',protocol)
    print('elapsed_s',round(time.monotonic()-started,2),'CSVsha',core.sha(target),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');run(parser.parse_args().check)
