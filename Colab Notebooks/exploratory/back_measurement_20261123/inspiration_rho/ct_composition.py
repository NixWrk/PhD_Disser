"""Local CT volume composition under the fixed posterior 60-mm array.

Run from project root: python -B <this-file> [--check]. No FEM, segmentation
inference, fitting, or changes to existing inputs. Only this code and its CSV
are public; all coordinates, voxel selections and provenance stay in WORK.

PRESPECIFIED ROI (before counting): use original native CT trace and the outer
contacts at arc offsets -30/+30 mm, verified against the pinned posterior
plan. X is constant on that trace. Select CT voxel centres with X within
centre +/- w and Z between the two outer contacts, inclusively; w=10 mm is
primary, 5/15 mm are width tests. This is a projected rectangular footprint,
not a geodesic-width ribbon. Report actual Z span and voxel footprint size.
For every X,Z column, travel along negative LPS Y (posterior -> anterior).
Skin is the posterior face of the first computational-body voxel; pleura
is the posterior face of the first single-lung-mask voxel. Whole-voxel depth
is measured between these faces. Keep body voxel centres at depth < D.
Reject columns without lung, with skin on the CT edge, or D>200 mm; report
all rejection counts. Internal non-body gaps are excluded and counted.
This is an AP-column volume ROI, NOT the old local-normal ray-length average.
The old +/-30 mm normal-ray depth is retained only as a geometric comparison.
Depth tests: full D (primary), D-2 mm, and .75*D. No signal chooses the ROI.

Use unchanged ct_fem_core.load_inputs and its priority lung > bone > heart >
fat > soft_background. Soft tissues WITHOUT separately represented fat are
the complement inside the body, not a separately validated muscle mask.
Fat is the existing union of subcutaneous_fat and torso_fat. Count voxels
once; V=count*abs(det(CT affine))/1000 [mL]. f=Vfat/(Vfat+Vsoft); bone, heart,
lung, outside-body and rejected columns are NOT in this denominator. Report
their counts separately. No assumption that CT volume fraction equals current
fraction, signed sensitivity fraction, or measured pulse contribution.

MODEL MIXING ONLY: for two positive scalar resistivities with specified
q=rho_fat/rho_soft and f above, parallel laminate gives
rho_eff/rho_soft=1/((1-f)+f/q); series laminate gives (1-f)+f*q.
These are ideal two-phase directional limits/scenarios, not a measured
effective rho or bounds on the four-terminal transfer resistance. Bone stays
separate. The optional q from the existing Gabriel100 proxy registry is a
literature-proxy scenario, not an individually known contrast. Neither q nor
rho is estimated here. A fixed f is conditional on ROI and segmentation.

Reliability: inherited automatic TotalSegmentator 2.18 masks are not manually
validated. Report local overlaps, domain additions/exclusions and global QC
flags. No new AI model is run. One historical CT state, not the November
recording or a posture-specific anatomy. This voxel-centre count does not
resolve partial volumes or quantify segmentation uncertainty; width/depth
variation is a scenario test, not a confidence interval.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PIPE = ROOT/'MATLAB_TRKG4_real_subjects'
WORK = PIPE/'output/exploratory/back_measurement_20261123/inspiration_rho/ct_composition'
sys.path.insert(0, str(ROOT/'tools'))
import ct_fem_core as core
spec = importlib.util.spec_from_file_location('composition_fields', HERE.parent/'small_arrays/tissue_fields.py')
tf = importlib.util.module_from_spec(spec); spec.loader.exec_module(tf)


def checked(path, expected):
    assert core.sha(path) == expected, 'Changed source: '+str(path)
    return Path(path)


def binary(path, reference):
    im = nib.load(path)
    assert im.shape == reference.shape and np.array_equal(im.affine, reference.affine)
    assert im.header.get_xyzt_units()[0] == 'mm'
    a = np.asarray(im.dataobj)
    assert np.isin(a, [0, 1]).all()
    return a > 0


def inputs(job):
    planfile = checked(job['source_plan'], tf.PLAN_HASHES[(job['participant'], 'small')])
    plan = core.read(planfile)
    sources = {str(Path(s['path'])): s['sha256'] for s in plan['sources']}
    cp = checked(plan['configuration_path'], sources[str(Path(plan['configuration_path']))])
    cfg = core.read(cp)
    assert cfg['coordinates'] == dict(nifti_frame='RAS', geometry_frame='LPS', units='mm')
    assert cfg['materials']['priority'] == core.PRIORITY
    candidates = [Path(k) for k in sources if Path(k).name == 'geometry.local.json']
    geo = next(p for p in candidates if 'placements' in core.read(p))
    checked(geo, sources[str(geo)])
    record = core.read(geo)
    origin = {str(Path(s['path'])):s['sha256'] for s in record['sources']}
    files = dict(plan=planfile, configuration=cp, geometry=geo,
                 native_body=checked(plan['native_body'], plan['native_body_sha256']))
    for name, path in cfg['inputs']['masks'].items():
        files[name] = checked(path, origin[str(Path(path))])
    directory = files['lung'].parent
    seg_sources = {str(Path(k)):v for k,v in cfg['segmentation_sources'].items()}
    for name, filename in [('body','computational_body_mask.nii.gz'), ('body_qc','body_STL_QC.local.json')]:
        path=directory/filename;files[name]=checked(path, seg_sources[str(path)])
    rawbody = next(Path(k) for k in seg_sources if Path(k).name == 'body.nii.gz')
    files['raw_body']=checked(rawbody,seg_sources[str(rawbody)])
    passport=Path(cfg['inputs']['mask_provenance']['passport']);seg=core.read(passport)
    assert seg['complete'] and seg['version']=='2.18.0'
    files['segmentation_passport']=passport
    files['ct']=checked(cfg['inputs']['ct'],seg['ct_sha256'])
    rawfat=passport.parent/'fat.nii.gz'
    files['raw_fat']=checked(rawfat,seg['products']['fat']['sha256'])
    assert seg['products']['fat']['classes']==['subcutaneous_fat','torso_fat']
    parent=checked(plan['geometry_parent_plan'],plan['geometry_parent_plan_sha256'])
    files['parent_plan']=parent;files['depth_reference']=parent.parent/'depth_maps.local.json'
    depth=core.read(files['depth_reference'])
    for s in depth['source_hashes']:
        checked(s['path'],s['sha256'])
    isolation=directory/'isolated_TS_components.nii.gz'
    if isolation.exists():files['isolated']=checked(isolation,seg_sources[str(isolation)])
    qc=core.read(files['body_qc'])
    assert qc['STL_sha256']==plan['native_body_sha256'] and qc['surface_QC']['passed']
    return plan,cfg,files,qc,depth


def run(check=False):
    start=time.monotonic()
    assert subprocess.run(['git','check-ignore','-q',str(WORK/'probe.npz')],cwd=ROOT).returncode==0
    registry,_=tf.verify_frequency()
    q=registry['tissues']['Fat']['gabriel_at_frequency']['100000']['rho_ohm_m']/registry['tissues']['Muscle']['gabriel_at_frequency']['100000']['rho_ohm_m']
    jobs=[j for j in tf.read(tf.WORK/'manifest.local.json')['jobs'] if j['family']=='small']
    protocol=dict(definition=__doc__,widths_mm=[5,10,15],depth_modes=['full','minus2mm','fraction75'],
        primary=dict(half_width_mm=10,depth_mode='full'),code_sha256=core.sha(__file__),
        material_mapper_sha256=core.sha(core.__file__),sources=[])
    prepared=[]
    for job in jobs:
        p,c,files,qc,depth=inputs(job)
        prepared.append((job,p,c,files,qc,depth))
        protocol['sources'].append(dict(participant=job['participant'],
            paths={k:str(v) for k,v in files.items()},hashes={k:core.sha(v) for k,v in files.items()},
            mask_provenance=c['inputs']['mask_provenance'],ct_provenance=c['inputs']['ct_provenance']))
    if not check:
        WORK.mkdir(parents=True,exist_ok=True);tf.write(WORK/'protocol.local.json',protocol)
    rows=[]
    for job,p,c,files,qc,depth in prepared:
        u=job['participant'];im,hu,masks,labels,inputqc=core.load_inputs(c);del hu
        body=binary(files['body'],im);rawbody=binary(files['raw_body'],im);rawfat=binary(files['raw_fat'],im)
        isolated=binary(files['isolated'],im) if 'isolated' in files else np.zeros(im.shape,bool)
        assert np.array_equal(rawfat & body,masks['fat'])
        assert int(np.count_nonzero(rawfat & ~body))==qc['excluded_material_voxels']['fat']
        assert all(not np.any(mask & ~body) for mask in masks.values())
        overlap=sum(a.astype(np.uint8) for a in masks.values())>1
        # Exact axis-aligned LPS grid; fail rather than silently resample oblique CT.
        a=np.diag([-1.,-1.,1.,1.])@im.affine;axes=np.argmax(abs(a[:3,:3]),axis=1)
        assert len(set(axes))==3
        linear=np.zeros((3,3));linear[np.arange(3),axes]=a[np.arange(3),axes]
        np.testing.assert_allclose(a[:3,:3],linear,atol=1e-10,rtol=0)
        coords=[a[k,axes[k]]*np.arange(im.shape[axes[k]])+a[k,3] for k in range(3)]
        spacing=abs(a[np.arange(3),axes]);voxel_mm3=abs(np.linalg.det(im.affine[:3,:3]))
        arr={k:np.transpose(v,axes) for k,v in dict(labels=labels,body=body,rawbody=rawbody,
            rawfat=rawfat,overlap=overlap,isolated=isolated).items()}
        yi=np.argsort(coords[1])[::-1];dy=spacing[1]
        for side in ('right','left'):
            trace=p['traces'][side];xyz=np.asarray(trace['xyz_lps_mm']);arc=np.asarray(trace['arc_offset_mm'])
            contacts=next(x for x in p['contacts'] if x['id']==side+'_L60')
            native=np.array([np.interp([-30,-15,15,30],arc,v) for v in xyz.T]).T
            np.testing.assert_allclose(native,contacts['native_centres_lps_mm'],atol=1e-9,rtol=0)
            assert np.ptp(xyz[:,0])<1e-9
            center=native[0,0];zmin,zmax=sorted(native[[0,3],2]);zi=np.flatnonzero((coords[2]>=zmin)&(coords[2]<=zmax))
            reference=depth['line_profiles'][side]['rays'][16:41]  # 57 points, offsets -70:2.5:70
            assert len(depth['line_profiles'][side]['rays'])==57
            normal_depth=[r['depth_mm'] for r in reference if r['depth_mm'] is not None]
            for width in (5,10,15):
                xi=np.flatnonzero(abs(coords[0]-center)<=width)
                cube={k:v[np.ix_(xi,yi,zi)] for k,v in arr.items()}
                hasbody=cube['body'].any(axis=1);skin=cube['body'].argmax(axis=1)
                lung=cube['labels']==1;haslung=lung.any(axis=1);front=lung.argmax(axis=1)
                d=(front-skin)*dy
                valid=hasbody & haslung & (skin>0) & (front>skin) & (d<=200)
                assert valid.any(),'No usable wall columns'
                distance=(np.arange(len(yi))[None,:,None]-skin[:,None,:]+.5)*dy
                core_footprint=valid[:,None,:] & (distance>=0)
                if not check:
                    np.savez_compressed(WORK/f'{u}_{side}_w{width}.local.npz',index_x=xi,index_y=yi,index_z=zi,
                        voxel_axis_order=axes,affine_ras=im.affine,skin_index=skin,lung_index=front,
                        valid_columns=valid,depth_mm=d,**cube)
                for mode in ('full','minus2mm','fraction75'):
                    limit=d if mode=='full' else d-2 if mode=='minus2mm' else .75*d
                    geometric=core_footprint & (distance<limit[:,None,:])
                    chosen=geometric & cube['body'];counts=np.bincount(cube['labels'][chosen],minlength=5)
                    assert int(counts.sum())==int(chosen.sum()) and counts[1]==0
                    denominator=int(counts[0]+counts[4]);assert denominator>0
                    f=float(counts[4]/denominator)
                    row=dict(participant=u,side=side,array_size_mm=60,half_width_mm=width,depth_mode=mode,
                        primary=width==10 and mode=='full',footprint_type='LPS_XZ_rectangle_AP_columns',
                        nominal_arc_length_mm=60,native_endpoint_Z_span_mm=float(zmax-zmin),
                        voxel_footprint_width_mm=float(len(xi)*spacing[0]),voxel_footprint_Z_length_mm=float(len(zi)*spacing[2]),
                        spacing_X_mm=spacing[0],spacing_Y_mm=spacing[1],spacing_Z_mm=spacing[2],voxel_volume_mm3=voxel_mm3,
                        columns_total=int(valid.size),columns_usable=int(valid.sum()),
                        columns_without_body=int((~hasbody).sum()),columns_without_lung=int((~haslung).sum()),
                        columns_skin_CT_edge=int((hasbody & (skin==0)).sum()),
                        columns_depth_over200mm=int((haslung & (d>200)).sum()),
                        wall_depth_min_mm=float(d[valid].min()),wall_depth_median_mm=float(np.median(d[valid])),
                        wall_depth_max_mm=float(d[valid].max()),selected_depth_median_mm=float(np.median(limit[valid])),
                        reference_normal_ray_depth_median_mm=float(np.median(normal_depth)),
                        total_voxels=int(chosen.sum()),total_volume_ml=float(chosen.sum()*voxel_mm3/1000),
                        soft_plus_fat_voxels=denominator,soft_plus_fat_ml=denominator*voxel_mm3/1000,
                        fat_fraction_soft_plus_fat=f,soft_fraction_soft_plus_fat=1-f,
                        fat_to_soft_volume_ratio=float(counts[4]/counts[0]),
                        bone_fraction_whole_ROI=float(counts[2]/counts.sum()),
                        nonbody_gap_voxels=int((geometric & ~cube['body']).sum()),
                        overlap_voxels=int((chosen & cube['overlap']).sum()),
                        fat_overridden_by_priority_voxels=int((chosen & cube['rawfat'] & (cube['labels']!=4)).sum()),
                        added_to_raw_body_voxels=int((chosen & ~cube['rawbody']).sum()),
                        excluded_isolated_voxels_in_geometric_ROI=int((geometric & cube['isolated']).sum()),
                        global_excluded_fat_voxels=qc['excluded_material_voxels']['fat'],
                        global_anatomical_disagreement_pending_review=qc['anatomical_disagreement_pending_review'],
                        independent_mask_validation=False,soft_mask_is_complement=True,current_or_sensitivity_fraction=False,
                        contact_native_to_FEM_max_mm=max(contacts['projection_mm']),
                        scenario_q_fat_to_soft_gabriel100=q,
                        scenario_parallel_rho_eff_over_rho_soft=1/(1-f+f/q),
                        scenario_series_rho_eff_over_rho_soft=1-f+f*q,
                        code_sha256=core.sha(__file__),material_mapper_sha256=core.sha(core.__file__),
                        **{k+'_sha256':core.sha(files[k]) for k in ('plan','ct','body','fat','bone','lung','heart','segmentation_passport')})
                    for k,count in zip(core.MATERIALS,counts):
                        row[k+'_voxels']=int(count);row[k+'_ml']=float(count*voxel_mm3/1000)
                    rows.append(row)
            r=next(r for r in rows if r['participant']==u and r['side']==side and r['primary'])
            print(u,side,'fat fraction',round(r['fat_fraction_soft_plus_fat'],6),'bone mL',round(r['bone_ml'],4),
                'voxels',r['total_voxels'],'usable columns',r['columns_usable'],r['columns_total'],flush=True)
        del body,rawbody,rawfat,isolated,overlap,masks,labels,arr,cube
    assert len(rows)==36
    for r in rows:
        main=next(x for x in rows if x['participant']==r['participant'] and x['side']==r['side'] and x['primary'])
        r['fat_fraction_change_from_primary_pp']=100*(r['fat_fraction_soft_plus_fat']-main['fat_fraction_soft_plus_fat'])
    output=HERE/'ct_composition.csv'
    if check:
        old=list(csv.DictReader(output.open(encoding='utf-8')));assert len(old)==len(rows)
        for actual,expected in zip(rows,old):
            for k,v in actual.items():
                if isinstance(v,(float,np.floating)):np.testing.assert_allclose(float(expected[k]),v,rtol=5e-12,atol=1e-12)
                else:assert str(v)==expected[k],k
        print('All 36 aggregate rows independently recomputed and matched.',flush=True)
    else:
        with output.open('w',newline='',encoding='utf-8') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        tf.write(WORK/'receipt.local.json',dict(elapsed_s=time.monotonic()-start,rows=len(rows),
            csv_sha256=core.sha(output),protocol_sha256=core.sha(WORK/'protocol.local.json'),FEM_run=False))
    print('elapsed_s',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
    run(parser.parse_args().check)
