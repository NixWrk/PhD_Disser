"""Split frozen primary CT residual soft tissue using native muscle labels.

python -B roi_coverage.py [--check] [--self-check] [--participant U1|U2]
Single-participant previews are PRIVATE; the public CSV requires both receipts.
Consumes completed native_muscle_static_ct_v1 receipts; never runs inference,
registration, resampling or FEM. geometry.csv and phase-muscle negative CSV
are hash-pinned and read-only. All arrays/paths/receipts remain private.
Only the two historical public CSV guards hash a canonical CRLF rendering;
their original IDs survive LF checkouts. All other hashes use original bytes.

ROI is exactly ap_w10_volume from ct/geometry.py: the same posterior-first
AP columns, native contact endpoints and +/-10-mm strip. Preserve the old
priority lung > bone > heart > fat > residual soft. Define muscle only as
new skeletal_muscle INTERSECT old residual, other_soft=old residual minus muscle.
Count raw muscle overlaps with protected old compartments and missing body;
do not silently reclassify them. No voxel outside the CT is assigned muscle.

Fractions of old residual and of (old residual+old fat) have separate names.
Volume=count*voxel_volume_mm3/1000 [mL]; equivalent h=volume/projected_area
[mm], not a measured continuous layer. h_muscle+h_other_soft=old h_soft;
physical h still includes old fat/bone/heart/missing thickness. Fat is compared
again with the original raw union; disagreements do NOT modify the old ROI.
Existing automatic labels do not establish independent anatomical validity.
These CT volume fractions are not current or signed sensitivity fractions.

Six-compartment operators are not produced here. A later mapper must split
the old residual operator with the SAME quadrature points and verify
K_muscle+K_other_soft=K_old_soft, preserving the other four operators. The
outside-CT/artificial-arm assignment remains a separate explicit assumption.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode=True
import nibabel as nib
import numpy as np

HERE=Path(__file__).resolve().parent
CT=HERE.parent/'ct'
ROOT=HERE.parents[5]
PRIVATE=ROOT/'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/model_families'
WORK=PRIVATE/'native_muscle/roi_coverage'
FROZEN={CT/'geometry.csv':'544de9960cb530f0dd03e572a1fa0c94632deae55bd69491953c887e7927d0c6',
        CT/'muscle_coverage.csv':'285c988fb77944882398724b72f138bdfd7da5daec069596af335d233d75c348'}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def csvread(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def frozen():
    for p,h in FROZEN.items():
        canonical=Path(p).read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
        assert hashlib.sha256(canonical).hexdigest()==h,'Frozen input changed: '+p.name


def binary(path,ct):
    im=nib.load(path)
    assert im.shape==ct.shape and np.array_equal(im.affine,ct.affine),'Native grid differs'
    assert ct.header.get_xyzt_units()[0]=='mm'
    assert im.header.get_xyzt_units()[0] in ('unknown','mm')
    a=np.asanyarray(im.dataobj);assert np.isin(a,[0,1]).all(),'Mask is not binary'
    return a.astype(bool),im.header.get_xyzt_units()[0]


def compare(a,b):
    aa=int(np.count_nonzero(a));bb=int(np.count_nonzero(b));over=int(np.count_nonzero(a&b))
    return dict(dice=2*over/(aa+bb) if aa+bb else 1.,xor_voxels=aa+bb-2*over,
        new_only_voxels=aa-over,reference_only_voxels=bb-over)


def split(labels,body,wall,muscle):
    masks=dict(residual=wall&body&(labels==0),fat=wall&body&(labels==4),
        bone=wall&body&(labels==2),heart=wall&body&(labels==3),lung=wall&body&(labels==1),missing=wall&~body)
    masks['muscle']=masks['residual']&muscle;masks['other_soft']=masks['residual']&~muscle
    n={k:int(np.count_nonzero(v)) for k,v in masks.items()}
    assert n['muscle']+n['other_soft']==n['residual']
    assert sum(n[k] for k in ('residual','fat','bone','heart','lung','missing'))==int(wall.sum())
    overlaps={k:int(np.count_nonzero(v&muscle)) for k,v in masks.items() if k in ('fat','bone','heart','lung','missing')}
    assert n['muscle']+sum(overlaps.values())==int(np.count_nonzero(wall&muscle))
    return n,overlaps,masks['muscle'],masks['other_soft']


def self_check():
    # Muscle covering old fat/bone/heart/lung/outside must never absorb them.
    labels=np.array([0,0,0,4,2,3,1,0],dtype=np.uint8)
    body=np.array([1,1,1,1,1,1,1,0],bool);wall=np.ones(8,bool)
    muscle=np.array([1,0,1,1,1,1,1,1],bool)
    n,o,_,_=split(labels,body,wall,muscle)
    assert n==dict(residual=3,fat=1,bone=1,heart=1,lung=1,missing=1,muscle=2,other_soft=1)
    assert o==dict(fat=1,bone=1,heart=1,lung=1,missing=1)
    assert compare(muscle,muscle)['xor_voxels']==0


def run(check=False,participant=None):
    start=time.monotonic();self_check();frozen()
    assert subprocess.run(['git','check-ignore','-q',str(WORK/'audit.local.json')],cwd=ROOT).returncode==0
    protocol_path=PRIVATE/'ct/protocol.local.json';protocol=read(protocol_path)
    geometry=[r for r in csvread(CT/'geometry.csv') if r['primary']=='True']
    roi_hashes={(r['participant'],int(r['size_mm'])):r['roi_sha256'] for r in csvread(CT/'muscle_coverage.csv')}
    receipt_paths={u:PRIVATE/'native_muscle'/u/'receipt.local.json' for u in ([participant] if participant else ('U1','U2'))}
    for p in receipt_paths.values():
        if not p.exists():raise FileNotFoundError('Waiting for completed native receipt: '+str(p))
    rows=[];audit=dict(definition=__doc__,frozen={p.name:h for p,h in FROZEN.items()},sources=[],
        code_sha256=sha(__file__),dependencies=dict(numpy=np.__version__,nibabel=nib.__version__))
    if not check:WORK.mkdir(parents=True,exist_ok=True)
    for u,rp in receipt_paths.items():
        r=read(rp);assert r['schema']=='native_muscle_static_ct_v1' and r['complete'] is True and r['participant']==u
        old=next(s for s in protocol['sources'] if s['participant']==u);files=old['paths'];src=r['source_CT']
        assert src['sha256']==old['hashes']['ct']==sha(src['path'])==sha(files['ct'])
        assert r['provenance']['protocol_sha256']==sha(protocol_path)
        assert r['provenance']['backend']=='TotalSegmentator' and r['provenance']['backend_version']=='2.18.0'
        assert sha(r['provenance']['segmentation_receipt_path'])==r['provenance']['segmentation_receipt_sha256']
        ct=nib.load(src['path']);assert list(ct.shape)==src['shape']
        np.testing.assert_array_equal(ct.affine,src['affine'])
        np.testing.assert_allclose(nib.affines.voxel_sizes(ct.affine),src['spacing_mm'],rtol=0,atol=1e-6)
        assert src['units']=='mm';voxel=float(abs(np.linalg.det(ct.affine[:3,:3])))
        new={};units={}
        for k in ('skeletal_muscle','subcutaneous_fat','torso_fat','fat_union'):
            rec=r['masks'][k];assert sha(rec['path'])==rec['sha256']
            new[k],units[k]=binary(rec['path'],ct);assert int(new[k].sum())==rec['voxels']
            np.testing.assert_allclose(new[k].sum()*voxel/1000,rec['volume_ml'],rtol=1e-12,atol=1e-10)
        assert np.array_equal(new['fat_union'],new['subcutaneous_fat']|new['torso_fat'])
        assert int(np.count_nonzero(new['skeletal_muscle']&new['fat_union']))==r['muscle_fat_union_overlap_voxels']
        assert int(np.count_nonzero(new['skeletal_muscle']&new['fat_union']))==r['muscle_fat_union_overlap_voxels']
        labels=np.zeros(ct.shape,np.uint8)
        for name,index in [('fat',4),('heart',3),('bone',2),('lung',1)]:
            assert sha(files[name])==old['hashes'][name];a,_=binary(files[name],ct);labels[a]=index
        del a
        for name in ('body','raw_fat'):assert sha(files[name])==old['hashes'][name]
        body,_=binary(files['body'],ct);raw_fat,_=binary(files['raw_fat'],ct)
        fatqc=compare(new['fat_union'],raw_fat)
        receiptqc=[x for x in r['fat_comparisons'] if x['reference_sha256']==sha(files['raw_fat'])]
        assert receiptqc,'Missing comparison with original raw fat'
        for c in receiptqc:
            assert c['grid_equal']
            for k,v in fatqc.items():np.testing.assert_allclose(v,c[k],rtol=0,atol=1e-12)
        full,global_overlap,_,_=split(labels,body,np.ones(ct.shape,bool),new['skeletal_muscle'])
        source=dict(participant=u,receipt_path=str(rp),receipt_sha256=sha(rp),source_CT=src,
            masks=r['masks'],provenance=r['provenance'],mask_header_spatial_units=units,
            units_from_exact_static_CT_grid='mm',fat_comparison_reproduced=fatqc,
            global_old_partition_counts=full,global_raw_muscle_protected_overlap_counts=global_overlap)
        audit['sources'].append(source)
        for g in [x for x in geometry if x['participant']==u]:
            size=int(g['size_mm']);npz=PRIVATE/'ct'/f'{u}_R{size}_w10.npz';assert sha(npz)==roi_hashes[u,size]
            with np.load(npz) as z:
                np.testing.assert_array_equal(z['affine_ras'],ct.affine)
                axes=z['axis_order'];take=np.ix_(z['voxel_x'],z['voxel_y'],z['voxel_z'])
                def cube(a):return np.transpose(a,axes)[take]
                lab=cube(labels);bb=cube(body);mm=cube(new['skeletal_muscle'])
                np.testing.assert_array_equal(lab,z['labels']);np.testing.assert_array_equal(bb,z['body'])
                wall=np.zeros(lab.shape,bool)
                for ix,iz,skin,entry,*_ in z['column_indices']:wall[ix,skin:entry,iz]=True
                n,over,ms,other=split(lab,bb,wall,mm);assert not n['lung']
                area=float(g['usable_projected_area_mm2']);den=n['residual']+n['fat'];assert den and n['residual']
                h={k:n[k]*voxel/area for k in n};vol={k:n[k]*voxel/1000 for k in n}
                assert int(wall.sum())==int(g['wall_voxels'])
                for name,col in [('residual','soft'),('fat','fat'),('bone','bone'),('heart','heart'),('missing','missing')]:
                    np.testing.assert_allclose(vol[name],float(g[col+'_volume_ml']),rtol=0,atol=1e-10)
                np.testing.assert_allclose(h['muscle']+h['other_soft'],float(g['h_soft_mm']),rtol=0,atol=1e-11)
                closure=float(g['h_mm'])-sum(h[k] for k in ('muscle','other_soft','fat','bone','heart','missing'))
                assert abs(closure)<1e-10
                local_fat=compare(cube(new['fat_union'])&wall,cube(raw_fat)&wall)
                row=dict(participant=u,size_mm=size,variant='ap_w10_volume',side='right',status='native_grid_split_old_residual',
                    muscle_label='automatic_skeletal_muscle_intersect_old_residual',other_soft_definition='old_residual_minus_native_muscle',
                    **{k+'_voxels':v for k,v in n.items()},**{k+'_volume_ml':v for k,v in vol.items()},
                    muscle_fraction_of_residual=n['muscle']/n['residual'],other_soft_fraction_of_residual=n['other_soft']/n['residual'],
                    muscle_fraction_of_fat_plus_residual=n['muscle']/den,other_soft_fraction_of_fat_plus_residual=n['other_soft']/den,
                    old_fat_fraction_of_fat_plus_residual=n['fat']/den,
                    h_muscle_mm=h['muscle'],h_other_soft_mm=h['other_soft'],h_old_residual_mm=h['residual'],
                    h_physical_wall_mm=float(g['h_mm']),h_bone_mm=h['bone'],h_heart_mm=h['heart'],h_missing_mm=h['missing'],
                    h_old_fat_mm=h['fat'],accounting_error_mm=closure,usable_projected_area_mm2=area,
                    columns_usable=int(g['columns_usable']),voxel_volume_mm3=voxel,half_width_mm=10,
                    **{'raw_muscle_overlap_old_'+k+'_voxels':v for k,v in over.items()},
                    **{'global_raw_fat_'+k:v for k,v in fatqc.items()},**{'ROI_raw_fat_'+k:v for k,v in local_fat.items()},
                    **{'global_raw_muscle_overlap_old_'+k+'_voxels':v for k,v in global_overlap.items()},
                    fat_labels_kept_from_frozen_geometry=True,anatomical_validation=False,volume_fraction_is_current_fraction=False,
                    muscle_mask_header_units=units['skeletal_muscle'],length_units='mm',volume_units='mL',
                    geometry_csv_sha256=FROZEN[CT/'geometry.csv'],phase_negative_csv_sha256=FROZEN[CT/'muscle_coverage.csv'],
                    source_CT_sha256=src['sha256'],native_muscle_sha256=r['masks']['skeletal_muscle']['sha256'],
                    native_receipt_sha256=sha(rp),roi_sha256=sha(npz),code_sha256=sha(__file__))
                rows.append(row)
                if not check:np.savez_compressed(WORK/f'{u}_R{size}.npz',muscle_in_old_residual=ms,other_soft=other,
                    original_ROI_sha256=sha(npz),native_receipt_sha256=sha(rp))
                print(u,size,'muscle/residual',round(row['muscle_fraction_of_residual'],6),'muscle mL',round(vol['muscle'],6),
                    'other mL',round(vol['other_soft'],6),'ROI fat XOR',local_fat['xor_voxels'],flush=True)
        del new,labels,body,raw_fat
    expected=4*len(receipt_paths)
    assert len(rows)==expected and len({(x['participant'],x['size_mm'],x['variant']) for x in rows})==expected
    frozen();target=WORK/f'{participant}_preview.csv' if participant else HERE/'roi_coverage.csv'
    if check:
        saved=csvread(target);assert len(saved)==len(rows)
        for a,b in zip(rows,saved):
            for k,v in a.items():
                if isinstance(v,(float,np.floating)):np.testing.assert_allclose(float(b[k]),v,rtol=2e-12,atol=1e-12)
                else:assert str(v)==b[k],k
        print(expected,'native ROI rows reproduced; both historical CSV unchanged',flush=True)
    else:
        with target.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        audit.update(csv_sha256=sha(target),elapsed_s=time.monotonic()-start)
        (WORK/(f'{participant}_audit.local.json' if participant else 'audit.local.json')).write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('CSV SHA',sha(target),'elapsed_s',round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');p.add_argument('--self-check',action='store_true')
    p.add_argument('--participant',choices=['U1','U2'])
    args=p.parse_args()
    if args.self_check:self_check();frozen();print('Priority/partition checks passed; frozen CSV unchanged')
    else:run(args.check,args.participant)
