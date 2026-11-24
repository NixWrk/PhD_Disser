"""Audit existing muscle labels against the frozen static-CT posterior ROIs.

python -B muscle_coverage.py [--check] [--source-root PATH]
The historical CSV is frozen; this validator writes only a new private audit
(--check is read-only). Its historical producer SHA stays in the CSV; current
validator SHA is separate. Only geometry.csv/muscle_coverage.csv guards hash
canonical CRLF text, retaining their original IDs across LF checkouts. All
NIfTI/NPZ/receipt and other hashes use original bytes. No inference,
registration, resampling, FEM or changes to geometry.csv. Candidate folders are
NOT participant identity: match mask/phase CT grids, then original DICOM patient
identity and static CT HU slices. Keep identities and paths only in private audit.
Raw TS masks/phase CT may have unknown NIfTI spatial units. Millimetres are
established by the conversion passport and DICOM spacing/positions; masks must
have exactly equal phase-CT shape/affine. Header limitations are saved.

For a compatible CT, muscle=raw_skeletal_muscle & body & (old_labels==0), and
other_soft=old_residual & ~muscle; retain lung/bone/heart/fat priority. Fractions
of old_residual and of fat+old_residual have explicit separate denominators.
An automatic skeletal_muscle label is not independently validated histology.

The supplied labels actually belong to a different cardiac CT reconstruction.
When shape/affine/source/fat identity fail, primary ROI muscle/other fractions
are EMPTY, not zero. No unregistered label intersection is reported as tissue
composition. source_FOV coverage is a geometry-only diagnostic in the common
DICOM frame, using voxel-centre inclusion within source voxel faces; it neither
registers anatomy nor measures muscle. Missing source coverage is not nonmuscle.
Original ROI residual volumes/counts remain available as the requested denominator.

A six-part model would split the old residual into muscle and other soft, keeping
one lung, bone, heart and fat. On a verified common CT this needs a six-label
mapper and re-integrated element fractions/operators, not new inference. The
present phase labels require validated transfer and coverage of the static ROI;
the existing five-part operators cannot be relabelled as six tissue operators.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode=True
import nibabel as nib
import numpy as np
import pydicom

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ct_geometry_dependency',HERE/'geometry.py')
geo=importlib.util.module_from_spec(spec);spec.loader.exec_module(geo)
WORK=geo.WORK/'muscle_coverage'
GEOMETRY_SHA='544de9960cb530f0dd03e572a1fa0c94632deae55bd69491953c887e7927d0c6'
PHASE_SHA='285c988fb77944882398724b72f138bdfd7da5daec069596af335d233d75c348'
HISTORICAL_PRODUCER_SHA='c76e7971fb1a508513c9ce43f50d5f26eededbdf0fc156e728837dc60fc52afd'
sha=geo.core.sha
read=geo.core.read


def frozen():
    for name,digest in [('geometry.csv',GEOMETRY_SHA),('muscle_coverage.csv',PHASE_SHA)]:
        data=(HERE/name).read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
        assert hashlib.sha256(data).hexdigest()==digest,'Frozen input changed: '+name


def grid_equal(a,b):return a.shape==b.shape and np.array_equal(a.affine,b.affine)


def mask(path,reference):
    im=nib.load(path);assert grid_equal(im,reference)
    assert reference.header.get_xyzt_units()[0] in ('unknown','mm')
    assert im.header.get_xyzt_units()[0] in ('unknown','mm')
    a=np.asanyarray(im.dataobj);assert np.isin(a,[0,1]).all()
    return a.astype(bool)


def dicom_slice_index(d,ct):
    try:
        orientation=np.asarray(d.ImageOrientationPatient,float);spacing=np.asarray(d.PixelSpacing,float)
        a=np.diag([-1.,-1.,1.,1.])@ct.affine
        if (int(d.Rows),int(d.Columns))!=ct.shape[:2]:return None
        if not np.allclose(a[:3,0],orientation[3:]*spacing[0],atol=1e-5,rtol=0):return None
        if not np.allclose(a[:3,1],orientation[:3]*spacing[1],atol=1e-5,rtol=0):return None
        v=nib.affines.apply_affine(np.linalg.inv(a),np.asarray(d.ImagePositionPatient,float))
        k=round(v[2])
        if np.allclose(v[:2],0,atol=1e-3) and abs(v[2]-k)<1e-3 and 0<=k<ct.shape[2]:return k
    except (AttributeError,ValueError):pass
    return None


def direct_identity(folder,phase,phase_conversion,static):
    """Associate by actual DICOM tags and exact static HU slices, not folder name."""
    tags=['PatientID','PatientName','StudyInstanceUID','FrameOfReferenceUID','SeriesInstanceUID',
          'SeriesNumber','SOPInstanceUID','ImageOrientationPatient','ImagePositionPatient','PixelSpacing','Rows','Columns']
    wanted=set(phase_conversion['phases'][0]['source_sop_uid_sha256'])
    phase_ref={};found={u:{} for u in static}
    for path in folder.parent.rglob('*.dcm'):
        try:d=pydicom.dcmread(path,stop_before_pixels=True,specific_tags=tags)
        except (pydicom.errors.InvalidDicomError,OSError):continue
        sop=hashlib.sha256(str(d.get('SOPInstanceUID','')).encode()).hexdigest()
        for u,ct in static.items():
            k=dicom_slice_index(d,ct)
            if k is not None:found[u].setdefault(sop,(path,d,k))
        k=dicom_slice_index(d,phase)
        if k is not None:
            phase_ref.setdefault('same_grid',(path,d,k))
            if sop in wanted:phase_ref.setdefault('phase00_SOP',(path,d,k))
    assert phase_ref,'No independent DICOM reference for phase grid'
    pp,pd,pk=phase_ref.get('phase00_SOP',phase_ref['same_grid'])
    checks={};matched=[]
    for u,records in found.items():
        if not records:continue
        records=list(records.values());sd=records[0][1]
        same={k:bool(sd.get(k) and sd.get(k)==pd.get(k)) for k in ('PatientID','PatientName','StudyInstanceUID','FrameOfReferenceUID')}
        ctdata=np.asanyarray(static[u].dataobj);slice_checks=[];failed_checks=[]
        for path,d,k in records:
            full=pydicom.dcmread(path);hu=full.pixel_array.astype(float)*float(full.RescaleSlope)+float(full.RescaleIntercept)
            equal=np.array_equal(hu,ctdata[:,:,k])
            result=dict(path=str(path),file_sha256=sha(path),slice_index=k,HU_exact=bool(equal),series=int(d.SeriesNumber),
                HU_different_pixels=int(np.count_nonzero(hu!=ctdata[:,:,k])))
            (slice_checks if equal else failed_checks).append(result)
            if equal:sd=d;same={key:bool(sd.get(key) and sd.get(key)==pd.get(key)) for key in same}
            if len(slice_checks)==3:break
        del ctdata
        checks[u]=dict(**same,static_series=int(sd.SeriesNumber),phase_series=int(pd.SeriesNumber),
            static_slice_checks=slice_checks,failed_static_slice_checks=failed_checks,
            association_verified=bool(slice_checks) and all(same.values()),
            phase_reference_path=str(pp),phase_reference_sha256=sha(pp),
            phase00_SOP_found='phase00_SOP' in phase_ref,phase00_HU_exact=None)
        if 'phase00_SOP' in phase_ref:
            full=pydicom.dcmread(pp);hu=full.pixel_array.astype(float)*float(full.RescaleSlope)+float(full.RescaleIntercept)
            checks[u]['phase00_HU_exact']=bool(np.array_equal(hu,np.asanyarray(phase.dataobj)[:,:,pk]));assert checks[u]['phase00_HU_exact']
        if checks[u]['association_verified']:matched.append(u)
    if len(matched)==1:return matched[0],checks
    # Retain a unique grid-compatible candidate, but explicitly do NOT confirm
    # participant identity when original static DICOM pixel evidence is absent.
    assert not matched and len(checks)==1,'Participant/grid association ambiguous'
    return next(iter(checks)),checks


def run(source_root,check=False):
    started=time.monotonic();frozen()
    assert subprocess.run(['git','check-ignore','-q',str(WORK/'audit.local.json')],cwd=geo.ROOT).returncode==0
    protocol=read(geo.WORK/'protocol.local.json');assert protocol['csv_sha256']==GEOMETRY_SHA
    sources={s['participant']:s for s in protocol['sources']}
    static={u:nib.load(s['paths']['ct']) for u,s in sources.items()}
    phase_paths=list((source_root/'_DERIVED_CARDIAC4D').glob('*/phases/phase_00.nii.gz'))
    candidates=[p for p in source_root.glob('*/TotalSegmentator_anatomy') if (p/'raw_tissue_types/skeletal_muscle.nii.gz').exists()]
    primary=[r for r in geo.readcsv(HERE/'geometry.csv') if r['primary']=='True'];rows=[]
    audit=dict(definition=__doc__,geometry_csv_sha256=GEOMETRY_SHA,historical_phase_csv_sha256=PHASE_SHA,
        historical_producer_code_sha256=HISTORICAL_PRODUCER_SHA,current_validator_code_sha256=sha(__file__),sources=[],
        dependencies=dict(numpy=np.__version__,nibabel=nib.__version__,pydicom=pydicom.__version__))
    for candidate in candidates:
        muscle_path=candidate/'raw_tissue_types/skeletal_muscle.nii.gz';mi=nib.load(muscle_path)
        matches=[p for p in phase_paths if grid_equal(mi,nib.load(p))];assert len(matches)==1
        phase_path=matches[0];phase=nib.load(phase_path);conversion_path=phase_path.parent/'conversion_manifest.json'
        conversion=read(conversion_path);manifest=read(candidate/'manifest.json')
        assert manifest['reference_phase']==phase_path.name and manifest['backend_version']=='2.18.0'
        np.testing.assert_allclose(nib.affines.voxel_sizes(phase.affine),conversion['phases'][0]['voxel_spacing_mm'],atol=1e-6,rtol=0)
        u,identity=direct_identity(candidate,phase,conversion,static);s=sources[u];ct=static[u];files=s['paths']
        for k in ('ct','fat','bone','heart','lung','body','raw_fat','segmentation_passport'):
            assert sha(files[k])==s['hashes'][k],k
        passport=read(files['segmentation_passport']);assert passport['ct_sha256']==sha(files['ct']) and passport['complete']
        muscle=mask(muscle_path,phase);fat=mask(candidate/'raw_tissue_types/subcutaneous_fat.nii.gz',phase)
        fat|=mask(candidate/'raw_tissue_types/torso_fat.nii.gz',phase)
        assert np.array_equal(muscle,mask(candidate/'products/skeletal_muscle_in_scan_fov.nii.gz',phase))
        assert np.array_equal(fat,mask(candidate/'products/fat_in_scan_fov.nii.gz',phase))
        voxel=float(abs(np.linalg.det(phase.affine[:3,:3])))
        assert int(muscle.sum())==manifest['products']['skeletal_muscle_in_scan_fov']['voxel_count']
        assert int(fat.sum())==manifest['products']['fat_in_scan_fov']['voxel_count']
        fat_checks=[]
        for entry in passport['products']['fat']['source_masks']:
            oldfile=Path(files['segmentation_passport']).parent/entry['file'];newfile=candidate/entry['file']
            if oldfile.exists():assert sha(oldfile)==entry['sha256']
            fat_checks.append(dict(class_name=oldfile.name,old_file_present=oldfile.exists(),
                original_sha256=entry['sha256'],candidate_sha256=sha(newfile),file_identical=sha(newfile)==entry['sha256']))
        samegrid=grid_equal(mi,ct);samect=sha(phase_path)==sha(files['ct']);samefat=all(v['file_identical'] for v in fat_checks)
        usable=samegrid and samect and samefat and identity[u]['association_verified']
        source_info=dict(participant=u,paths=dict(candidate=str(candidate),phase_ct=str(phase_path),static_ct=files['ct'],
            static_segmentation_passport=files['segmentation_passport'],phase_conversion=str(conversion_path)),
            candidate_manifest_sha256=sha(candidate/'manifest.json'),phase_conversion_sha256=sha(conversion_path),
            phase_ct_sha256=sha(phase_path),static_ct_sha256=sha(files['ct']),muscle_sha256=sha(muscle_path),
            manifest_records_source_CT_hash=any('sha' in k.lower() for k in manifest),
            source_shape=list(mi.shape),source_affine_ras_mm=mi.affine.tolist(),static_shape=list(ct.shape),static_affine_ras_mm=ct.affine.tolist(),
            source_mask_declared_spatial_units=mi.header.get_xyzt_units()[0],phase_CT_declared_spatial_units=phase.header.get_xyzt_units()[0],
            units_from_conversion_passport_and_DICOM='mm',
            muscle_voxels=int(muscle.sum()),muscle_volume_ml=float(muscle.sum()*voxel/1000),
            source_muscle_fat_overlap_voxels=int(np.count_nonzero(muscle&fat)),fat_checks=fat_checks,
            static_conversion_passport_exists=(Path(files['segmentation_passport']).parent/'conversion.json').exists(),
            identity_checks=identity,direct_static_grid_compatible=samegrid,direct_use_ready=usable)
        audit['sources'].append(source_info)
        for g in [r for r in primary if r['participant']==u]:
            size=int(g['size_mm']);roi_path=geo.WORK/f'{u}_R{size}_w10.npz'
            with np.load(roi_path) as z:
                np.testing.assert_array_equal(z['affine_ras'],ct.affine)
                body=z['body'];labels=z['labels'];wall=np.zeros(labels.shape,bool)
                for ix,iz,skin,entry,*_ in z['column_indices']:wall[ix,skin:entry,iz]=True
                wall&=body;residual=wall&(labels==0);n=int(residual.sum());nv=int(wall.sum())
                vmm3=float(abs(np.linalg.det(ct.affine[:3,:3])));vol=n*vmm3/1000
                np.testing.assert_allclose(vol,float(g['soft_volume_ml']),atol=1e-10,rtol=0)
                assert nv==int(g['wall_voxels'])
                xyz=np.column_stack(np.nonzero(wall));axes=z['axis_order'];ijk=np.zeros_like(xyz)
                for j,key in enumerate(('voxel_x','voxel_y','voxel_z')):ijk[:,axes[j]]=z[key][xyz[:,j]]
                # Geometry only. No interpolated tissue mask is used across CTs.
                src=nib.affines.apply_affine(np.linalg.inv(mi.affine)@ct.affine,ijk)
                inside=np.all((src>=-.5)&(src<np.asarray(mi.shape)-.5),axis=1)
                residual_in_wall=residual[wall];covered=int(np.count_nonzero(inside&residual_in_wall))
                measured=dict(muscle_voxels=None,other_soft_voxels=None,muscle_volume_ml=None,other_soft_volume_ml=None,
                    muscle_fraction_of_residual=None,other_soft_fraction_of_residual=None,muscle_fraction_of_fat_plus_residual=None,
                    other_soft_fraction_of_fat_plus_residual=None,h_muscle_mm=None,h_other_soft_mm=None)
                if usable:
                    cube=np.transpose(muscle,axes)[np.ix_(z['voxel_x'],z['voxel_y'],z['voxel_z'])]
                    nm=int(np.count_nonzero(residual&cube));no=n-nm;fatn=int(np.count_nonzero(wall&(labels==4)))
                    area=float(g['usable_projected_area_mm2'])
                    measured=dict(muscle_voxels=nm,other_soft_voxels=no,muscle_volume_ml=nm*vmm3/1000,other_soft_volume_ml=no*vmm3/1000,
                        muscle_fraction_of_residual=nm/n,other_soft_fraction_of_residual=no/n,muscle_fraction_of_fat_plus_residual=nm/(n+fatn),
                        other_soft_fraction_of_fat_plus_residual=no/(n+fatn),h_muscle_mm=nm*vmm3/area,h_other_soft_mm=no*vmm3/area)
                row=dict(participant=u,size_mm=size,variant='ap_w10_volume',side='right',
                    status='compatible_measured' if usable else 'not_comparable_different_CT_grid_and_source',
                    direct_static_grid_compatible=samegrid,source_CT_file_identical=samect,related_fat_files_identical=samefat,
                    dicom_patient_identity_directly_matched=identity[u]['association_verified'],
                    dicom_study_and_frame_matched=identity[u]['StudyInstanceUID'] and identity[u]['FrameOfReferenceUID'],
                    static_CT_exact_DICOM_slices=len(identity[u]['static_slice_checks']),
                    static_CT_mismatched_DICOM_slices=len(identity[u]['failed_static_slice_checks']),
                    phase00_exact_DICOM_slice_available=identity[u]['phase00_SOP_found'],
                    source_shape='x'.join(map(str,mi.shape)),static_shape='x'.join(map(str,ct.shape)),
                    source_spacing_mm=';'.join(map(str,nib.affines.voxel_sizes(mi.affine))),static_spacing_mm=';'.join(map(str,nib.affines.voxel_sizes(ct.affine))),
                    source_muscle_voxels=source_info['muscle_voxels'],source_muscle_volume_ml=source_info['muscle_volume_ml'],
                    source_muscle_fat_overlap_voxels=source_info['source_muscle_fat_overlap_voxels'],
                    residual_voxels=n,residual_volume_ml=vol,wall_voxels=nv,voxel_volume_mm3=vmm3,
                    unregistered_source_FOV_wall_voxels=int(inside.sum()),unregistered_source_FOV_wall_fraction=float(inside.mean()),
                    unregistered_source_FOV_residual_voxels=covered,unregistered_source_FOV_residual_fraction=covered/n,
                    source_FOV_is_not_registration_or_muscle_coverage=True,**measured,
                    fraction_denominator='old_residual_nonfat_soft_unless_fat_plus_residual_explicit',
                    six_compartment_direct_use_ready=usable,segmentation_status=manifest['status'],
                    automatic_labels_independently_validated=False,geometry_csv_sha256=GEOMETRY_SHA,
                    roi_sha256=sha(roi_path),muscle_sha256=source_info['muscle_sha256'],phase_ct_sha256=source_info['phase_ct_sha256'],
                    static_ct_sha256=source_info['static_ct_sha256'],code_sha256=HISTORICAL_PRODUCER_SHA)
                rows.append(row)
                print(u,size,row['status'],'FOV wall',round(row['unregistered_source_FOV_wall_fraction'],6),'residual',round(covered/n,6),flush=True)
        del muscle,fat
    rows.sort(key=lambda r:(r['participant'],r['size_mm']));assert len(rows)==8
    assert len({(r['participant'],r['size_mm'],r['variant']) for r in rows})==8
    frozen()
    target=HERE/'muscle_coverage.csv'
    saved=geo.readcsv(target);assert len(saved)==len(rows)
    for a,b in zip(rows,saved):
        for k,v in a.items():assert ('' if v is None else str(v))==b[k],k
    print('8 historical rows reproduced; both frozen CSV unchanged',flush=True)
    if not check:
        WORK.mkdir(parents=True,exist_ok=True)
        audit.update(current_csv_raw_sha256=sha(target),elapsed_s=time.monotonic()-started)
        geo.tf.write(WORK/'validation.local.json',audit)
    print('CSV SHA',sha(target),'elapsed_s',round(time.monotonic()-started,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
    parser.add_argument('--source-root',type=Path,default=geo.ROOT.parent/'Bitrix/ЭИТЛ/02 Big_data/3D')
    args=parser.parse_args();run(args.source_root,args.check)
