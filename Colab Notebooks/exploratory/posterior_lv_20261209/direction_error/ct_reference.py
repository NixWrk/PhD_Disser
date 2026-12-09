"""Read existing CT images, DICOM headers and masks. Export anonymous aggregates only."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import mmap
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np
from scipy import ndimage
import pydicom

HERE = Path(__file__).resolve().parent
COLAB = HERE.parents[2]
MASTER = COLAB / "Отчёт_ГПХ_РНЦХ/execution_20261026/single_phase/ct_dataset/dataset.json"
FOCUS = [(0,9),(0,10),(0,11),(9,10),(10,11),(9,11),(0,3)]
TAGS = ["SOPInstanceUID","SeriesInstanceUID","FrameOfReferenceUID","Modality","Manufacturer",
        "ManufacturerModelName","SeriesNumber","Rows","Columns","PixelSpacing","ImageOrientationPatient",
        "ImagePositionPatient","NominalPercentageOfCardiacPhase","InstanceNumber","TriggerTime",
        0x00450010,0x00490010,0x0049100c,0x00451031,0x00451032]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(name,rows):
    if not rows:return
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf, list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)
    (HERE/("ct_"+name+".csv")).write_bytes(buf.getvalue().encode("utf-8"))


def headers(series,manifest,rows,copies):
    seed=next(series.glob("*.dcm"))
    series_uid=pydicom.dcmread(seed,stop_before_pixels=True,specific_tags=["SeriesInstanceUID"]).SeriesInstanceUID
    def one(path):
        d=pydicom.dcmread(path,stop_before_pixels=True,specific_tags=TAGS)
        if d.SeriesInstanceUID!=series_uid:return None
        assert d.Modality=="CT" and d.Manufacturer=="GE MEDICAL SYSTEMS"
        assert d[0x00450010].value=="GEMS_HELIOS_01" and d[0x00490010].value=="GEMS_CT_CARDIAC_001"
        return d
    paths=list(series.glob("*.dcm"))
    for folder in copies:paths.extend(folder.glob("*.307.*.dcm"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        found=[d for d in pool.map(one,sorted(paths)) if d is not None]
    unique={}
    for d in found:
        key=str(d.SOPInstanceUID)
        if key in unique:
            assert unique[key]==d, "Conflicting header copies for the same SOP instance"
        unique[key]=d
    data=list(unique.values())
    print("Physical phase-series instances",len(found),"unique",len(data),flush=True)
    assert len(data)==3072 and len({d.SeriesInstanceUID for d in data})==1
    assert len({d.FrameOfReferenceUID for d in data})==1
    series_uid=data[0].SeriesInstanceUID
    peaks,={tuple(float(v) for v in d[0x0049100c].value) for d in data}
    assert len(peaks)==3 and np.all(np.diff(peaks)>0)
    byphase=defaultdict(list)
    for d in data:byphase[float(d.NominalPercentageOfCardiacPhase)].append(d)
    assert len(byphase)==12 and len(set(d.SOPInstanceUID for d in data))==3072
    table=[];affines=[]
    for i,(p,r) in enumerate(zip(manifest["phases"],rows,strict=True)):
        value=float(p["dicom_phase_value"]); phase=byphase[value]; assert len(phase)==256
        assert p["phase_id"]==r["phase_id"]==f"phase_{i:02}" and value==r["nominal_phase_percent"]
        hashes=sorted(hashlib.sha256(str(d.SOPInstanceUID).encode()).hexdigest() for d in phase)
        assert hashes==p["source_sop_uid_sha256"]
        orient,={tuple(map(float,d.ImageOrientationPatient)) for d in phase}
        pixel,={tuple(map(float,d.PixelSpacing)) for d in phase}
        dims,={(int(d.Rows),int(d.Columns)) for d in phase}
        assert (*dims,len(phase))==tuple(p["shape"])
        assert sorted(int(d.InstanceNumber) for d in phase)==list(range(256*i+1,256*i+257))
        a,b=np.reshape(orient,(2,3));normal=np.cross(a,b)
        pos=np.asarray([d.ImagePositionPatient for d in phase],float)
        pos=pos[np.argsort(pos@normal)]
        steps=np.diff(pos,axis=0);assert np.allclose(steps,steps[0],rtol=0,atol=1e-5)
        A=np.eye(4);A[:3,:3]=np.column_stack([b*pixel[0],a*pixel[1],steps[0]])
        A[:3,3]=pos[0];affines.append(np.diag([-1,-1,1,1])@A)
        c=int(value//100);pct=value-100*c
        rr=1000*(peaks[c+1]-peaks[c]);after=rr*pct/100
        time=1000*(peaks[c]-peaks[0])+after
        res,={1000*float(d[0x00451032].value) for d in phase}
        hr,={float(d[0x00451031].value) for d in phase}
        assert c==r["cycle_index"] and pct==r["phase_percent"]
        assert np.allclose([rr,time,res],[r["rr_interval_ms"],r["time_from_first_r_ms"],r["temporal_resolution_ms"]],atol=1e-6,rtol=0)
        table.append(dict(phase_id=p["phase_id"],rr_number=c+1,nominal_percent=value,rr_percent=pct,
              rr_ms=rr,after_own_trigger_ms=after,from_first_trigger_ms=time,GE_resolution_ms=res,
              GE_image_hr_bpm=hr,slices=len(phase),matching_SOP_hashes=len(hashes),series_number=int(phase[0].SeriesNumber),
              model=phase[0].ManufacturerModelName,instance_min=min(int(d.InstanceNumber) for d in phase),
              instance_max=max(int(d.InstanceNumber) for d in phase),slices_with_TriggerTime=sum("TriggerTime" in d for d in phase)))
    assert np.all(np.diff([r["from_first_trigger_ms"] for r in table])>0)
    return table,affines,series_uid


def mask(path,affine,shape):
    im=nib.load(path)
    assert im.shape==shape and np.allclose(im.affine,affine,rtol=0,atol=1e-5)
    array=np.asanyarray(im.dataobj)
    assert array.min()==0 and array.max()==1 and np.issubdtype(array.dtype,np.integer)
    return array.astype(bool),im.header.get_xyzt_units()[0]


def metrics(arr,spacing,voxel_ml):
    # Clip dilations to the acquired field. Treat a boundary at the image edge
    # as unknown for erosion (no artificial external zero layer).
    indices=[np.flatnonzero(np.any(arr,axis=tuple(k for k in range(3) if k!=axis))) for axis in range(3)]
    roi=tuple(slice(max(0,ids[0]-2),min(n,ids[-1]+3)) for ids,n in zip(indices,arr.shape))
    crop=arr[roi]
    grid=np.stack(np.meshgrid(*([np.arange(-1,2)]*3),indexing="ij"),axis=-1)*spacing
    ball=(grid**2).sum(axis=-1)<=1.+1e-12
    lo=ndimage.binary_erosion(crop,structure=ball,border_value=1).sum()*voxel_ml
    hi=ndimage.binary_dilation(crop,structure=ball,border_value=0).sum()*voxel_ml
    planes=arr.sum(axis=(0,1))
    faces=[np.take(arr,i,axis=axis).sum() for axis in range(3) for i in (0,-1)]
    count=int(planes.sum())
    # Eight 0.625-mm source slices at each axial end, including the two edge slices.
    n=int(round(5/spacing[2]));assert np.isclose(n*spacing[2],5)
    central=planes[n:-n].sum()*voxel_ml
    return dict(voxels=count,volume_ml=count*voxel_ml,eroded_1mm_ml=float(lo),dilated_1mm_ml=float(hi),
        central_FOV_ml=float(central),lower_5mm_ml=float(planes[:n].sum()*voxel_ml),
        upper_5mm_ml=float(planes[-n:].sum()*voxel_ml),axial_first_voxels=int(planes[0]),axial_last_voxels=int(planes[-1]),
        axial_first_area_mm2=float(planes[0]*np.prod(spacing[:2])),axial_last_area_mm2=float(planes[-1]*np.prod(spacing[:2])),
        other_four_faces_voxels=int(sum(faces[:4])),first_occupied_slice=int(indices[2][0]+1),
        last_occupied_slice=int(indices[2][-1]+1)),planes


def volumes(derived,rows,affines):
    table=[];alts=[];slices=[]
    pilot=derived.parent/"pilot_blood_segmentation_12phase"/derived.name
    tech=pilot.parent/"pilot_technical_qc.csv"
    with tech.open(encoding="utf-8-sig") as f:
        candidates=[r for r in csv.DictReader(f) if r["subject_id"]==derived.name and r["structure"]=="left_ventricle_blood"]
    for i,(r,A) in enumerate(zip(rows,affines,strict=True)):
        phase=r["phase_id"];pv=r["provenance"];p0=pv["whole_heart"]
        ct=derived/"phases"/(phase+".nii.gz"); cim=nib.load(ct)
        assert sha(ct)==p0["ct_sha256_at_geometry_run"] and cim.header.get_xyzt_units()[0] in ("mm","unknown")
        assert np.allclose(cim.affine,A,atol=1e-5,rtol=0)
        af=cim.affine; shape=cim.shape;spacing=np.linalg.norm(af[:3,:3],axis=0)
        unit=abs(np.linalg.det(af[:3,:3]))/1000
        actual={}
        def add_alt(region,method,arr,file_hash="",status="automatic_same_series"):
            base=actual[region];v=int(arr.sum());common=int((arr&base).sum())
            alts.append(dict(phase_id=phase,region=region,method=method,scope=status,voxels=v,volume_ml=v*unit,
                    difference_from_primary_ml=(v-int(base.sum()))*unit,dice_to_primary=2*common/(v+int(base.sum())),
                    source_sha256=file_hash))
        for region,key in [("whole_heart","whole_heart_volume_mL"),("LV","LV_volume_mL")]:
            p=pv[region];rooted=Path(p["mask_relative_path"])
            assert rooted.parts[0]==derived.name
            f=derived.joinpath(*rooted.parts[1:]); digest=sha(f);assert digest==p["mask_sha256"]
            arr,units=mask(f,af,shape); actual[region]=arr
            met,planes=metrics(arr,spacing,unit)
            assert met["voxels"]==p["voxel_count"] and abs(met["volume_ml"]-r[key])<1e-8
            met.update(phase_id=phase,rr_number=r["cycle_index"]+1,rr_percent=r["phase_percent"],region=region,
                       mask_header_unit=units,voxel_mm3=1000*unit,source_sha256=digest,archived_ml=r[key])
            if region=="LV":met["outside_whole_ml"]=int((arr&~actual["whole_heart"]).sum())*unit
            table.append(met)
            for k,v in enumerate(planes):
                slices.append(dict(phase_id=phase,region=region,axial_slice_1based=k+1,voxels=int(v),volume_ml=int(v)*unit))
        for region,method,path in [
            ("LV","TS_v1_LV",derived/"automatic_masks"/phase/"heart_ventricle_left.nii.gz"),
            ("whole_heart","TS_v2_total_raw",derived/"automatic_masks_v2"/phase/"total_heart/heart.nii.gz")]:
            arr,_=mask(path,af,shape);add_alt(region,method,arr,sha(path))
        add_alt("LV","primary_LV_intersect_whole",actual["LV"]&actual["whole_heart"],status="derived_clipped_definition")
        union=actual["LV"].copy()
        for label in ("atrium_left","atrium_right","ventricle_right","myocardium"):
            part,_=mask(derived/"automatic_masks_v2"/phase/"heartchambers_highres"/("heart_"+label+".nii.gz"),af,shape)
            union |= part
        add_alt("whole_heart","TS_v2_four_pools_union_myocardium",union,status="different_structure_union_proxy")
        for pr in candidates:
            if pr["phase_id"]!=phase:continue
            f=pilot.parent/pr["mask_path"];digest=sha(f);assert digest==pr["mask_sha256"]
            arr,_=mask(f,af,shape);add_alt("LV","pilot_"+pr["candidate_id"],arr,digest,"dependent_on_primary_TS")
        print("Verified source masks",phase,flush=True)
    return table,alts,slices


def contrasts(table,alts):
    phases=sorted({r["phase_id"] for r in table}); result=[]; alt_delta=[]
    for region in ("whole_heart","LV"):
        base={r["phase_id"]:r for r in table if r["region"]==region}
        alternatives={(r["phase_id"],r["method"]):r["volume_ml"] for r in alts if r["region"]==region}
        pairs=sorted(set(FOCUS)|{(i,i+1) for i in range(len(phases)-1)})
        for i,j in pairs:
            a,b=(base[phases[k]] for k in (i,j))
            d=b["volume_ml"]-a["volume_ml"]
            common=[b[k]-a[k] for k in ("eroded_1mm_ml","volume_ml","dilated_1mm_ml")]
            low=b["eroded_1mm_ml"]-a["dilated_1mm_ml"]
            high=b["dilated_1mm_ml"]-a["eroded_1mm_ml"]
            result.append(dict(region=region,start=phases[i],end=phases[j],delta_end_minus_start_ml=d,
                 both_eroded_ml=common[0],both_dilated_ml=common[2],common_rule_sign_preserved=all(d*v>0 for v in common),
                 independent_min_ml=low,independent_max_ml=high,independent_sign_preserved=low*high>0,
                 central_FOV_delta_ml=b["central_FOV_ml"]-a["central_FOV_ml"]))
            for method in sorted({k[1] for k in alternatives}):
                if (phases[i],method) not in alternatives or (phases[j],method) not in alternatives:continue
                dx=alternatives[phases[j],method]-alternatives[phases[i],method]
                alt_delta.append(dict(region=region,start=phases[i],end=phases[j],method=method,
                                      primary_delta_ml=d,alternative_delta_ml=dx,sign_agrees=d*dx>0))
    return result,alt_delta


def spj_inventory(folder,uid):
    # Only ordinary embedded DICOM objects are classified. Native IPFFS
    # application annotations may exist outside them.
    out=[]
    for idx,path in enumerate(sorted(folder.glob("*.spj"))):
        groups=defaultdict(int);rejected=0
        with path.open("rb") as stream,mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as view:
            ofs=0
            while True:
                k=view.find(b"DICM",ofs)
                if k<0:break
                ofs=k+4
                if k<128:continue
                try:
                    d=pydicom.dcmread(io.BytesIO(view[k-128:k+131072]),stop_before_pixels=True,
                                      specific_tags=["Modality","SeriesInstanceUID","SOPClassUID","SeriesNumber"])
                    if not d.get("SeriesInstanceUID"):raise ValueError("no series")
                    groups[str(d.get("Modality")),str(d.get("SeriesNumber")),str(d.SeriesInstanceUID)==str(uid)]+=1
                except (ValueError,AttributeError,EOFError,struct.error):rejected+=1
        for (modality,number,match),n in sorted(groups.items()):
            out.append(dict(container=chr(65+idx),modality=modality,series_number=number,
                            same_series_as_dynamic=match,embedded_objects=n,rejected_signatures=rejected))
        if not groups:out.append(dict(container=chr(65+idx),embedded_objects=0,rejected_signatures=rejected))
    return out


def project_members(stream):
    """Read the directory and extent table of the observed IPFFS v1 project."""
    header=stream.read(32)
    assert header[:6]==b"IPFFS\x01"
    offset,length=struct.unpack_from(">QQ",header,16)
    assert stream.seek(0,2)==4112+offset+length
    stream.seek(4112+offset)
    index=io.BytesIO(stream.read(length))
    def number(fmt):
        return struct.unpack(fmt,index.read(struct.calcsize(fmt)))[0]
    def name():
        return index.read(number(">I")).decode("utf-16be")
    files={}
    def directory(parent):
        label=name()
        path="/".join(filter(None,[parent,label]))
        assert number(">I")==0
        for _ in range(number(">I")):
            directory(path)
        for _ in range(number(">I")):
            entry="/".join(filter(None,[path,name()]))
            files[entry]=number(">Q")
    directory("")
    count=number(">I")
    extents={}
    for key,flags,pos,size,tail in struct.iter_unpack(">QIQQQ",index.read(count*36)):
        assert flags==tail==0 and pos+size<=offset
        extents[key]=(4112+pos,size)
    assert len(files)==len(extents)==count and set(files.values())==set(extents)
    def member(path):
        pos,size=extents[files[path]]
        stream.seek(pos)
        return stream.read(size)
    return member


def native_mask(data):
    """Decode alternating x runs; validate background counts at slice and volume level."""
    nx,ny,nz=struct.unpack_from("<3I",data,12)
    assert (nx,ny,nz)==(512,512,209)
    out=np.zeros((nz,ny,nx),bool)
    off=132
    for iz,plane in enumerate(out):
        z,rows,size,_,background_count,_=struct.unpack_from("<6I",data,off)
        assert z==iz and rows==ny
        runs=np.frombuffer(data,"<u2",count=size//2,offset=off+24).tolist()
        off+=24+size
        j=0
        for iy,line in enumerate(plane):
            y,background=runs[j:j+2]
            assert y==iy and background in (0,1)
            j+=2
            x=0
            while x<nx:
                length=runs[j];j+=1
                assert 0<length<=nx-x
                if not background:line[x:x+length]=True
                x+=length
                background=1-background
        assert j==len(runs) and nx*ny-int(plane.sum())==background_count
    assert off==len(data) and out.size-int(out.sum())==struct.unpack_from("<Q",data,36)[0]
    return out


def native_review(path,derived,manifest,rows):
    summary=[]
    with path.open("rb") as stream:
        get=project_members(stream)
        root=ET.fromstring(get("project.xml"))
        series,=ET.fromstring(get("DICOM/DICOM.xml")).findall(".//Series")
        uids={hashlib.sha256(e.attrib["UID"].encode()).hexdigest() for e in series.findall("Image")}
        expected={h for p in manifest["phases"] for h in p["source_sop_uid_sha256"]}
        assert uids==expected and len(uids)==3072
        assert len(root.findall("segmentation"))==len(rows)==12
        for ref in root.findall("segmentation"):
            assert ref.attrib["series_uid"]==series.attrib["UID"]
            idx=int(ref.attrib["phase"]);row=rows[idx];phase=row["phase_id"]
            location=ref.attrib["path"];doc=ET.fromstring(get(location))
            assert int(doc.attrib["phase"])==idx and doc.attrib["name"]==series.attrib["UID"]
            seg,=doc.findall("segmentation");obj=seg.find("structure");queue=obj.find("edit_undo_queue")
            branch=location.rsplit("/",1)[0]+"/"+seg.attrib["path"]+"/"
            payload=get(branch+queue.attrib["mask_file"])
            arr=native_mask(payload)
            mat=np.empty((4,4))
            for item in doc.findall("matrix/item"):
                mat[int(item.get("row")),int(item.get("column"))]=float(item.get("value"))
            step,=set(mat[:3,:3].diagonal());assert step==0.765625
            ras=np.diag([-1,-1,1,1])@mat
            ct=nib.load(derived/"phases"/(phase+".nii.gz"))
            transform=np.linalg.solve(ct.affine,ras)
            assert np.allclose(transform[:3,:3],[[0,1,0],[1,0,0],[0,0,step/.625]],atol=1e-5)
            assert np.max(np.abs(transform[:2,3]))<0.001
            zs=np.rint(transform[2,3]+transform[2,2]*np.arange(arr.shape[0])).astype(int)
            assert zs.min()>=0 and zs.max()<ct.shape[2]
            vox=int(arr.sum())
            entry=dict(project_phase_index=idx,paired_phase_id_by_ordinal=phase,matched_series_SOPs=len(uids),
                       label=obj.findtext("name"),imported=obj.findtext("imported"),undo_index=queue.get("next_undo_index"),
                       mask_sha256=hashlib.sha256(payload).hexdigest(),native_isotropic_mm=step,voxels=vox,
                       native_region_ml=vox*step**3/1000,upper_axial_face_mm2=int(arr[-1].sum())*step**2)
            for region in ("whole_heart","LV"):
                relative=Path(row["provenance"][region]["mask_relative_path"])
                im=nib.load(derived.joinpath(*relative.parts[1:]))
                sample=np.moveaxis(np.asanyarray(im.dataobj)[:,:,zs],2,0)
                common=int(np.count_nonzero(sample & arr));ref_vox=int(sample.sum())
                entry[region+"_fraction_covered_on_native_grid"]=common/ref_vox
                entry["native_fraction_inside_"+region]=common/vox
                entry["dice_"+region+"_on_native_grid"]=2*common/(vox+ref_vox)
            summary.append(entry)
    assert sorted(e["project_phase_index"] for e in summary)==list(range(12))
    return sorted(summary,key=lambda e:e["project_phase_index"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--derived",type=Path,required=True,help="Participant directory containing phases and products_v2")
    ap.add_argument("--dicom",type=Path,required=True,help="Dynamic series 307")
    ap.add_argument("--dicom-copy",type=Path,action="append",default=[],help="Additional original CT export directory (series 307)")
    ap.add_argument("--spj-dir",type=Path,help="Optional Inobitec container directory")
    ap.add_argument("--native-spj",type=Path,help="Original dynamic IPFFS project with intact extent table")
    args=ap.parse_args()
    rows=sorted((r for r in read(MASTER)["rows"] if r["subject_id"]==args.derived.name),key=lambda r:r["phase_id"])
    manifest=args.derived/"phases/conversion_manifest.json"
    assert len(rows)==12 and all(r["provenance"]["whole_heart"]["conversion_manifest_sha256"]==sha(manifest) for r in rows)
    assert [r["phase_id"] for r in rows if r["is_subject_anchor"]]==["phase_00"]
    timing,affines,uid=headers(args.dicom,read(manifest),rows,args.dicom_copy)
    save("dicom_phases",timing)
    print("Verified 3072 DICOM headers",flush=True)
    table,alts,slices=volumes(args.derived,rows,affines)
    ds,ads=contrasts(table,alts)
    for name,data in [("volumes",table),("alternatives",alts),("slices",slices),("contrasts",ds),("alternative_contrasts",ads)]:
        save(name,data)
    if args.spj_dir:save("inobitec_inventory",spj_inventory(args.spj_dir,uid))
    if args.native_spj:save("inobitec_native",native_review(args.native_spj,args.derived,read(manifest),rows))
