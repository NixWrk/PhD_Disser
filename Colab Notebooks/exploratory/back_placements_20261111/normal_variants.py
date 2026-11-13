"""Repeat the prior 5/10/20 mm normal-neighbourhood check on the frozen arcs."""
import argparse
import sys
import nibabel as nib
import numpy as np
import trimesh
from prepare import HERE,ROOT,WORK,read,write,sha
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111'))
from geometry import profiles


def run(subject):
    planfile=WORK/subject/'plan.local.json';p=read(planfile);cfg=read(p['configuration_path'])
    oldfile=WORK/subject/'depth_maps.local.json';old=read(oldfile)
    for src in old['source_hashes']:assert sha(src['path'])==src['sha256']
    assert sha(p['native_body'])==p['native_body_sha256']
    surface=trimesh.load_mesh(p['native_body'],process=True)
    assert surface.is_winding_consistent and surface.volume>0
    image=nib.load(cfg['inputs']['masks']['lung']);labels=np.zeros(image.shape,np.uint8)
    for name,index in [('fat',4),('heart',3),('bone',2),('lung',1)]:
        current=nib.load(cfg['inputs']['masks'][name]);labels[np.asarray(current.dataobj)>0]=index
    result={}
    for side,trace in p['traces'].items():
        xyz=np.asarray(trace['xyz_lps_mm']);arc=np.asarray(trace['arc_offset_mm'])
        points=np.column_stack([np.interp(np.linspace(-70,70,57),arc,xyz[:,i]) for i in range(3)])
        result[side]={'10':old['line_profiles'][side]}
        for radius in [5,20]:result[side][str(radius)]=profiles(surface,image,labels,points,normal_radius_mm=radius)
    write(WORK/subject/'normal_variants.local.json',dict(subject=subject,line_profiles=result,
        source_hashes=[dict(path=str(planfile),sha256=sha(planfile)),dict(path=str(oldfile),sha256=sha(oldfile))],
        producer_sha256=sha(__file__)))
    print(subject,{side:{key:v['median_mm'] for key,v in values.items()} for side,values in result.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('subject',choices=['nik','georg']);run(parser.parse_args().subject)
