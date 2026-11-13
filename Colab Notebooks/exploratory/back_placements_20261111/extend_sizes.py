"""Extend the same posterior centre lines to 160/180/200 mm; preserve old runs."""
import numpy as np
import trimesh
from scipy.io import loadmat
from prepare import ROOT,PIPE,WORK,read,sha,write

def prepare_extended(subject):
    sub='refined2p12_r8' if subject=='nik' else 'refined2p12'
    oldpath=WORK/subject/sub/'plan.local.json';p=read(oldpath)
    out=WORK/subject/'extended_20261113'
    if (out/'plan.local.json').exists():raise FileExistsError(out)
    out.mkdir(exist_ok=True)
    native=trimesh.load_mesh(p['native_body'],process=True)
    assert sha(p['native_body'])==p['native_body_sha256']
    m=loadmat(p['mesh_path'],variable_names=['nodes_mm','boundary'])
    mesh=trimesh.Trimesh(m['nodes_mm'],m['boundary']-1,process=False)
    contacts=[];traces={}
    for side,old in p['traces'].items():
        xyz=np.array(old['xyz_lps_mm']);arc=np.array(old['arc_offset_mm'])
        assert np.all(np.diff(xyz[:,2])>0)
        # Extend only the ends: the original trace and its zero remain unchanged.
        before=np.arange(xyz[0,2]-60,xyz[0,2],1.)
        after=np.arange(xyz[-1,2]+1,xyz[-1,2]+61,1.)
        zz=np.r_[before,after]
        origins=np.column_stack([np.full(len(zz),old['original_target_x_mm']),np.full(len(zz),native.bounds[1,1]+10),zz])
        hit,ray,_=native.ray.intersects_location(origins,np.tile([0.,-1.,0.],(len(zz),1)),multiple_hits=True)
        assert len(np.unique(ray))==len(zz),'Extended line leaves body surface'
        ext=np.array([hit[ray==i][np.argmax(hit[ray==i,1])] for i in range(len(zz))])
        trace=np.vstack([ext[:len(before)],xyz,ext[len(before):]])
        newarc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(trace,axis=0),axis=1))]
        newarc-=newarc[len(before)];newarc+=arc[0]
        np.testing.assert_allclose(newarc[len(before):len(before)+len(xyz)],arc,atol=1e-10)
        assert newarc[0]<-100 and newarc[-1]>100
        traces[side]=dict(old,xyz_lps_mm=trace.tolist(),arc_offset_mm=newarc.tolist(),extension_rule='same constant X posterior-surface trace, same centre, arc length')
        for size in [160,180,200]:
            offsets=np.array([-size/2,-size/4,size/4,size/2]);points=np.column_stack([np.interp(offsets,newarc,trace[:,i]) for i in range(3)])
            projected,distance,_=mesh.nearest.on_surface(points)
            contacts.append(dict(id=f'{side}_L{size}',side=side,size_mm=size,centres_lps_mm=projected.tolist(),native_centres_lps_mm=points.tolist(),arc_offsets_mm=offsets.tolist(),projection_mm=distance.tolist(),roles=['I+','U+','U-','I-']))
    q=dict(p);q.pop('fraction_files',None)
    q.update(work=str(out),contacts=contacts,traces=traces,scenarios=[s for s in p['scenarios'] if s['name']=='base'],shared_sha256=sha(p['shared_file']),extension_parent_plan=str(oldpath),extension_parent_plan_sha256=sha(oldpath),extension_source_sha256=sha(__file__),extension_sizes_mm=[160,180,200],shared_material_matrices_reused_same_mesh=True)
    write(out/'plan.local.json',q)
    print(subject,'prepared',len(contacts),'contacts; max projection',max(max(c['projection_mm']) for c in contacts),flush=True)
def prepare_refinement(subject):
    """Start from the original mesh to avoid refining old small contacts twice."""
    p=read(WORK/subject/'plan.local.json')
    extended=read(WORK/subject/'extended_20261113/plan.local.json')
    out=WORK/subject/'extended_parent_20261113';out.mkdir(exist_ok=True)
    assert not (out/'plan.local.json').exists()
    old=read(extended['extension_parent_plan'])
    p.update(work=str(out),contacts=extended['contacts']+[c for c in old['contacts'] if c['size_mm']==140],
             traces=extended['traces'],scenarios=extended['scenarios'],
             extension_parent_plan=extended['extension_parent_plan'],
             extension_source_sha256=sha(__file__),extension_sizes_mm=[160,180,200],bridge_sizes_mm=[140])
    write(out/'plan.local.json',p)
    print(subject,'original mesh refinement plan with 140 mm bridge ready',flush=True)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('subject',choices=['nik','georg']);ap.add_argument('--refinement-parent',action='store_true');a=ap.parse_args()
    (prepare_refinement if a.refinement_parent else prepare_extended)(a.subject)
