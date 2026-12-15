"""Refine only the displayed electrode neighbourhoods. Preserve the full parent surface."""
import sys
import time
import numpy as np
from scipy.io import savemat,loadmat
from pathlib import Path
from run import WORK,ROOT,PRIVATE,SAVED,read,sha,freeze,require,check_reference

sys.path.insert(0,str(ROOT/'tools'))
sys.path.insert(0,str(ROOT/'MATLAB_TRKG4_real_subjects/tools'))
import ct_fem_core as core
from georg_quality_selected_refinement import select_parents,refine_screened,boundary_identity
from georg_mesh_quality import volumes


def refine(subj,levels):
    name={'U1':'nik','U2':'georg'}[subj]
    placement=read(PRIVATE/(name+'.local.json'))
    j,=[a for a in read(WORK/'zones.local.json')['jobs'] if a['subject']==subj]
    check_reference(name,placement['source_lps_mm'],placement['arm_lps_mm'],placement['roles'])
    require(sha(Path(j["mesh"]))==j["mesh_sha"]==placement["mesh.mat"],'mesh')
    require(sha(Path(j["zones"]))==j['zones_sha'],'regions')
    m=loadmat(j["mesh"])
    x,e,b=m["nodes_mm"],m["elems"]-1,m['boundary']-1
    parent0=e
    face_id=np.arange(len(b))
    parent=np.arange(len(e))
    guides=np.array(placement["reference_closest_mm"])
    if subj=='U1':
        guides=np.delete(guides,np.arange(4,8),axis=0)
    arms=np.array(placement['arm_lps_mm'])
    cfg=read(SAVED/name/'materials/preparation.local.json')
    require(sha(SAVED/name/'materials/preparation.local.json')==placement['preparation'],'inputs')
    cfg=cfg['configuration']
    require(sha(Path(cfg['inputs']['ct']))==placement['ct'],'CT')
    ct,hu,masks,labels,_=core.load_inputs(cfg)
    del hu,masks
    for level in range(1,levels+1):
        tic=time.perf_counter()
        folder=WORK/f'{subj}_L{level}'
        folder.mkdir(exist_ok=True)
        path=folder/'mesh.mat'
        if (folder/'ready.json').is_file():
            require(sha(path)==read(folder/'ready.json')['sha'],'mesh checkpoint')
            r=loadmat(path)
            x,e,b,parent,face_id=(r["nodes_mm"],r["elems"]-1,r["boundary"]-1,
                                   r['parent'].ravel()-1,r['face_id'].ravel()-1)
            continue
        rt,ra=[(9.,6.),(5.,4.),(3.5,3.)][level-1]
        selected=select_parents(x,e,guides,rt)|select_parents(x,e,arms,ra)
        print(subj,level,'selected',selected.sum(),flush=True)
        attempt=folder/str(time.time_ns());attempt.mkdir()
        result,qc,_,hist=refine_screened(x,e,b,selected,attempt,1200000,promotion_rounds=12,max_promoted=10000)
        xx,ee,bb,ep,bp=result[:5]
        shape=boundary_identity(x,b,xx,bb,bp)
        require(np.array_equal(xx[:len(x)],x),'parent vertices')
        prev=volumes(x,e)
        np.testing.assert_allclose(np.bincount(ep,weights=volumes(xx,ee),minlength=len(e)),prev,rtol=1e-10,atol=1e-10)
        parent,face_id=parent[ep],face_id[bp]
        x,e,b=xx,ee,bb
        changed=np.flatnonzero(np.any(e!=parent0[parent],axis=1))
        print(subj,level,len(x),'nodes',len(changed),'CT remap',flush=True)
        frac,_,meta=core.integrate_materials(x,e[changed],labels,ct.affine)
        savemat(path,dict(nodes_mm=x,elems=e+1,boundary=b+1,parent=parent+1,face_id=face_id+1,
                          changed=changed+1,frac=frac[4096],low=frac[1024]))
        info=dict(sha=sha(path),nodes=len(x),elements=len(e),changed=len(changed),r_chest_mm=rt,
                  r_arms_mm=ra,quality=qc,surface=shape,attempts=len(hist),parent_sha=j['mesh_sha'],
                  placement=j['placement'],soft_rois='inherit labels, remap CT fractions',level=level)
        freeze(folder/'ready.json',info)
        print(subj,level,'ready',round(time.perf_counter()-tic,1),'s',flush=True)


if __name__=='__main__':
    refine(sys.argv[1],int(sys.argv[2]))
