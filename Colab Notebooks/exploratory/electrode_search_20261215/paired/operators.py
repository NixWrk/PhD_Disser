"""Piecewise P1 assembly on nested tetrahedra with the frozen regional labels."""
import sys
import time
from pathlib import Path
import numpy as np
from scipy.io import savemat,loadmat
from arms import stiffness
from run import WORK,HERE,read,sha,freeze,require
from pads import prepare


def parent_map(case,mesh):
    """Recover immediate parents by ordered child volumes. Check against stored coarse IDs."""
    sub=case['subject']
    folder=WORK/f'{sub}_L1'
    path=folder/'mesh.mat'
    require(sha(path)==read(folder/'ready.json')['sha'],'mesh L1')
    previous=loadmat(path)
    sys.path.insert(0,str(HERE.parents[3]/'MATLAB_TRKG4_real_subjects/tools'))
    from georg_mesh_quality import volumes
    x=mesh['nodes_mm']
    x0=previous['nodes_mm']
    require(np.array_equal(x[:len(x0)],x0),'original vertices')
    e0=previous['elems']-1
    e1=mesh['elems']-1
    # refine_local emits all children of a parent consecutively in parent order.
    v0=volumes(x0,e0)
    v1=volumes(x,e1)
    require(min(v0.min(),v1.min())>0,'nonpositive volume')
    # Do not let accumulated whole-body roundoff exceed the volumes of tiny children.
    # Work within each common ancestor of L0 separately, with no change of tolerance.
    p0=previous['parent'].ravel()-1
    p1=mesh['parent'].ravel()-1
    require(np.all(p0[1:]>=p0[:-1]) and np.all(p1[1:]>=p1[:-1]),'parent order')
    start0=np.r_[0,np.cumsum(np.bincount(p0))]
    start1=np.r_[0,np.cumsum(np.bincount(p1))]
    ids=start0[p1]
    for k in np.flatnonzero(np.diff(start0)>1):
        a,b=start0[k:k+2]
        lo,hi=start1[k:k+2]
        ids[lo:hi]=a+np.searchsorted(np.cumsum(v0[a:b]),
                                    np.cumsum(v1[lo:hi])-.5*v1[lo:hi])
    require(ids.min()==0 and ids.max()==len(v0)-1,'bounds')
    np.testing.assert_allclose(np.bincount(ids,weights=v1),v0,rtol=1.e-10,atol=1.e-10)
    require(np.array_equal(previous['parent'].ravel()[ids],mesh['parent'].ravel()),'base lineage')
    changed=np.flatnonzero(np.any(e1!=e0[ids],axis=1))
    for block in range(0,len(changed),50000):
        ix=changed[block:block+50000]
        t=x0[e0[ids[ix]]]
        coords=(x[e1[ix]]-t[:,:1])@np.linalg.inv(t[:,1:]-t[:,:1])
        require(coords.min()>-1.e-7 and coords.sum(axis=-1).max()<1.0000001,'child not in parent')
    return previous,ids


def build(folder,case,variant):
    dest=folder/f'parts_{variant}.mat'
    marker=dest.with_suffix('.json')
    job=case['job']
    path=Path(case['path'])
    require(sha(path)==case['mesh_sha'],'mesh changed')
    if marker.is_file():
        prior=read(marker)
        require(sha(dest)==prior['sha'] and prior['mesh']==case['mesh_sha'],'operator hash')
        return dest
    tic=time.perf_counter()
    require(variant in ('inherit','low','fresh'),'unknown integration')
    which='frac_low' if variant=='low' else 'frac'
    for k in ('zones',which):
        require(sha(Path(job[k]))==job[k+'_sha'], k)
    mesh=loadmat(path)
    x,e=mesh['nodes_mm'],mesh['elems']-1
    idx=mesh['parent'].ravel()-1
    zone=loadmat(job['zones'],variable_names=['zone'])['zone'].ravel()[idx]
    f=loadmat(job[which],variable_names=['fractions'])['fractions'][idx]
    if variant=='inherit' and case['level']==2:
        previous,lineage=parent_map(case,mesh)
        prior=loadmat(job[which],variable_names=['fractions'])['fractions'][previous['parent'].ravel()-1]
        prior[previous['changed'].ravel()-1]=previous['frac']
        f=prior[lineage]
        del previous,prior
    if variant!='inherit':
        changed=mesh['changed'].ravel()-1
        f[changed]=mesh['low' if variant=='low' else 'frac']
    require((f>=0).all() and (f.sum(1)==1).all(), 'fraction partition')
    require(np.all(f[np.isin(zone,[1,2,3]),0]==1),'non-soft voxels in fixed arm extension')
    del mesh
    parts={}
    for k in range(1,10):
        w=f[:,max(k-5,0)]
        ids=(w>0)
        if k<=5:
            ids&=(zone==(k if k<5 else 0))
        K=stiffness(x,e[ids],w[ids])
        require(K.shape==(len(x),len(x)) and np.max(np.abs((K-K.T).data),initial=0)<1.e-10,'operator')
        parts[f'k{k}']=K
        print(folder.name,variant,k,int(ids.sum()),round(time.perf_counter()-tic,1),flush=True)
    savemat(dest,parts)
    freeze(marker,dict(sha=sha(dest),mesh=case['mesh_sha'],variant=variant,zone=job['zones_sha'],
                       units='m',n_nodes=len(x),n_elements=len(e),fraction_source=job[which+'_sha']))
    return dest


if __name__=='__main__':
    for text in sys.argv[1:]:
        sub,l,mode=text.split(':')
        folder=WORK/f'{sub}_L{l}'
        if not (folder/'pads.json').is_file():prepare(sub,int(l))
        print(build(folder,read(folder/'pads.json'),mode),flush=True)
