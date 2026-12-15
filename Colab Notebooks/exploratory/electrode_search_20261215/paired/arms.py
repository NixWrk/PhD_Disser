"""Spatial partition on the two reference meshes, using the existing CEM patches."""
import csv
from scipy.io import loadmat, savemat
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
import numpy as np
from run import (WORK, HERE, SAVED, PRIVATE, ROOT, sha, read, require, config, freeze, matlab)
from arm_materials import contact_faces


def stiffness(x, cells, weights):
    """P1 conductivity operator for a selected subset, in SI units."""
    ii, jj = np.indices((4,4))
    A = None
    for start in range(0,len(cells),50000):
        e = cells[start:start+50000]
        p,q,r,s = x[e].transpose(1,0,2)*.001
        v,w,u = q-p,r-p,s-p
        g = np.stack([np.cross(w,u),np.cross(u,v),np.cross(v,w)],axis=1)
        det = np.einsum("ni,ni->n",v,g[:,0])
        require(np.all(det>0),"reversed tetrahedra")
        g = np.concatenate([-g.sum(axis=1,keepdims=True),g],axis=1)
        a = (g@g.transpose(0,2,1))*(weights[start:start+len(e)]/(6*det))[:,None,None]
        c = coo_matrix((a.ravel(),(e[:,ii].ravel(),e[:,jj].ravel())),shape=(len(x),len(x))).tocsc()
        A = c if A is None else A+c
    require(A is not None and np.max(np.abs(A@np.ones(len(x))))<1e-10,"local assembly")
    return A


def make(job):
    subj=job['subject']
    name={'U1':'nik','U2':'georg'}[subj]
    audit=read(PRIVATE/(name+'.local.json'))
    folder=SAVED/name/'materials'
    cfg=read(folder/'preparation.local.json')['completed_geometry_settings']
    source=ROOT/cfg['body']['source_stl']
    require(sha(source)==cfg['body']['source_stl_sha256'], "outer surface")
    placement=source.parent/'contact_placement.local.json'
    joins=read(placement)['joins']
    mesh=loadmat(job['mesh'])
    x,e,b=mesh['nodes_mm'],mesh['elems']-1,mesh['boundary']-1
    f=loadmat(job['frac'])['fractions'][:,0]
    pads=contact_faces(folder,mesh,audit)
    contacts=np.array(audit['arm_lps_mm'])
    qc=read(folder.parent/'cem/cem_contacts_qc.local.json')
    entry=next(q for q in qc["scenarios"] if q["id"]=="L60_TT1x1_ttrkg")
    known={q['id']:q for q in entry['contacts']}
    extra=[k for k in known if k.startswith('arm') and k not in audit['arm_ids']]
    values={}
    for i,k in enumerate(audit['arm_ids']+extra):
        contact=known[k]
        require(contact['z_contact_ohm_m2']==.01, 'contact impedance')
        values['face'+str(i+1)]=b[np.asarray(contact['boundary_face_ids'])-1]+1
    values['narm']=len(audit['arm_ids'])+len(extra)
    values['arm_points']=contacts
    with (HERE.parent/'geometry'/'arm_materials.csv').open(encoding='utf-8') as fp:
        rows=[r for r in csv.DictReader(fp) if r['participant']==subj and r['q']=='4096']
    import pyvista as pv
    from landmarks import CFG
    rec,=[u for u in read(CFG)["subjects"] if u["subject_alias"]==name]
    bounds=[pv.read(p).bounds[:2] for p in (source, ROOT/rec["directory"]/"body.stl")]
    zone=np.zeros(len(e),np.uint8)
    for side,sign,t in [('R',-1,0),('L',1,1)]:
        k,=[c for c in cfg['synthetic_cylinders'] if c['direction']==sign]
        limit=max([sign*k['cut_x_mm']]+[sign*b0[t] for b0 in bounds])
        out=(sign*x[:,0]>limit)[e].all(axis=1)
        require(int(out.sum())==int(next(r for r in rows if r['side']==side)['whole_elements'])
                and np.all(f[out]==1), 'reference exterior')
        zone[out]=3
        join,=[j for j in joins if sign*j['x_mm']>0]
        # Include the 10 mm shoulder band medial to the true join, excluding the extension.
        inside=(sign*x[:,0]>=sign*join['x_mm']-10)&(np.linalg.norm(
                x[:,1:]-join['centre_yz_mm'],axis=1)<=join['radius_mm'])
        shoulder=inside[e].all(axis=1)&(~out)&(f>0)
        zone[shoulder]=4
    ids=np.flatnonzero(zone==3)
    distance,which=cKDTree(contacts).query(x[e[ids]].mean(1))
    zone[ids[distance<=15]]=np.where(np.isin(which[distance<=15],[0,3]),1,2)
    for i,verts in enumerate(pads):
        z=zone[np.isin(e,verts).any(axis=1)]
        require((z==(1 if i in (0,3) else 2)).all(),'touching elements not local')
    for count in range(1,5):
        sel=zone==count
        values[f'section{count}']=stiffness(x,e[sel],f[sel])
    values['zone']=zone
    values['counts']=np.bincount(zone,minlength=5)
    path=WORK/(subj+'_zones.mat')
    savemat(path,values)
    print(subj,values['counts'],flush=True)
    job.update(zones=str(path),zones_sha=sha(path),placement_file_sha=sha(placement))


def prepare():
    data=config()
    freeze(WORK/'control.local.json',data)
    for job in data['jobs']:
        make(job)
    f=WORK/'zones.local.json'
    freeze(f,data)
    return f


if __name__=="__main__":
    import sys
    p=WORK/'zones.local.json'
    if not p.exists():p=prepare()
    if '--prepare' not in sys.argv:
        matlab('arm_variation',p)
