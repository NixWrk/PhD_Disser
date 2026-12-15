"""Finite electrodes on the original boundary. Integrate partially covered P1 triangles."""
import sys
import csv
import numpy as np
from pathlib import Path
from scipy.io import savemat,loadmat
from scipy.spatial import cKDTree
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon
from run import WORK,PRIVATE,HERE,read,sha,freeze,require,check_reference

AREA=np.pi*2.5**2
ZC=.01
DIMS=128
MASS=(np.ones((3,3))+np.eye(3))/12


def disk(x,b,tree,rmax,centre,segments=DIMS,radius=2.5):
    # In each face use the intersection with a ball. Its radius is adjusted to preserve disk area.
    # Choose the polygon orientation from the face normal, invariant under subdivision.
    face_ids=tree.query_ball_point(centre,radius+rmax)
    tri=x[b[face_ids]]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    heights=np.einsum('ij,ij->i',tri[:,0]-centre,normal)
    angle=np.arange(segments)*(2*np.pi/segments)
    circle=np.stack([np.cos(angle),np.sin(angle)],axis=1)
    mass=[]; faces=[];polys=[]
    for i in np.flatnonzero(abs(heights)<radius):
        h,n=heights[i],normal[i]
        origin=centre+h*n
        axis=np.eye(3)[np.argmin(np.abs(n))]
        u=np.cross(n,axis);u/=np.linalg.norm(u)
        frame=np.array([u,np.cross(n,u)])
        coords=(tri[i]-origin)@frame.T
        polygon=Polygon(coords).intersection(Polygon(circle*np.sqrt(radius**2-h*h)))
        if polygon.area < 1.e-11:continue
        vs=np.array(polygon.exterior.coords)[:-1]
        lam=np.column_stack([vs,np.ones(len(vs))])@np.linalg.inv(np.column_stack([coords,np.ones(3)]))
        require(np.min(lam)>-1e-8,'barycentric weights')
        indices=np.array([[0,k,k+1] for k in range(1,len(vs)-1)])
        A=vs[indices[:,1]]-vs[0];B=vs[indices[:,2]]-vs[0]
        area=abs(A[:,0]*B[:,1]-A[:,1]*B[:,0])/2
        w=lam[indices]
        mass.append(np.einsum("a,aji,jk,akl->il",area,w,MASS,w))
        faces.append(face_ids[i]);polys.append(vs@frame+origin)
    require(faces,'empty support')
    faces=np.asarray(faces)
    local,ids=np.unique(b[faces],return_inverse=True)
    ids=ids.reshape(-1,3)
    mat=coo_matrix((np.asarray(mass).ravel(),(np.repeat(ids,3,axis=1).ravel(),
                  np.tile(ids,(1,3)).ravel())), shape=(len(local),)*2).tocsc()
    require(connected_components(mat,directed=False)[0]==1,'disjoint patch')
    centre_fem=x[local].T@np.asarray(mat.sum(1)).ravel()/mat.sum()
    require(np.max(abs((mat-mat.T).data),initial=0)<1.e-10,'mass symmetry')
    return local,mat.toarray(),centre_fem,polys


def job_info(subject,level):
    name={'U1':'nik','U2':'georg'}[subject]
    audit=read(PRIVATE/(name+'.local.json'))
    j,=[a for a in read(WORK/'zones.local.json')['jobs'] if a['subject']==subject]
    check_reference(name,audit['source_lps_mm'],audit['arm_lps_mm'],audit['roles'])
    folder=WORK/f'{subject}_L{level}'
    folder.mkdir(exist_ok=True)
    path=folder/'mesh.mat' if level else Path(j['mesh'])
    require(sha(path)==(read(folder/'ready.json')['sha'] if level else j['mesh_sha']),'wrong boundary')
    return folder,j,path,audit


def prepare(subject,level):
    folder,job,path,audit=job_info(subject,level)
    m=loadmat(path,variable_names=['nodes_mm','boundary','face_id'])
    x,b=m['nodes_mm'],m['boundary']-1
    bary=x[b].mean(axis=1)
    tree=cKDTree(bary)
    rmax=float(np.linalg.norm(x[b]-bary[:,None,:],axis=2).max())
    raw=np.array(audit['source_lps_mm'])
    projected=np.array(audit['reference_closest_mm'])
    schemes=[j for j in range(2,8) if not (subject=='U1' and j==3)]
    payload={'schemes':np.array(schemes),'zc':ZC}
    arm=loadmat(job['zones'])
    direct=loadmat(job['mesh'],variable_names=['boundary'])['boundary']
    fid=(m['face_id'].ravel()-1 if level else np.arange(len(b)))
    payload['narm']=arm['narm']
    vertices={}
    face_num={tuple(f):i for i,f in enumerate(direct)}
    for g in range(1,int(arm['narm'].item())+1):
        ids=[face_num[tuple(f)] for f in arm['face'+str(g)]]
        vertices[g]=b[np.isin(fid,ids)]
        require(len(vertices[g])>0,'missing arm face')
        payload['face'+str(g)]=vertices[g]+1
    arm_nodes=set(np.vstack(list(vertices.values())).ravel())
    reports=[];polys={}
    for s in schemes:
        used=set(arm_nodes)
        for k,role in enumerate(['I+','V+','V-','I-']):
            pos=4*(s-2)+k
            def evaluate(r):
                return disk(x,b,tree,rmax,projected[pos],radius=r)
            initial=evaluate(2.5)[1].sum()
            radius=brentq(lambda r:evaluate(r)[1].sum()-AREA,1.8,3.2,xtol=1.e-6)
            a,mat,center,polygons=evaluate(radius)
            area=float(mat.sum())
            delta=float(np.linalg.norm(center-projected[pos]))
            transfer=float(np.linalg.norm(center-raw[pos]))
            require(abs(area/AREA-1)<.1 and delta<.75, f'bad TEPC {s} {role} area {area} displacement {delta}')
            require(used.isdisjoint(a), f'node overlap {s} {role}')
            used.update(a)
            payload[f'nodes{s}_{k+1}']=a+1
            payload[f'mass{s}_{k+1}']=mat*1.e-6/ZC
            reports.append(dict(subject=subject,level=level,tepc=s,role=role,area_mm2=area,
                                nodes=len(a),offset_mm=delta,raw_to_patch_mm=transfer,
                                support_radius_mm=radius,initial_mm2=initial))
            polys[f'{s}_{k+1}']=[v.tolist() for v in polygons]
    dst=folder/'pads.mat'
    savemat(dst,payload)
    freeze(folder/'outlines.local.json',polys)
    info=dict(subject=subject,level=level,path=str(path),mesh_sha=sha(path),pads=str(dst),
              pads_sha=sha(dst),job=job,contacts=reports,segments=DIMS,placement=job['placement'])
    freeze(folder/'pads.json',info)
    print(subject,level,len(reports),'contacts',min(p['area_mm2'] for p in reports),
          max(p['area_mm2'] for p in reports),max(p['offset_mm'] for p in reports),flush=True)


if __name__=='__main__':
    for s in sys.argv[1:]:
        person,n=s.split(':')
        if not (WORK/f'{person}_L{n}/pads.json').exists():
            prepare(person,int(n))
