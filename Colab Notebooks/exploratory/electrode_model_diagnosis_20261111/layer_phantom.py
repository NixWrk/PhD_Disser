"""Controlled flat-surface FEM: isolate thickness variation and fat distribution.

CT-derived one-dimensional profiles are extruded across width. This is a
synthetic isolation experiment, not a second individual anatomical model.
"""
import argparse
import itertools
import numpy as np
import gmsh
from scipy.io import savemat,loadmat
from scipy.stats import qmc
from common import ROOT,PIPE,WORK,read,write,sha


def mesh(folder,R=400.,scale=1.):
    folder.mkdir(parents=True,exist_ok=True);file=folder/'mesh.mat'
    if file.exists():return
    centers=sorted({p for size in [60,100,140] for p in [-size/2,-size/4,size/4,size/2]})
    gmsh.initialize();gmsh.option.setNumber('General.Terminal',0);gmsh.model.add('controlled_layers')
    box=gmsh.model.occ.addBox(-R,-R,0,2*R,2*R,R)
    disks=[gmsh.model.occ.addDisk(x,0,0,2.5,2.5) for x in centers]
    gmsh.model.occ.fragment([(3,box)],[(2,t) for t in disks]);gmsh.model.occ.synchronize()
    tags=[]
    for x in centers:
        candidates=[tag for dim,tag in gmsh.model.getEntities(2)
            if abs(gmsh.model.occ.getMass(2,tag)-np.pi*2.5**2)<1e-5 and
            np.linalg.norm(np.array(gmsh.model.occ.getCenterOfMass(2,tag))-[x,0,0])<1e-5]
        assert len(candidates)==1,(x,candidates);tags.append(candidates[0])
    points=[gmsh.model.occ.addPoint(x,0,0) for x in centers];gmsh.model.occ.synchronize()
    distance=gmsh.model.mesh.field.add('Distance');gmsh.model.mesh.field.setNumbers(distance,'PointsList',points)
    threshold=gmsh.model.mesh.field.add('Threshold')
    for key,value in [('InField',distance),('SizeMin',.5*scale),('SizeMax',40*scale),('DistMin',3),('DistMax',70)]:gmsh.model.mesh.field.setNumber(threshold,key,value)
    region=gmsh.model.mesh.field.add('Box')
    for key,value in [('VIn',3*scale),('VOut',40*scale),('XMin',-100),('XMax',100),('YMin',-70),('YMax',70),('ZMin',0),('ZMax',90),('Thickness',25)]:gmsh.model.mesh.field.setNumber(region,key,value)
    minimum=gmsh.model.mesh.field.add('Min');gmsh.model.mesh.field.setNumbers(minimum,'FieldsList',[threshold,region]);gmsh.model.mesh.field.setAsBackgroundMesh(minimum)
    for key,value in [('Mesh.MeshSizeFromPoints',0),('Mesh.MeshSizeFromCurvature',0),('Mesh.MeshSizeExtendFromBoundary',0),('Mesh.Algorithm3D',1),('Mesh.OptimizeNetgen',1),('General.NumThreads',3)]:gmsh.option.setNumber(key,value)
    gmsh.model.mesh.generate(3);gmsh.model.mesh.optimize('Netgen')
    node_tags,flat,_=gmsh.model.mesh.getNodes();nodes=flat.reshape(-1,3);lookup=np.full(int(node_tags.max())+1,-1,dtype=np.int64);lookup[node_tags]=np.arange(len(nodes))
    element_tags,conn=gmsh.model.mesh.getElementsByType(4);tets=lookup[conn.reshape(-1,4)]
    # Geometric quality uses the same invariant definition as the CT work.
    vertices=nodes[tets];v=vertices[:,1:]-vertices[:,:1];det=np.linalg.det(v)
    flip=det<0;tets[flip,1],tets[flip,2]=tets[flip,2].copy(),tets[flip,1].copy();volume=abs(det)/6
    edges=np.stack([vertices[:,i]-vertices[:,j] for i,j in itertools.combinations(range(4),2)],axis=1)
    mean_ratio=12*(3*volume)**(2/3)/(edges**2).sum(axis=(1,2));condition=np.linalg.cond(v)
    assert min(mean_ratio)>=.01 and max(condition)<=10000 and min(volume)>0,(min(mean_ratio),max(condition))
    faces=[];qc=[]
    for x,tag in zip(centers,tags):
        _,f=gmsh.model.mesh.getElementsByType(2,tag);f=lookup[f.reshape(-1,3)];faces.append(f+1)
        a=nodes[f];area=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)/2
        center=np.sum(a.mean(axis=1)*area[:,None],axis=0)/sum(area)
        qc.append(dict(x_mm=x,area_mm2=float(sum(area)),area_relative_error=float(abs(sum(area)/(np.pi*2.5**2)-1)),centroid_error_mm=float(np.linalg.norm(center-[x,0,0])),extent_mm=float(np.linalg.norm(a-[x,0,0],axis=2).max())))
    assert max(r['area_relative_error'] for r in qc)<.1 and max(r['centroid_error_mm'] for r in qc)<.75 and max(r['extent_mm'] for r in qc)<3.5
    _,boundary=gmsh.model.mesh.getElementsByType(2);boundary=lookup[boundary.reshape(-1,3)]
    cell=np.empty((1,len(faces)),object)
    for i,f in enumerate(faces):cell[0,i]=f
    savemat(file,dict(nodes_mm=nodes,elems=tets+1,boundary=boundary+1,contact_faces=cell,contact_x_mm=centers),do_compression=False)
    gmsh.finalize();write(folder/'mesh_qc.local.json',dict(nodes=len(nodes),tetrahedra=len(tets),minimum_mean_ratio=float(min(mean_ratio)),maximum_edge_condition=float(max(condition)),contacts=qc,R_mm=R,scale=scale,mesh_sha256=sha(file)))
    print('PHANTOM MESH',len(nodes),len(tets),flush=True)


def prepare(folder,subjects=('nik','georg')):
    data=loadmat(folder/'mesh.mat');nodes=data['nodes_mm'];tets=data['elems'].astype(np.int64)-1
    cuts=np.sort(qmc.Sobol(3,scramble=True,seed=20261008).random_base2(10),axis=1)
    bary=np.diff(np.c_[np.zeros(len(cuts)),cuts,np.ones(len(cuts))],axis=1)
    vertices=nodes[tets];jobs=[]
    for subject in subjects:
        for side in ['right','left']:
            source=WORK/f'{subject}_{side}_plane.npz';d=np.load(source);s=d['arc_offset_mm'];h=d['h_plane_mm'];depth=d['ray_depth_mm']
            fat=((d['ray_tissue']==4)&(depth[None,:]<h[:,None])).sum(axis=1)*.5
            h0=float(np.trapezoid(h,s)/(s[-1]-s[0]));f0=float(np.trapezoid(fat,s)/(s[-1]-s[0]))
            for structure in ['constant','variable_h','variable_h_fat']:
                out=folder/f'{subject}_{side}_{structure}';out.mkdir(exist_ok=True)
                def profile(x,values,mean):
                    val=np.interp(x,s,values);a=np.clip((abs(x)-70)/30,0,1);return mean+(val-mean)*(.5+.5*np.cos(np.pi*a))
                def heights(x):
                    hh=np.full(x.shape,h0) if structure=='constant' else profile(x,h,h0)
                    ff=profile(x,fat,f0) if structure=='variable_h_fat' else np.full(x.shape,f0)
                    return hh,ff
                # Conservative bounds include every profile sample between vertex extrema.
                lo=vertices[:,:,0].min(1);hi=vertices[:,:,0].max(1)
                # Only cells entirely outside the vertical range of either interface are certified.
                hm=max(h.max(),h0);fm=max(fat.max(),f0);hmin=min(h.min(),h0);fmin=min(fat.min(),f0)
                zlo=vertices[:,:,2].min(1);zhi=vertices[:,:,2].max(1)
                labels=np.full(len(tets),-1);labels[zhi<fmin]=2;labels[zlo>=hm]=1;labels[(zlo>=fm)&(zhi<hmin)]=0
                mixed=np.flatnonzero(labels<0);fractions={q:np.eye(3)[np.maximum(labels,0)] for q in [256,1024]}
                for start in range(0,len(mixed),256):
                    ids=mixed[start:start+256];xyz=np.einsum('qj,bjk->bqk',bary,vertices[ids],optimize=True);hh,ff=heights(xyz[:,:,0])
                    lab=np.where(xyz[:,:,2]>=hh,1,np.where(xyz[:,:,2]<ff,2,0))
                    for q in fractions:fractions[q][ids]=np.stack([(lab[:,:q]==k).mean(1) for k in range(3)],axis=1)
                for q,v in fractions.items():assert np.array_equal(v.sum(1),np.ones(len(v)));savemat(out/f'fractions_q{q}.mat',dict(fractions=v),do_compression=False)
                plan=dict(root=str(ROOT),work=str(out),mesh=str(folder/'mesh.mat'),mesh_sha256=sha(folder/'mesh.mat'),
                    subject=subject,side=side,structure=structure,h_mm=h0,fat_mean_mm=f0,source_plane=str(source),source_sha256=sha(source),
                    sizes_mm=[60,100,140],z_contact_ohm_m2=.00015915494309189532,
                    rho_soft_lung_fat=[3.2686443940366066,8.280080766098095,28.885759400836875],
                    direction_logrho=[.01,-.02,.005],quadrature=[256,1024],
                    profile_extruded_across_width=True,skin_flat=True,lung_infinite_below_interface_with_finite_domain=True,
                    fat_rearranged_as_superficial_layer=True,anatomical_CT_model=False,producer_sha256=sha(__file__))
                write(out/'plan.local.json',plan);jobs.append(str(out/'plan.local.json'));print(subject,side,structure,'h',h0,'fat',f0,flush=True)
    write(folder/'jobs.local.json',dict(root=str(ROOT),work=str(folder),jobs=jobs))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--radius',type=float,default=400);p.add_argument('--scale',type=float,default=1);p.add_argument('--mesh-only',action='store_true');a=p.parse_args()
    folder=WORK/f'phantom_R{a.radius:g}_s{a.scale:g}';mesh(folder,a.radius,a.scale)
    if not a.mesh_only:prepare(folder)
