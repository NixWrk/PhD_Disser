"""Posterior depth maps, contact overlays and self-contained interactive views."""
import argparse
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import plotly.graph_objects as go
import trimesh
from skimage.measure import marching_cubes

from prepare import HERE,ROOT,WORK,PREVIOUS,read,write,sha
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111'))
from geometry import profiles


def sample_axis_depth(image,labels,origins):
    depth=np.arange(0.,200.01,.5);transform=np.linalg.inv(image.affine)@np.diag([-1.,-1.,1.,1.])
    values=np.full(len(origins),np.nan)
    for start in range(0,len(origins),1000):
        xyz=origins[start:start+1000,None,:]+depth[None,:,None]*np.array([0.,-1.,0.])
        vox=np.floor(nib.affines.apply_affine(transform,xyz)+.5).astype(int)
        valid=np.all((vox>=0)&(vox<np.asarray(labels.shape)),axis=-1)
        tissue=np.zeros(valid.shape,np.uint8);tissue[valid]=labels[tuple(vox[valid].T)]
        hit=tissue==1;first=np.argmax(hit,axis=1)
        values[start:start+len(first)]=np.where(hit.any(axis=1),depth[first],np.nan)
    return values


def simplify(mesh,count=22000):
    return mesh.simplify_quadric_decimation(face_count=min(count,len(mesh.faces))) if len(mesh.faces)>count else mesh


def meshtrace(mesh,**kwargs):
    v,f=mesh.vertices,mesh.faces
    return go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],**kwargs)


def run(subject):
    planfile=WORK/subject/'plan.local.json';p=read(planfile);config=read(p['configuration_path'])
    surface=trimesh.load_mesh(p['native_body'],process=True)
    assert sha(p['native_body'])==p['native_body_sha256']
    image=nib.load(config['inputs']['masks']['lung']);labels=np.zeros(image.shape,np.uint8)
    sources=[planfile]
    for name,index in [('fat',4),('heart',3),('bone',2),('lung',1)]:
        path=config['inputs']['masks'][name];current=nib.load(path)
        assert current.shape==image.shape and np.array_equal(current.affine,image.affine)
        labels[np.asarray(current.dataobj)>0]=index;sources.append(path)
    lung=labels==1
    bounds=[np.flatnonzero(lung.any(axis=tuple(d for d in range(3) if d!=axis)))[[0,-1]] for axis in range(3)]
    corners=np.array([[x,y,z] for x in bounds[0] for y in bounds[1] for z in bounds[2]])
    world=nib.affines.apply_affine(image.affine,corners)*[-1,-1,1]
    xs=np.arange(np.floor(world[:,0].min()/5)*5-30,np.ceil(world[:,0].max()/5)*5+31,5.)
    zs=np.arange(np.floor(world[:,2].min()/5)*5-20,np.ceil(world[:,2].max()/5)*5+21,5.)
    x,z=np.meshgrid(xs,zs);target=np.column_stack([x.ravel(),np.full(x.size,surface.bounds[1,1]+10),z.ravel()])
    hits,ray,_=surface.ray.intersects_location(target,np.tile([0.,-1.,0.],(len(target),1)),multiple_hits=True)
    selected=np.unique(ray);origins=np.asarray([hits[ray==i][np.argmax(hits[ray==i,1])] for i in selected])
    print(subject,'posterior map',len(origins),'skin points',flush=True)
    normal=profiles(surface,image,labels,origins)
    depths=np.array([v['depth_mm'] if v['depth_mm'] is not None else np.nan for v in normal['rays']])
    axis=sample_axis_depth(image,labels,origins)
    normalgrid=np.full(x.size,np.nan);axisgrid=normalgrid.copy();skiny=normalgrid.copy()
    normalgrid[selected]=depths;axisgrid[selected]=axis;skiny[selected]=origins[:,1]
    normalgrid=normalgrid.reshape(x.shape);axisgrid=axisgrid.reshape(x.shape);skiny=skiny.reshape(x.shape)
    np.savez_compressed(WORK/subject/'depth_maps.npz',x_lps_mm=x,z_lps_mm=z,skin_y_lps_mm=skiny,
        normal_depth_mm=normalgrid,posterior_axis_depth_mm=axisgrid)
    lines={}
    for side,trace in p['traces'].items():
        xyz=np.asarray(trace['xyz_lps_mm']);arc=np.asarray(trace['arc_offset_mm'])
        points=np.column_stack([np.interp(np.linspace(-70,70,57),arc,xyz[:,d]) for d in range(3)])
        lines[side]=profiles(surface,image,labels,points)
    metadata=dict(subject=subject,status='exploratory_hypothesis_not_validated',grid_spacing_mm=5.,
        maximum_depth_mm=200.,ray_step_mm=.5,normal_radius_mm=10.,coordinate_system='LPS_mm',
        posterior_axis='negative_LPS_Y',normal_definition='area_weighted_surface_normals_within_10mm',
        skin_grid_points=len(origins),normal_lung_intersections=int(np.isfinite(depths).sum()),
        axis_lung_intersections=int(np.isfinite(axis).sum()),line_profiles=lines,
        median_depth_is_not_effective_h=True,source_hashes=[dict(path=str(f),sha256=sha(f)) for f in sources],
        producer_sha256=sha(__file__))
    write(WORK/subject/'depth_maps.local.json',metadata)
    with (HERE/f'{subject}_depth_map.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['x_LPS_mm','y_skin_LPS_mm','z_LPS_mm','normal_depth_mm','posterior_axis_depth_mm'])
        for xyz,a,b in zip(origins,depths,axis):w.writerow([*xyz,a if np.isfinite(a) else '',b if np.isfinite(b) else ''])

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(11,6))
    fig.subplots_adjust(left=.07,right=.84,bottom=.12,top=.80,wspace=.30)
    colors={'right':'#ee3a3a','left':'#28d7e5'}
    for ax,data,title in zip(axes,[normalgrid,axisgrid],['По локальному направлению внутрь тела','Вдоль оси «спина — грудь»']):
        cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#e4e7eb')
        im=ax.pcolormesh(x,z,np.ma.masked_invalid(data),shading='nearest',cmap=cmap,vmin=20,vmax=100)
        ax.contour(x,z,np.isfinite(skiny).astype(float),levels=[.5],colors='#777',linewidths=.6)
        for side in ('right','left'):
            c=next(c for c in p['contacts'] if c['side']==side and c['size_mm']==140)
            xyz=np.array(c['centres_lps_mm']);ax.plot(xyz[:,0],xyz[:,2],'-o',color=colors[side],lw=2,ms=5,
                markeredgecolor='black',markeredgewidth=.5,label='Справа' if side=='right' else 'Слева')
            for point,label in zip(xyz,['A','M','N','B']):ax.annotate(label,(point[0],point[2]),xytext=(6,2),textcoords='offset points',color='white',weight='bold')
        ax.set(title=title,xlabel='X в системе LPS, мм',ylabel='Z, мм',aspect='equal');ax.invert_xaxis()
        ax.text(.02,.98,'Левая сторона',transform=ax.transAxes,fontsize=8,va='top',bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        ax.text(.98,.98,'Правая сторона',transform=ax.transAxes,ha='right',fontsize=8,va='top',bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
    cax=fig.add_axes([.88,.19,.018,.54])
    fig.colorbar(im,cax=cax,label='Расстояние до первого пересечения лёгкого, мм',extend='both')
    fig.suptitle(('Ник' if subject=='nik' else 'Георгий')+' · вид со спины\nДве сборки 140 мм; серым — нет данных или пересечения лёгкого до 200 мм',fontsize=12,y=.96)
    axes[0].legend(loc='lower left',fontsize=8)
    fig.savefig(HERE/f'{subject}_depth_map.png',dpi=190);plt.close(fig)

    # Surface patches of the CT map are displayed in their original 3D coordinates.
    valid=np.isfinite(normalgrid)&np.isfinite(skiny);vertices=np.column_stack([x.ravel(),skiny.ravel(),z.ravel()])
    triangles=[];ny,nx=x.shape
    for i in range(ny-1):
        for j in range(nx-1):
            a=i*nx+j;b=a+1;c=a+nx;d=c+1
            for tri in [(a,b,c),(b,d,c)]:
                if np.all(valid.ravel()[list(tri)]):triangles.append(tri)
    triangles=np.array(triangles);ids=np.unique(triangles);mapping=np.full(len(vertices),-1);mapping[ids]=np.arange(len(ids))
    skinmesh=trimesh.Trimesh(vertices[ids],mapping[triangles],process=False)
    body=simplify(surface,24000)
    lv,lf,_,_=marching_cubes(lung.astype(np.uint8),level=.5,step_size=3)
    lv=nib.affines.apply_affine(image.affine,lv)*[-1,-1,1]
    lungmesh=simplify(trimesh.Trimesh(lv,lf,process=False),14000)
    fig=go.Figure()
    fig.add_trace(meshtrace(body,color='#c0b9b0',opacity=.20,name='Поверхность тела',hoverinfo='skip'))
    fig.add_trace(meshtrace(lungmesh,color='#87b7dc',opacity=.22,name='Лёгкие',visible='legendonly',hoverinfo='skip'))
    fig.add_trace(meshtrace(skinmesh,intensity=normalgrid.ravel()[ids],colorscale='Viridis',cmin=20,cmax=100,
        colorbar=dict(title='Глубина, мм'),name='Глубина по нормали',hovertemplate='Глубина: %{intensity:.1f} мм<extra></extra>',showscale=True))
    fixed=len(fig.data)
    for size in range(50,141,10):
        for side in ('right','left'):
            c=next(c for c in p['contacts'] if c['side']==side and c['size_mm']==size);xyz=np.asarray(c['centres_lps_mm'])
            fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1]+.8,z=xyz[:,2],mode='lines+markers+text',
                text=['A','M','N','B'],textposition='top center',marker=dict(size=5,color=colors[side],line=dict(color='black',width=1)),
                line=dict(color=colors[side],width=5),name=('Справа' if side=='right' else 'Слева')+f', {size} мм',
                visible=size==140,hovertemplate='%{text}<br>X=%{x:.1f}<br>Z=%{z:.1f}<extra>%{fullData.name}</extra>'))
    buttons=[]
    for size in range(50,141,10):
        values=[s==size for s in range(50,141,10) for _ in range(2)]
        buttons.append(dict(label=f'{size} мм',method='restyle',args=[{'visible':values},list(range(fixed,len(fig.data)))]))
    fig.update_layout(title=('Ник' if subject=='nik' else 'Георгий')+' · размещения электродных сборок на спине',
        scene=dict(aspectmode='data',camera=dict(eye=dict(x=0,y=2.3,z=.1),up=dict(x=0,y=0,z=1)),
            uirevision='posterior_fixed_camera',xaxis=dict(visible=False),yaxis=dict(visible=False),zaxis=dict(visible=False)),
        uirevision='posterior_fixed_camera',height=850,margin=dict(l=0,r=0,t=95,b=15),
        updatemenus=[dict(buttons=buttons,active=9,x=.01,y=1.06,xanchor='left',yanchor='top')],
        legend=dict(x=.01,y=.95,bgcolor='rgba(255,255,255,.7)'))
    fig.write_html(HERE/f'{subject}_back_3d.html',include_plotlyjs=True,full_html=True,
        config=dict(responsive=True,displaylogo=False),div_id='posterior-view')
    print(subject,'maps and 3D view saved; median h', {k:v['median_mm'] for k,v in lines.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('subject',choices=['nik','georg']);run(p.parse_args().subject)
