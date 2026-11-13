"""CT sections in the sagittal planes of the frozen posterior electrode arcs."""
import argparse
import csv
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
import trimesh

from common import HERE,ROOT,WORK,BACK,BACK_SUBDIR,read,write,sha,SIZES
sys.path.insert(0,str(ROOT/'tools'))
import ct_fem_core as core
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111'))
from geometry import profiles


def sample(image,values,xyz,order=0,cval=-1):
    ijk=nib.affines.apply_affine(np.linalg.inv(image.affine),xyz*np.array([-1.,-1.,1.]))
    dtype=np.int16 if values.dtype==np.uint8 else values.dtype
    return map_coordinates(values,ijk.reshape(-1,3).T,order=order,mode='constant',cval=cval,output=dtype).reshape(xyz.shape[:-1])


def run(subject):
    planfile=BACK/subject/BACK_SUBDIR[subject]/'plan.local.json';p=read(planfile)
    cfg=read(p['configuration_path']);image,hu,masks,labels,meta=core.load_inputs(cfg)
    surface=trimesh.load_mesh(p['native_body'],process=True)
    assert sha(p['native_body'])==p['native_body_sha256']
    old=read(BACK/subject/'depth_maps.local.json');results={};table=[];rays=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    palette=['#bfaaa0','#6aafc8','#e3d59a','#c66c76','#e4b553']
    for side,trace in p['traces'].items():
        xyz=np.asarray(trace['xyz_lps_mm']);arc=np.asarray(trace['arc_offset_mm'])
        x0=float(trace['original_target_x_mm']);z0=float(np.interp(0,arc,xyz[:,2]));y0=float(np.interp(0,arc,xyz[:,1]))
        offsets=np.linspace(-70,70,281)
        points=np.column_stack([np.interp(offsets,arc,xyz[:,d]) for d in range(3)])
        full=profiles(surface,image,labels,points)
        inward=np.asarray([r['inward'] for r in full['rays']]);inward[:,0]=0
        inward/=np.linalg.norm(inward,axis=1)[:,None];points[:,0]=x0
        depth=np.arange(0,200.01,.5);rayxyz=points[:,None,:]+depth[None,:,None]*inward[:,None,:]
        tissue=sample(image,labels,rayxyz);hit=tissue==1;first=np.argmax(hit,axis=1)
        h=np.where(hit.any(axis=1),depth[first],np.nan)
        # h used in the previous inverse study was the 57-point, 140-mm 3D-normal median.
        previous_h=old['line_profiles'][side]['median_mm']
        values={}
        for size in SIZES:
            use=np.abs(offsets)<=size/2;valid=use&np.isfinite(h)
            values[str(size)]=dict(median_mm=float(np.median(h[valid])),minimum_mm=float(h[valid].min()),
                maximum_mm=float(h[valid].max()),points=int(use.sum()),reaching_lung=int(valid.sum()))
            table.append(dict(subject=subject,side=side,size_mm=size,plane_x_LPS_mm=x0,
                old_common_h_3D_mm=previous_h,**values[str(size)]))
        for i,offset in enumerate(offsets):
            row=dict(subject=subject,side=side,arc_offset_mm=float(offset),h_plane_mm=float(h[i]) if np.isfinite(h[i]) else None,
                origin_lps_mm=points[i].tolist(),inward_in_plane=inward[i].tolist())
            rays.append(row)
        results[side]=dict(plane=dict(normal_lps=[1,0,0],x_lps_mm=x0,
            longitudinal_axis_lps=[0,0,1],depth_axis_lps=[0,-1,0],origin_lps_mm=[x0,y0,z0]),
            old_h_mm=previous_h,old_h_rule='57-point median over the full 140-mm arc along 3D local normals; same h for all sizes',
            in_plane_depth_rule='10-mm averaged 3D surface normal projected into the electrode plane and renormalized',
            h_by_size=values,maximum_contact_distance_to_plane_mm=max(abs(c['centres_lps_mm'][i][0]-x0)
                for c in p['contacts'] if c['side']==side for i in range(4)))
        s=np.arange(-105,105.01,.5);d=np.arange(-25,125.01,.5);ss,dd=np.meshgrid(s,d)
        coords=np.stack([np.full(ss.shape,x0),y0-dd,z0+ss],axis=-1)
        ct_slice=sample(image,hu,coords,order=1,cval=-1000);tissue_slice=sample(image,labels,coords)
        ray_origins=np.column_stack([np.full(s.shape,x0),np.full(s.shape,surface.bounds[1,1]+20),z0+s])
        hits,ray_indices,_=surface.ray.intersects_location(ray_origins,np.tile([0.,-1.,0.],(len(s),1)),multiple_hits=True)
        posterior_y=np.full(len(s),-np.inf)
        np.maximum.at(posterior_y,ray_indices,hits[:,1])
        outside=coords[:,:,1]>posterior_y[None,:];tissue_slice[outside]=-1
        fig,(ax,profile)=plt.subplots(2,1,figsize=(11,7.5),gridspec_kw={'height_ratios':[3,1]},sharex=True)
        fig.subplots_adjust(left=.08,right=.98,top=.85,bottom=.13,hspace=.13)
        extent=[s.min(),s.max(),d.max(),d.min()]
        ax.imshow(ct_slice,cmap='gray',vmin=-1000,vmax=400,extent=extent,aspect='equal')
        ax.imshow(np.ma.masked_less(tissue_slice,0),cmap=ListedColormap(palette),vmin=-.5,vmax=4.5,
                  extent=extent,alpha=.42,aspect='equal',interpolation='nearest')
        ax.contour(ss,dd,tissue_slice==1,levels=[.5],colors='#12c6ff',linewidths=1.)
        ax.plot(xyz[:,2]-z0,y0-xyz[:,1],color='white',lw=1.3)
        for i in range(0,len(points),20):
            if not np.isfinite(h[i]):continue
            start=points[i];end=start+inward[i]*h[i]
            ax.plot([start[2]-z0,end[2]-z0],[y0-start[1],y0-end[1]],color='#d12d48',lw=1.,alpha=.85)
        c=next(c for c in p['contacts'] if c['side']==side and c['size_mm']==140)
        for point,role in zip(np.asarray(c['centres_lps_mm']),['A','M','N','B']):
            ax.scatter(point[2]-z0,y0-point[1],s=65,color='#f5e533',edgecolor='black',zorder=5)
            ax.annotate(role,(point[2]-z0,y0-point[1]),xytext=(0,10),textcoords='offset points',ha='center',weight='bold',color='black',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
        ax.set_ylim(110,-22);ax.set_ylabel('Смещение внутрь от уровня середины, мм')
        profile.plot(points[:,2]-z0,h,color='#d12d48',label='Расстояние в плоскости электродов')
        profile.axhline(previous_h,color='black',ls='--',label=f'Прежнее общее h = {previous_h:g} мм')
        h140=values['140']['median_mm'];profile.axhline(h140,color='#d12d48',ls=':',label=f'Медиана в плоскости: {h140:g} мм')
        profile.set(xlabel='Продольная координата относительно середины сборки, мм',ylabel='До лёгкого, мм',xlim=(-105,105))
        profile.grid(alpha=.2);profile.legend(loc='upper right',fontsize=8)
        title=('Ник' if subject=='nik' else 'Георгий')+', '+('справа' if side=='right' else 'слева')
        fig.suptitle(title+f' · сечение в плоскости электродов X = {x0:.1f} мм\nПоказана сборка 140 мм; красные отрезки — расстояния до первого пересечения лёгкого',fontsize=12)
        fig.legend(handles=[Patch(color=palette[i],label=name) for i,name in enumerate(['Мягкие ткани','Лёгкие','Кость','Сердце','Жир'])],
            loc='lower center',ncol=5,fontsize=9)
        fig.canvas.draw();upper_position=ax.get_position();lower_position=profile.get_position()
        profile.set_position([upper_position.x0,lower_position.y0,upper_position.width,lower_position.height])
        fig.savefig(HERE/f'{subject}_{side}_electrode_plane.png',dpi=180);plt.close(fig)
        np.savez_compressed(WORK/f'{subject}_{side}_plane.npz',s_mm=s,d_mm=d,HU=ct_slice,tissue=tissue_slice,
            arc_offset_mm=offsets,h_plane_mm=h,points_lps_mm=points,inward_lps=inward,ray_depth_mm=depth,ray_tissue=tissue)
    write(WORK/f'{subject}_planes.local.json',dict(subject=subject,placements=results,rays=rays,
        source_hashes=[dict(path=str(planfile),sha256=sha(planfile)),dict(path=str(BACK/subject/'depth_maps.local.json'),sha256=sha(BACK/subject/'depth_maps.local.json'))],
        producer_sha256=sha(__file__),actual_installation_accuracy_in_scope=False))
    with (HERE/f'{subject}_h_by_size.csv').open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    print(subject,{side:v['h_by_size']['140'] for side,v in results.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('subject',choices=['nik','georg']);a=parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True);run(a.subject)
