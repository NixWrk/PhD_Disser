"""In-plane lung depths for two explicitly constructed orthogonal arrays.

Uses the same CT/masks as the current lateral analysis. The transverse array
is a declared geometry scenario, not a measured or inverse-localized position.
"""
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
import trimesh
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import ROOT,WORK,read,write,sha
from planes import sample
from compute import csvwrite,clean
sys.path.insert(0,str(ROOT/'tools'))
import ct_fem_core as core

ASSETS=HERE/'assets';ASSETS.mkdir(exist_ok=True)
LOCAL=WORK/'method_sets_20261112'
PALETTE=['#bcae9f','#58a8c7','#e6dca8','#c37b88','#e9ae43']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'path','savefig.facecolor':'white'})


def trace(surface,centre,axis):
    s=np.arange(-115,115.01,.25)
    origins=np.tile(centre,(len(s),1));origins[:,0]=surface.bounds[0,0]-20
    origins[:,axis]+=s
    hits,ix,_=surface.ray.intersects_location(origins,np.tile([1.,0.,0.],(len(s),1)),multiple_hits=True)
    x=np.full(len(s),np.inf);np.minimum.at(x,ix,hits[:,0])
    # Use the connected skin segment containing the centre; the wider display
    # rectangle may extend beyond the torso and is not part of the array.
    mid=int(np.argmin(abs(s)));assert np.isfinite(x[mid])
    lo=mid;hi=mid
    while lo>0 and np.isfinite(x[lo-1]):lo-=1
    while hi<len(s)-1 and np.isfinite(x[hi+1]):hi+=1
    s=s[lo:hi+1];x=x[lo:hi+1];origins=origins[lo:hi+1]
    xyz=origins.copy();xyz[:,0]=x
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    arc-=np.interp(0,s,arc)
    assert arc[0]<=-70 and arc[-1]>=70,('140-mm array does not fit',axis,arc[[0,-1]])
    offsets=np.arange(-70,70.01,.5)
    points=np.column_stack([np.interp(offsets,arc,xyz[:,k]) for k in range(3)])
    return offsets,points,s,xyz


def run(subject):
    cfgfile=ROOT/f'Experiments/scorpion_20261022/derived/exploratory/fem_smart_20261026/{subject}/configuration.local.json'
    cfg=read(cfgfile);surfacefile=Path(cfg['body']['source_stl'])
    assert sha(surfacefile)==cfg['body']['source_stl_sha256']
    surface=trimesh.load_mesh(surfacefile,process=True)
    assert surface.is_winding_consistent and surface.volume>0
    image,hu,masks,labels,meta=core.load_inputs(cfg)
    cat=cfg['contacts']['physical_centres_lps_mm']
    seed=(np.asarray(cat['side140_M']['raw_lps_mm'])+np.asarray(cat['side140_N']['raw_lps_mm']))/2
    # The right skin intersection fixes X; Y and Z are frozen from existing inputs.
    hits,_,_=surface.ray.intersects_location(np.array([[surface.bounds[0,0]-20,seed[1],seed[2]]]),np.array([[1.,0.,0.]]),multiple_hits=True)
    centre=hits[np.argmin(hits[:,0])]
    tree=cKDTree(surface.triangles_center);data={};summary=[];rayrows=[]
    for name,axis in [('longitudinal',2),('transverse',1)]:
        offsets,points,s,skin=trace(surface,centre,axis)
        near=tree.query_ball_point(points,10.)
        inward=np.array([-np.sum(surface.face_normals[ix]*surface.area_faces[ix,None],axis=0) for ix in near])
        normal_axis=1 if axis==2 else 2
        inward[:,normal_axis]=0;inward/=np.linalg.norm(inward,axis=1)[:,None]
        assert np.all(inward[:,0]>0)
        depths=np.arange(0.,200.01,.5)
        xyz=points[:,None,:]+inward[:,None,:]*depths[None,:,None]
        tissue=sample(image,labels,xyz);hit=tissue==1
        first=np.argmax(hit,axis=1);h=np.where(hit.any(axis=1),depths[first],np.nan)
        outside=np.array([np.sum(tissue[i,:first[i]]<0) if hit[i].any() else -1 for i in range(len(h))])
        for size in [60,140]:
            selection=abs(offsets)<=size/2;valid=selection&np.isfinite(h)
            summary.append(dict(subject=subject,size_mm=size,axis=name,median_depth_mm=float(np.median(h[valid])),
                min_depth_mm=float(np.min(h[valid])),max_depth_mm=float(np.max(h[valid])),
                rays=int(selection.sum()),reaching_lung=int(valid.sum()),
                before_lung_outside_CT_samples=int(outside[valid].sum()),
                plane_normal='Y' if axis==2 else 'Z',plane_coordinate_LPS_mm=float(centre[normal_axis]),
                geometry_status='constructed_cross_at_existing_lateral_centre',effective_h_validated=False))
        for i,o in enumerate(offsets):
            rayrows.append(dict(subject=subject,axis=name,arc_offset_mm=float(o),h_mm=float(h[i]),
                origin_X_mm=points[i,0],origin_Y_mm=points[i,1],origin_Z_mm=points[i,2],
                inward_X=inward[i,0],inward_Y=inward[i,1],inward_Z=inward[i,2],
                before_lung_outside_CT_samples=int(outside[i])))
        data[name]=dict(axis=axis,offsets=offsets,points=points,inward=inward,h=h,s=s,skin=skin)
    for size in [60,140]:
        fig,axes=plt.subplots(2,2,figsize=(9.1,7.3),gridspec_kw={'height_ratios':[2.3,1]})
        fig.subplots_adjust(top=.85,bottom=.18,left=.09,right=.98,wspace=.26,hspace=.33)
        shared_h=np.concatenate([d['h'][abs(d['offsets'])<=size/2] for d in data.values()])
        h_limits=(float(np.nanmin(shared_h))-4,float(np.nanmax(shared_h))+4)
        for col,(name,d) in enumerate(data.items()):
            ax=axes[0,col];profile=axes[1,col];axis=d['axis'];selection=abs(d['offsets'])<=size/2
            s=np.arange(-size/2-18,size/2+18.01,.5);depth=np.arange(-24,135.01,.5)
            ss,dd=np.meshgrid(s,depth);coords=np.tile(centre,(*ss.shape,1));coords[:,:,axis]+=ss;coords[:,:,0]+=dd
            ct=sample(image,hu,coords,order=1,cval=-1000);tissue=sample(image,labels,coords)
            skin_x=np.interp(s,d['s'],d['skin'][:,0],left=np.inf,right=np.inf);tissue[coords[:,:,0]<skin_x[None,:]]=-1
            extent=[s.min(),s.max(),depth.max(),depth.min()]
            ax.imshow(ct,cmap='gray',vmin=-1000,vmax=400,extent=extent,aspect='equal')
            ax.imshow(np.ma.masked_less(tissue,0),cmap=ListedColormap(PALETTE),vmin=-.5,vmax=4.5,
                extent=extent,alpha=.43,aspect='equal',interpolation='nearest')
            if np.any(tissue==1):ax.contour(ss,dd,tissue==1,levels=[.5],colors='#07b9e6',linewidths=.8)
            ax.plot(d['skin'][:,axis]-centre[axis],d['skin'][:,0]-centre[0],color='white',lw=1)
            pick=np.flatnonzero(selection)[::20]
            for i in pick:
                if not np.isfinite(d['h'][i]):continue
                a=d['points'][i];b=a+d['inward'][i]*d['h'][i]
                ax.plot([a[axis]-centre[axis],b[axis]-centre[axis]],[a[0]-centre[0],b[0]-centre[0]],color='#bd2548',lw=.8)
            for o,role in zip(np.array([-.5,-.25,.25,.5])*size,['A','M','N','B']):
                pt=np.array([np.interp(o,d['offsets'],d['points'][:,k]) for k in range(3)])
                xx,yy=pt[axis]-centre[axis],pt[0]-centre[0]
                ax.scatter(xx,yy,color='#fff056',edgecolor='black',s=32,zorder=5)
                ax.annotate(role,(xx,yy),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9,
                    bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=.4))
            ax.set(xlim=(s.min(),s.max()),ylim=(120,-24),ylabel='Смещение внутрь от центра, мм',
                xlabel=('Z − Z₀' if axis==2 else 'Y − Y₀')+', мм',
                title=('Вдоль: плоскость Y = ' if axis==2 else 'Поперёк: плоскость Z = ')+f'{centre[1 if axis==2 else 2]:.1f}'.replace('.',',')+' мм')
            valid=selection&np.isfinite(d['h']);median=float(np.median(d['h'][valid]))
            profile.plot(d['offsets'][selection],d['h'][selection],color='#bd2548',lw=1.5)
            profile.axhline(median,color='black',ls='--',lw=.9,label=f'Медиана {median:g} мм'.replace('.',','))
            for o,role in zip(np.array([-.5,-.25,.25,.5])*size,['A','M','N','B']):
                profile.axvline(o,color='#bdc4c9',lw=.6);profile.text(o,1.02,role,transform=profile.get_xaxis_transform(),ha='center',fontsize=8)
            profile.set(xlabel='Координата вдоль дуги, мм',ylabel='До лёгкого, мм',xlim=(-size/2-2,size/2+2),ylim=h_limits)
            profile.grid(alpha=.2);profile.legend(fontsize=8,loc='best')
            for aa in (ax,profile):aa.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('.',',')));aa.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('.',',')))
        person='Ник' if subject=='nik' else 'Георгий'
        fig.suptitle(f'{person} · крест {size} мм · две плоскости электродов\nГеометрический сценарий с общим центром; красным — лучи до лёгкого',fontsize=12)
        fig.legend(handles=[Patch(color=PALETTE[i],label=n) for i,n in enumerate(['Мягкие ткани','Лёгкие','Кость','Сердце','Жир'])],loc='lower center',bbox_to_anchor=(.5,.065),ncol=5,fontsize=8)
        fig.text(.5,.025,'A/B — токовые контакты, M/N — измерительные. Глубина — длина наклонного луча в своей плоскости.\nМедиана расстояний является геометрическим показателем; электрическая эквивалентность h не установлена.',ha='center',fontsize=8)
        fig.savefig(ASSETS/f'cross_{subject}_{size}.png',dpi=300);fig.savefig(ASSETS/f'cross_{subject}_{size}.svg');plt.close(fig)
    inputs=[cfgfile,surfacefile,Path(cfg['inputs']['ct']),*map(Path,cfg['inputs']['masks'].values())]
    write(LOCAL/f'cross_{subject}.local.json',clean(dict(subject=subject,centre_seed_lps_mm=seed,centre_lps_mm=centre,
        centre_rule='mean of existing 140-mm M/N raw centres, then right skin ray at fixed Y/Z',
        source_label_roles='Scorpion BEI1 cross = longitudinal; BEI2 = perpendicular',
        recorded_cross_session=subject=='georg',geometry_is_assumption=True,
        cross_specific_fem_operator_available=False,used_to_change_inverse_h=False,
        summary=summary,rays=rayrows,sources=[dict(path=str(f),sha256=sha(f)) for f in inputs],producer_sha256=sha(__file__))))
    print(subject,'CROSS DEPTHS',summary,flush=True)
    return summary,rayrows


if __name__=='__main__':
    summary=[];rays=[]
    for subject in ['nik','georg']:
        a,b=run(subject);summary+=a;rays+=b
    csvwrite(HERE/'cross_depth_summary.csv',summary);csvwrite(HERE/'cross_depth_profiles.csv',rays)
