"""Static local VTK rendering of the depth field on the posterior body surface."""
import argparse
import numpy as np
import pyvista as pv
import trimesh
from scipy.interpolate import RegularGridInterpolator
from matplotlib.font_manager import findfont
from prepare import HERE,WORK,read,sha,write


def run(subject):
    p=read(WORK/subject/'plan.local.json');d=np.load(WORK/subject/'depth_maps.npz')
    native=trimesh.load_mesh(p['native_body'],process=True)
    native=native.simplify_quadric_decimation(face_count=40000)
    vertices,faces=trimesh.remesh.subdivide_to_size(native.vertices,native.faces,max_edge=5.,max_iter=10)
    native=trimesh.Trimesh(vertices,faces,process=False)
    body=pv.PolyData(native.vertices,np.column_stack([np.full(len(native.faces),3),native.faces]).ravel())
    x,z,y,depth=[d[k] for k in ['x_lps_mm','z_lps_mm','skin_y_lps_mm','normal_depth_mm']]
    grid=(z[:,0],x[0,:]);zx=native.vertices[:,[2,0]]
    values=RegularGridInterpolator(grid,depth,bounds_error=False,fill_value=np.nan)(zx)
    back_y=RegularGridInterpolator(grid,y,bounds_error=False,fill_value=np.nan)(zx)
    values[(native.vertices[:,1]<back_y-5.)|(native.vertex_normals[:,1]<.15)]=np.nan
    body['depth']=values
    font=findfont('DejaVu Sans')
    plot=pv.Plotter(off_screen=True,window_size=(1100,1050));plot.set_background('white')
    plot.add_mesh(body,scalars='depth',cmap='viridis',clim=[20,100],nan_color='#c1c0ba',
        smooth_shading=True,ambient=.6,diffuse=.4,show_scalar_bar=False)
    plot.add_scalar_bar(title='',vertical=True,position_x=.89,position_y=.25,width=.06,height=.5,
        color='black',fmt='%.0f',n_labels=5,label_font_size=15)
    for side,color in [('right','#ed3838'),('left','#28d7e5')]:
        c=next(c for c in p['contacts'] if c['side']==side and c['size_mm']==140)
        xyz=np.asarray(c['centres_lps_mm'])+np.array([0.,2.,0.])
        plot.add_mesh(pv.lines_from_points(xyz),color=color,line_width=6,render_lines_as_tubes=True)
        plot.add_points(xyz,color=color,point_size=17,render_points_as_spheres=True)
        plot.add_point_labels(xyz,['A','M','N','B'],font_size=22,text_color='black',show_points=False,
                              shape_opacity=.75,always_visible=True)
    center=np.mean(native.bounds,axis=0);center[2]=(z.min()+z.max())/2
    plot.camera_position=[center+np.array([120.,1000.,40.]),center,[0.,0.,1.]]
    plot.enable_parallel_projection();plot.camera.parallel_scale=(z.max()-z.min())*.8
    plot.add_text(('Ник' if subject=='nik' else 'Георгий')+' · вид со спины',position=(.20,.94),viewport=True,font_size=20,color='black',font_file=font)
    plot.add_text('Глубина до лёгкого, мм',position=(.65,.87),viewport=True,font_size=13,color='black',font_file=font)
    plot.add_text('Две сборки 140 мм; A, B — ток; M, N — напряжение',position=(.1,.03),viewport=True,font_size=13,color='black',font_file=font)
    plot.screenshot(str(HERE/f'{subject}_back_view.png'));plot.close()
    write(WORK/subject/'static_view.local.json',dict(source_mesh_sha256=p['native_body_sha256'],
        map_sha256=sha(WORK/subject/'depth_maps.npz'),producer_sha256=sha(__file__),
        posterior_camera='posterior_slightly_oblique_with_Z_up',
        depth_display='linear_interpolation_of_5mm_depth_grid_on_posterior_body_vertices',display_only_contact_offset_mm=2.,
        calculation_coordinates_unchanged=True))
    print(subject,'static body view saved',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('subject',choices=['nik','georg']);run(a.parse_args().subject)
