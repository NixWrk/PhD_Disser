"""Reproduce the forward-only Nik 100-mm geometry; no measurement is added."""
import numpy as np
import trimesh
from scipy.io import loadmat
from common import ROOT,PIPE,WORK,BACK,BACK_SUBDIR,read,write,sha


def prepare():
    base=read(PIPE/'output/exploratory/bmstu_inverse_20261111/nik/plan.local.json');g=read(base['geometry_path'])
    m=loadmat(g['mesh_path']);surface=trimesh.Trimesh(vertices=m['nodes_mm'],faces=m['boundary']-1,process=False)
    centre=np.array(g['placement']['centre_lps_mm']);direction=np.array(g['placement']['direction_unit'])
    target=centre+np.array([-50,-25,25,50])[:,None]*direction;projected,dist,_=surface.nearest.on_surface(target)
    out=WORK/'nik_lateral100';out.mkdir(exist_ok=True)
    rho=read(BACK/'nik'/BACK_SUBDIR['nik']/'base.local.json')['scenario']['rho_ohm_m']
    p=dict(root=str(ROOT),work=str(out),subject='nik',mesh_path=g['mesh_path'],mesh_sha256=g['mesh_sha256'],
        shared_file=base['shared_file'],shared_sha256='',contacts=[dict(id='lateral_L100',side='lateral',size_mm=100,
        centres_lps_mm=projected.tolist(),roles=['A','M','N','B'])],scenarios=[dict(name='base',rho_ohm_m=rho)],
        canonical_kernel_sha256=sha(PIPE/'src/trkg4_lateral_cem_response.m'),source_geometry_sha256=sha(base['geometry_path']),
        source_geometry=base['geometry_path'],measurement_exists=False,synthetic_size_only=True)
    for key in ['nominal_area_mm2','z_contact_ohm_m2','contact_area_relative_error_max','contact_centroid_error_mm_max','contact_extent_mm_max']:p[key]=g[key]
    planfile=out/'plan.local.json'
    if planfile.exists():assert read(planfile)==p
    else:write(planfile,p)
    print('Forward-only 100 mm geometry reproduced',flush=True)


if __name__=='__main__':prepare()
