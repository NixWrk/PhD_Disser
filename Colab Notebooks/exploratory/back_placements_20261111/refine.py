"""Canonical local refinement and CT remapping for the frozen posterior contacts."""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat,savemat

from prepare import ROOT,PIPE,WORK,read,sha,write
sys.path.insert(0,str(ROOT/'tools'))
sys.path.insert(0,str(PIPE/'tools'))
import ct_fem_core as core
from georg_quality_selected_refinement import select_parents,refine_screened,boundary_identity
from georg_mesh_quality import volumes


def run(subject,levels,promotion_rounds=2,first_radius=5.,input_subdir=None,output_subdir=None):
    oldfile=WORK/subject/'plan.local.json'
    if input_subdir:oldfile=WORK/subject/input_subdir/'plan.local.json'
    old=read(oldfile)
    out=WORK/subject/(f'refined{levels}' if promotion_rounds==2 else f'refined{levels}p{promotion_rounds}')
    if first_radius!=5.:out=out.with_name(out.name+f'_r{first_radius:g}')
    if output_subdir:out=WORK/subject/output_subdir
    if out.exists():raise FileExistsError(out)
    out.mkdir()
    data=loadmat(old['mesh_path']);original_nodes=data['nodes_mm'];original_tets=data['elems'].astype(np.int32)-1
    nodes=original_nodes;tets=original_tets;boundary=data['boundary'].astype(np.int32)-1
    guides=np.unique(np.vstack([c['centres_lps_mm'] for c in old['contacts']]),axis=0)
    lineage=np.arange(len(tets));history=[]
    for level in range(1,levels+1):
        radius=first_radius if level==1 else 5.
        selected=select_parents(nodes,tets,guides,radius)
        step=out/f'level{level}';step.mkdir()
        refined,qc,_,attempts=refine_screened(nodes,tets,boundary,selected,step,1200000,
            promotion_rounds=promotion_rounds,max_promoted=10000)
        nn,tt,bb,parent,bp=refined[:5]
        geometry_qc=boundary_identity(nodes,boundary,nn,bb,bp)
        assert np.array_equal(nn[:len(nodes)],nodes)
        before=volumes(nodes,tets)
        totals=np.bincount(parent,weights=volumes(nn,tt),minlength=len(tets))
        np.testing.assert_allclose(totals,before,rtol=1e-10,atol=1e-10)
        lineage=lineage[parent]
        nodes,tets,boundary=nn,tt,bb
        history.append(dict(level=level,selection_radius_mm=radius,quality=qc,boundary_identity=geometry_qc,
            original_nodes_unchanged=True,attempts=len(attempts),nodes=len(nodes),tetrahedra=len(tets)))
        savemat(step/'mesh_checkpoint.mat',dict(nodes_mm=nodes,elems=tets+1,boundary=boundary+1,lineage=lineage+1),do_compression=False)
        print(subject,'refinement',level,len(nodes),len(tets),flush=True)
        del refined,nn,tt,bb,before,totals
    mesh=out/'mesh.mat';savemat(mesh,dict(nodes_mm=nodes,elems=tets+1,boundary=boundary+1),do_compression=False)
    savemat(out/'parent_elements.mat',dict(parent=lineage+1),do_compression=False)
    config=read(old['configuration_path'])
    ct,hu,masks,labels,_=core.load_inputs(config);del hu,masks
    unchanged=np.all(tets==original_tets[lineage],axis=1);changed=np.flatnonzero(~unchanged)
    print(subject,'CT remapping',len(changed),'elements; reuse',int(unchanged.sum()),flush=True)
    fractions,coverage,meta=core.integrate_materials(nodes,tets[changed],labels,ct.affine)
    source_dir=Path(old['shared_file']).parent;source_plan=read(source_dir/'plan.local.json')
    refs=[]
    for q in (1024,4096):
        source=source_dir/f'fractions_q{q}.mat'
        expected=(source_plan['fractions_sha256'][str(q)] if 'fractions_sha256' in source_plan else
                  next(r['sha256'] for r in source_plan['fraction_files'] if r['points']==q))
        assert sha(source)==expected
        oldf=loadmat(source);f=oldf['fractions'][lineage].copy()
        outside=oldf['outside_ct_fraction'].ravel()[lineage].copy()
        f[changed]=fractions[q];outside[changed]=coverage[q]
        assert np.all(f>=0) and np.all(f.sum(axis=1)==1)
        target=out/f'fractions_q{q}.mat';savemat(target,dict(fractions=f,outside_ct_fraction=outside),do_compression=False)
        refs.append(dict(path=str(target),sha256=sha(target),points=q,source_path=str(source),source_sha256=sha(source)))
    plan=dict(old);plan.update(work=str(out),mesh_path=str(mesh),mesh_sha256=sha(mesh),
        shared_file=str(out/'shared.mat'),shared_sha256=None,fraction_files=refs,
        geometry_parent_plan=str(oldfile),geometry_parent_plan_sha256=sha(oldfile),
        refinement_history=history,refinement_source_sha256=sha(__file__),
        CT_remapped_elements=len(changed),unchanged_material_elements=int(unchanged.sum()),
        maximum_nodes_resource_limit=1200000,quality_limits_changed=False,promotion_rounds=promotion_rounds,
        materials_inherited_without_remapping=False)
    write(out/'plan.local.json',plan)
    print(subject,'refined input ready',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('subject',choices=['nik','georg']);p.add_argument('--levels',type=int,default=2)
    p.add_argument('--promotion-rounds',type=int,default=2)
    p.add_argument('--first-radius',type=float,default=5.)
    p.add_argument('--input-subdir');p.add_argument('--output-subdir')
    a=p.parse_args();run(a.subject,a.levels,a.promotion_rounds,a.first_radius,a.input_subdir,a.output_subdir)
